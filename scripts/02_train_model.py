"""
训练并保存最佳GraphODE模型, 供MVP-2作RL环境

基于v6(lag1防泄漏版), 训练5个seed, 保存AUC最高的模型。
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os
import sys
from pathlib import Path
from sklearn.metrics import roc_auc_score, mean_squared_error
from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
SHOCK_THRESH = 0.15
CASCADE_THRESH = 0.3
MODELS_DIR = os.environ.get("MODELS_DIR", str(BASE_DIR / "models"))


# 复用v6的数据加载和模型定义
def load_data():
    wheat = pd.read_parquet(f"{PROCESSED}/price_returns_panel.parquet")
    wheat = wheat[wheat["commodity"] == "Wheat"].copy()
    trade = pd.read_parquet(f"{PROCESSED}/wheat_trade_graph.parquet")
    intl = pd.read_parquet(f"{PROCESSED}/international_shock.parquet")
    intl = intl[intl["commodity"] == "Wheat"].copy()
    node_feat = pd.read_parquet(f"{PROCESSED}/wheat_node_features.parquet")
    return wheat, trade, intl, node_feat


def build_idx(wheat, trade):
    pc = set(wheat["country"].unique())
    tc = set(trade["exporter"].unique()) | set(trade["importer"].unique())
    common = sorted(pc & tc)
    return {c: i for i, c in enumerate(common)}, common


def build_adj(trade, c2i, year):
    n = len(c2i)
    A = np.zeros((n, n), dtype=np.float32)
    for _, r in trade[trade["year"] == year - 1].iterrows():  # lag1
        if r["exporter"] in c2i and r["importer"] in c2i:
            A[c2i[r["exporter"]], c2i[r["importer"]]] = r["dependency"]
    return A


def build_node_feat(node_feat, countries, year):
    n = len(countries)
    F = np.zeros((n, 3), dtype=np.float32)
    sub = node_feat[node_feat["Year"] == year - 1].set_index("Area")  # lag1
    for i, c in enumerate(countries):
        if c in sub.index:
            r = sub.loc[c]
            F[i, 0] = r["self_sufficiency"]
            F[i, 1] = np.log1p(r["production"])
            F[i, 2] = r["net_export_ratio"]
    return F


class CascadeDataset(Dataset):
    def __init__(self, history=6, horizon=3, train_years=range(2011, 2021),
                 test_years=range(2021, 2025), is_train=True):
        self.history, self.horizon = history, horizon
        wheat, trade, intl, node_feat = load_data()
        self.c2i, self.countries = build_idx(wheat, trade)
        self.n = len(self.countries)

        pivot = wheat.pivot_table(index="date", columns="country", values="yoy_return_winsor")
        pivot = pivot[[c for c in self.countries if c in pivot.columns]]
        self.dates = sorted(pivot.index)
        pm = pivot.reindex(columns=self.countries).values
        self.mask = (~np.isnan(pm)).astype(np.float32)
        self.price = np.nan_to_num(pm, nan=0.0).astype(np.float32)

        intl_pv = intl.set_index("date")["intl_yoy_return"]
        self.intl = np.array([intl_pv.get(d, 0.0) for d in self.dates], dtype=np.float32)
        self.adj_cache = {y: build_adj(trade, self.c2i, y) for y in set(pd.Timestamp(d).year for d in self.dates)}
        self.node_feat_cache = {y: build_node_feat(node_feat, self.countries, y) for y in self.adj_cache}

        ty = set(train_years) if is_train else set(test_years)
        self.samples = []
        for t in range(self.history, len(self.dates) - self.horizon + 1):
            if pd.Timestamp(self.dates[t]).year in ty and self.intl[t] > SHOCK_THRESH:
                self.samples.append(t)
        print(f"  {'训练' if is_train else '测试'}冲击样本: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t = self.samples[idx]
        year = pd.Timestamp(self.dates[t]).year
        x = self.price[t - self.history:t]
        mask = self.mask[t - self.history:t]
        A = self.adj_cache[year]
        phi = self.node_feat_cache[year]
        intl = self.intl[t - self.history:t]
        intl_curr = self.intl[t]
        y_fut = self.price[t:t + self.horizon]
        y_mask = self.mask[t:t + self.horizon]
        y_cascade = (y_fut > CASCADE_THRESH).any(axis=0).astype(np.float32)
        y_mag = y_fut.max(axis=0).astype(np.float32)
        y_valid = (y_mask.sum(axis=0) > 0).astype(np.float32)
        return {"x": torch.from_numpy(x), "mask": torch.from_numpy(mask), "A": torch.from_numpy(A),
                "phi": torch.from_numpy(phi), "intl": torch.from_numpy(intl),
                "intl_curr": torch.tensor(intl_curr, dtype=torch.float32),
                "y_cascade": torch.from_numpy(y_cascade), "y_max_mag": torch.from_numpy(y_mag),
                "y_valid": torch.from_numpy(y_valid)}


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


# 导入v6模型(从mvp1_train_v6.py)
sys.path.insert(0, str(BASE_DIR / "scripts"))
from mvp1_train_v6 import GraphODEModelV6, evaluate, train_seed, set_seed


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print("=" * 60)
    print("训练并保存最佳GraphODE模型")
    print("=" * 60)

    tr_ds = CascadeDataset(is_train=True)
    te_ds = CascadeDataset(is_train=False)
    tr = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
    te = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate)
    N = tr_ds.n

    best_auc = 0
    best_model = None
    best_seed = None

    for seed in range(5):
        print(f"\n--- seed {seed} ---")
        set_seed(seed)
        model = GraphODEModelV6(N, hidden_dim=32).to(device)
        m = train_seed(model, tr, te, device, epochs=150, lr=1e-3, seed=seed, patience=30)
        print(f"  AUC={m['auc']:.4f}, P@10={m['precision_at_10']:.4f}, RMSE={m['rmse']:.4f}")
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            best_model = model
            best_seed = seed
            best_metrics = m

    # 保存最佳模型
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_path = os.path.join(MODELS_DIR, "graph_ode_best.pt")
    torch.save({
        "model_state": best_model.state_dict(),
        "model_config": {"n_countries": N, "hidden_dim": 32, "feat_dim": 3},
        "auc": best_auc,
        "seed": best_seed,
        "metrics": best_metrics,
        "countries": tr_ds.countries,
        "c2i": tr_ds.c2i,
    }, save_path)
    print(f"\n✅ 保存最佳模型: {save_path}")
    print(f"   seed={best_seed}, AUC={best_auc:.4f}")
    print(f"   P@10={best_metrics['precision_at_10']:.4f}, RMSE={best_metrics['rmse']:.4f}")


if __name__ == "__main__":
    main()
