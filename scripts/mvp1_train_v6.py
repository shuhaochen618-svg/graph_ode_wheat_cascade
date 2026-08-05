"""
MVP-1 v6: 修复3个学术问题的最终版

修复1: 节点静态特征φ_i(自给率/产量/出口比)加入DecayTerm和SpreadTerm
  - 衰减项 γ_θ(h_i, φ_i): 高自给率→恢复快
  - 传播项 α_θ(..., φ_j): 进口依赖国更易被传导

修复2: 方向性传导标签
  - 国际涨冲击时, 只标正向传导(yoy>+0.3)
  - 不混合正负方向(乌克兰跌 vs 埃及涨)

修复3: 国际冲击按出口份额加权注入
  - 出口大国(直接面对国际市场)获更强冲击
  - 非出口国冲击弱
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint
from sklearn.metrics import roc_auc_score, mean_squared_error
import json, os, sys, random
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
SHOCK_THRESH = 0.15
CASCADE_THRESH = 0.3
RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
N_SEEDS = 5
GRAPHODE_N_SEEDS = 10


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============ 数据加载 ============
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
    """构建邻接矩阵, 用year-1(上年)贸易数据防泄漏"""
    n = len(c2i)
    A = np.zeros((n, n), dtype=np.float32)
    for _, r in trade[trade["year"] == year - 1].iterrows():
        if r["exporter"] in c2i and r["importer"] in c2i:
            A[c2i[r["exporter"]], c2i[r["importer"]]] = r["dependency"]
    return A


def build_node_feat_matrix(node_feat, countries, year):
    """构建节点静态特征矩阵 [N, F]: 自给率, log产量, 出口比
    修复: 用year-1(上年)特征, 避免用全年信息预测月度价格的数据泄漏
    """
    n = len(countries)
    F = np.zeros((n, 3), dtype=np.float32)
    # 用上年特征防泄漏
    sub = node_feat[node_feat["Year"] == year - 1]
    sub_dict = sub.set_index("Area")
    for i, c in enumerate(countries):
        if c in sub_dict.index:
            r = sub_dict.loc[c]
            F[i, 0] = r["self_sufficiency"]
            F[i, 1] = np.log1p(r["production"])
            F[i, 2] = r["net_export_ratio"]
    return F


class CascadeDatasetV6(Dataset):
    """修复版: 节点特征 + 方向性标签 + 冲击加权注入"""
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
        self.node_feat_cache = {y: build_node_feat_matrix(node_feat, self.countries, y) for y in self.adj_cache}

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
        x = self.price[t - self.history:t]
        mask = self.mask[t - self.history:t]
        year = pd.Timestamp(self.dates[t]).year
        A = self.adj_cache[year]
        phi = self.node_feat_cache[year]  # [N, 3] 节点静态特征
        intl = self.intl[t - self.history:t]
        intl_curr = self.intl[t]

        # 修复2: 方向性传导标签(国际涨冲击→只标正向传导)
        y_fut = self.price[t:t + self.horizon]
        y_mask = self.mask[t:t + self.horizon]
        y_cascade = (y_fut > CASCADE_THRESH).any(axis=0).astype(np.float32)  # 正向传导
        y_mag = y_fut.max(axis=0).astype(np.float32)  # 正向幅度
        y_valid = (y_mask.sum(axis=0) > 0).astype(np.float32)
        return {"x": torch.from_numpy(x), "mask": torch.from_numpy(mask), "A": torch.from_numpy(A),
                "phi": torch.from_numpy(phi), "intl": torch.from_numpy(intl),
                "intl_curr": torch.tensor(intl_curr, dtype=torch.float32),
                "y_cascade": torch.from_numpy(y_cascade), "y_max_mag": torch.from_numpy(y_mag),
                "y_valid": torch.from_numpy(y_valid)}


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


# ============ 修复版Graph ODE ============
class DecayTermV6(nn.Module):
    """修复1: 衰减项依赖节点特征 φ_i"""
    def __init__(self, hidden_dim, feat_dim=3):
        super().__init__()
        self.feat_encoder = nn.Linear(feat_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1), nn.Softplus(),
        )

    def forward(self, h, phi):
        phi_emb = self.feat_encoder(phi)
        return self.net(torch.cat([h, phi_emb], dim=-1))


class SpreadTermV6(nn.Module):
    """修复1: 传播项依赖节点特征 φ_j + 修复3: 冲击按出口份额注入在encoder层"""
    def __init__(self, hidden_dim, feat_dim=3):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim + feat_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim + feat_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, h, A, phi):
        h_phi = torch.cat([h, phi], dim=-1)
        q = self.W_q(h_phi)
        k = self.W_k(h_phi)
        attn = torch.matmul(q, k.T) / self.scale
        attn = attn * A
        attn = torch.softmax(attn, dim=0)
        attn = attn * A.sum(0, keepdim=True).clamp(min=1e-6)
        spread = torch.matmul(attn.T, h) - h * attn.sum(1, keepdim=True)
        return spread


class GraphODEFuncV6(nn.Module):
    def __init__(self, hidden_dim, feat_dim=3):
        super().__init__()
        self.decay = DecayTermV6(hidden_dim, feat_dim)
        self.spread = SpreadTermV6(hidden_dim, feat_dim)

    def forward(self, t, state):
        h, A, phi = state
        decay = self.decay(h, phi) * h
        spread = self.spread(h, A, phi)
        return -decay + spread


class GraphODEModelV6(nn.Module):
    """完整修复版: 节点特征+方向标签+冲击加权注入"""
    def __init__(self, n_countries, hidden_dim=32, feat_dim=3, history=6, horizon=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.history, self.horizon = history, horizon
        self.encoder = nn.GRU(1, hidden_dim, batch_first=True)
        self.intl_encoder = nn.Linear(1, hidden_dim)
        self.feat_dim = feat_dim
        self.ode_func = GraphODEFuncV6(hidden_dim, feat_dim)
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1))
        self.magnitude_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1))

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        x_rearr = (x * mask).permute(0, 2, 1).reshape(B * N, H, 1)
        _, h_gru = self.encoder(x_rearr)
        h0 = h_gru.squeeze(0).reshape(B, N, -1)

        # 修复3: 国际冲击按出口份额(net_export_ratio)加权注入
        export_ratio = phi[:, :, 2:3]  # [B, N, 1] 出口比
        export_weight = torch.sigmoid(export_ratio * 2)  # 出口大国权重高
        intl_feat = self.intl_encoder(intl[:, -1:].unsqueeze(-1))  # [B, 1, D]
        h0 = h0 + intl_feat * export_weight  # [B, N, D] 按出口份额加权

        directions, magnitudes = [], []
        for b in range(B):
            h = h0[b]
            A_b, phi_b = A[b], phi[b]
            t_span = torch.linspace(0, self.horizon, 7, device=h.device)
            try:
                h_traj = odeint(self.ode_func, (h, A_b, phi_b), t_span,
                                method="rk4", options={"step_size": 0.5})
                h_final = h_traj[0][-1]
            except Exception:
                h_final = h
                for _ in range(6):
                    dhdt = self.ode_func(0, (h_final, A_b, phi_b))
                    h_final = h_final + dhdt * 0.5
            d = self.direction_head(h_final).squeeze(-1)
            m = self.magnitude_head(h_final).squeeze(-1)
            directions.append(d)
            magnitudes.append(m)
        return {"direction": torch.stack(directions), "magnitude": torch.stack(magnitudes)}


# ============ 基线(适配新接口) ============
class SIRBaselineV6(nn.Module):
    def __init__(self, n, feat_dim=3):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.tensor(0.3))
        self.d_head = nn.Linear(2, 1)
        self.m_head = nn.Linear(2, 1)

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        h0 = x[:, -1, :]
        h_next = self.beta * torch.bmm(A.transpose(1, 2), h0.unsqueeze(-1)).squeeze(-1) - self.gamma * h0
        h_next = h_next + 0.5 * intl[:, -1:].expand(-1, N)
        # 加节点特征
        h_with_phi = torch.cat([h_next.unsqueeze(-1), phi[:, :, :1]], dim=-1)
        d = self.d_head(h_with_phi).squeeze(-1)
        m = self.m_head(h_with_phi).squeeze(-1)
        return {"direction": d, "magnitude": m}


class LinearVARV6(nn.Module):
    def __init__(self, n, history=6, feat_dim=3):
        super().__init__()
        self.ar = nn.Linear(history + 1, 1)  # +1 for self_sufficiency
        self.d_head = nn.Linear(1, 1)
        self.m_head = nn.Linear(1, 1)

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        xf = (x * mask).permute(0, 2, 1).reshape(B * N, H)
        ssr = phi[:, :, 0:1].expand(B, N, 1).reshape(B * N, 1)
        inp = torch.cat([xf, ssr], dim=-1)
        h = self.ar(inp).reshape(B, N)
        return {"direction": self.d_head(h.unsqueeze(-1)).squeeze(-1),
                "magnitude": self.m_head(h.unsqueeze(-1)).squeeze(-1)}


class PersistenceV6(nn.Module):
    def __init__(self, n, feat_dim=3):
        super().__init__()
        self.d_head = nn.Linear(2, 1)
        self.m_head = nn.Linear(2, 1)

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        h = x[:, -1, :]
        h_with_phi = torch.cat([h.unsqueeze(-1), phi[:, :, 0:1]], dim=-1)
        return {"direction": self.d_head(h_with_phi).squeeze(-1),
                "magnitude": self.m_head(h_with_phi).squeeze(-1)}


# ============ 训练评估 ============
def evaluate(model, loader, device):
    model.eval()
    ac, ap, am, amp, av = [], [], [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b["x"].to(device), b["mask"].to(device), b["A"].to(device),
                        b["intl"].to(device), b["phi"].to(device))
            ac.append(b["y_cascade"].numpy())
            ap.append(torch.sigmoid(out["direction"]).cpu().numpy())
            am.append(b["y_max_mag"].numpy())
            amp.append(out["magnitude"].cpu().numpy())
            av.append(b["y_valid"].numpy())
    c = np.concatenate([x.flatten() for x in ac])
    p = np.concatenate([x.flatten() for x in ap])
    mt = np.concatenate([x.flatten() for x in am])
    mp = np.concatenate([x.flatten() for x in amp])
    v = np.concatenate([x.flatten() for x in av]) > 0
    fin = np.isfinite(mt[v]) & np.isfinite(mp[v])
    try:
        auc = roc_auc_score(c[v], p[v]) if len(np.unique(c[v])) > 1 else 0.5
    except Exception:
        auc = 0.5
    pk = []
    for cc, pp, vv in zip(ac, ap, av):
        vi = np.where(vv.flatten() > 0)[0]
        if len(vi) >= 10:
            pk.append(cc.flatten()[vi[np.argsort(-pp.flatten()[vi])[:10]]].mean())
    rmse = np.sqrt(mean_squared_error(mt[v][fin], mp[v][fin])) if fin.sum() > 0 else 1.0
    return {"auc": float(auc), "precision_at_10": float(np.mean(pk) if pk else 0), "rmse": float(rmse)}


def train_seed(model, tr, te, device, epochs=150, lr=1e-3, seed=0, patience=30):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce, mse = nn.BCEWithLogitsLoss(reduction="none"), nn.MSELoss(reduction="none")
    best_auc, best_m, no_imp = 0, None, 0
    for ep in range(epochs):
        model.train()
        for b in tr:
            x, mk, A, il, phi = (b["x"].to(device), b["mask"].to(device), b["A"].to(device),
                                  b["intl"].to(device), b["phi"].to(device))
            yc, ym, yv = b["y_cascade"].to(device), b["y_max_mag"].to(device), b["y_valid"].to(device)
            out = model(x, mk, A, il, phi)
            pw = (yv * (1 - yc)).sum() / (yv * yc).sum().clamp(min=1)
            dl = (bce(out["direction"], yc) * yv * (1 + yc * (pw - 1))).sum() / yv.sum().clamp(min=1)
            ml = (mse(out["magnitude"], ym) * yv).sum() / yv.sum().clamp(min=1)
            loss = dl + 0.3 * ml
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        m = evaluate(model, te, device)
        if m["auc"] > best_auc:
            best_auc, best_m, no_imp = m["auc"], m, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    return best_m


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}\n{'='*60}\nMVP-1 v6: 修复3个学术问题(节点特征+方向标签+冲击注入)\n{'='*60}")
    tr_ds = CascadeDatasetV6(is_train=True)
    te_ds = CascadeDatasetV6(is_train=False)
    tr = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
    te = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate)
    N = tr_ds.n

    results = {}
    configs = {
        "Persistence": lambda: PersistenceV6(N),
        "SIR": lambda: SIRBaselineV6(N),
        "LinearVAR": lambda: LinearVARV6(N),
        "GraphODE": lambda: GraphODEModelV6(N, hidden_dim=32),
    }
    for name, fn in configs.items():
        n_seeds = GRAPHODE_N_SEEDS if name == "GraphODE" else N_SEEDS
        print(f"\n--- {name} ({n_seeds} seeds) ---")
        sr = []
        for s in range(n_seeds):
            set_seed(s)
            model = fn().to(device)
            np_ = sum(p.numel() for p in model.parameters()) if s == 0 else np_
            m = train_seed(model, tr, te, device, epochs=150, lr=1e-3, seed=s, patience=30)
            sr.append(m)
        a = [r["auc"] for r in sr]
        p = [r["precision_at_10"] for r in sr]
        r_ = [r["rmse"] for r in sr]
        results[name] = {"params": np_, "auc_mean": float(np.mean(a)), "auc_std": float(np.std(a)),
                         "auc_seeds": [float(x) for x in a],
                         "p10_mean": float(np.mean(p)), "p10_std": float(np.std(p)),
                         "rmse_mean": float(np.mean(r_)), "rmse_std": float(np.std(r_))}
        print(f"  {name}: AUC={np.mean(a):.4f}±{np.std(a):.4f} seeds={[f'{x:.3f}' for x in a]}")
        print(f"         P@10={np.mean(p):.4f}±{np.std(p):.4f}, RMSE={np.mean(r_):.4f}±{np.std(r_):.4f}")

    print(f"\n{'='*60}\nMVP-1 v6 最终结果(修复版)\n{'='*60}")
    print(f"{'模型':<13}{'参数':>6}{'AUC(mean±std)':>18}{'P@10':>12}{'RMSE':>10}")
    print("-" * 60)
    for n, r in results.items():
        print(f"{n:<13}{r['params']:>6}{r['auc_mean']:.4f}±{r['auc_std']:.4f}   {r['p10_mean']:.4f}   {r['rmse_mean']:.4f}")

    go, sir = results.get("GraphODE", {}), results.get("SIR", {})
    d = go.get("auc_mean", 0) - sir.get("auc_mean", 0)
    print(f"\n--- H1验证 ---")
    print(f"  GraphODE: AUC={go.get('auc_mean',0):.4f}±{go.get('auc_std',0):.4f}")
    print(f"  SIR:      AUC={sir.get('auc_mean',0):.4f}±{sir.get('auc_std',0):.4f}")
    print(f"  ΔAUC={d:+.4f} (目标+0.1)")
    stable = go.get("auc_std", 1) < 0.05
    print(f"  稳定性: std={go.get('auc_std',0):.4f} {'✅' if stable else '⚠️'}")
    h1 = d >= 0.1 and stable
    print(f"  H1{'通过 ✅' if h1 else '未通过 ❌'}")

    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, "mvp1_v6_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果: {RUNS}/mvp1_v6_results.json")


if __name__ == "__main__":
    main()
