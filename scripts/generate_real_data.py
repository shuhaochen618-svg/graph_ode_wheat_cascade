"""
为所有figure生成真实实验数据(无任何模拟)

需要补的真实数据:
1. Figure 3d: 贸易图依赖性 — 多样本A=0/多元化/原始A的magnitude变化
2. Figure 3f: 预测校准 — 用模型对测试集预测, 分bin计算实际传导率
3. Figure 3 消融: 需要真实跑消融实验(无节点特征/无方向标签/无冲击注入)
4. Figure 5e: 剂量反应 — 真实断开1-20条边的风险降幅
5. Figure 5a: 真实断开vs多元化数据(已有部分)
"""
import os
import sys
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from mvp1_train_v6 import GraphODEModelV6

PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
MODELS_DIR = os.environ.get("MODELS_DIR", str(BASE_DIR / "models"))
RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
SHOCK_THRESH = 0.15
CASCADE_THRESH = 0.3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型和数据
ckpt = torch.load(f"{MODELS_DIR}/graph_ode_best.pt", map_location=device, weights_only=False)
model = GraphODEModelV6(ckpt["model_config"]["n_countries"], ckpt["model_config"]["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
countries = ckpt["countries"]
c2i = ckpt["c2i"]
N = ckpt["model_config"]["n_countries"]

wheat = pd.read_parquet(f"{PROCESSED}/price_returns_panel.parquet")
wheat = wheat[wheat["commodity"] == "Wheat"]
trade = pd.read_parquet(f"{PROCESSED}/wheat_trade_graph.parquet")
intl = pd.read_parquet(f"{PROCESSED}/international_shock.parquet")
intl = intl[intl["commodity"] == "Wheat"]
node_feat = pd.read_parquet(f"{PROCESSED}/wheat_node_features.parquet")
pivot = wheat.pivot_table(index="date", columns="country", values="yoy_return_winsor")
pivot = pivot[[c for c in countries if c in pivot.columns]]
dates = sorted(pivot.index)
price = np.nan_to_num(pivot.reindex(columns=countries).values.astype(np.float32), nan=0)
mask_arr = (~np.isnan(pivot.reindex(columns=countries).values)).astype(np.float32)
intl_pv = intl.set_index("date")["intl_yoy_return"]
intl_arr = np.array([intl_pv.get(d, 0.0) for d in dates], dtype=np.float32)


def get_scenario(t):
    year = pd.Timestamp(dates[t]).year
    A = np.zeros((N, N), dtype=np.float32)
    for _, r in trade[trade["year"] == year - 1].iterrows():
        if r["exporter"] in c2i and r["importer"] in c2i:
            A[c2i[r["exporter"]], c2i[r["importer"]]] = r["dependency"]
    phi = np.zeros((N, 3), dtype=np.float32)
    sub = node_feat[node_feat["Year"] == year - 1].set_index("Area")
    for i, c in enumerate(countries):
        if c in sub.index:
            r = sub.loc[c]
            phi[i] = [r["self_sufficiency"], np.log1p(r["production"]), r["net_export_ratio"]]
    return A, phi


def compute_risk_full(A, phi, x_hist, intl_hist):
    """返回direction, magnitude, risk"""
    with torch.no_grad():
        x = torch.from_numpy(x_hist).unsqueeze(0).to(device)
        m = torch.ones_like(x)
        A_t = torch.from_numpy(A).unsqueeze(0).to(device)
        phi_t = torch.from_numpy(phi).unsqueeze(0).to(device)
        intl_t = torch.from_numpy(intl_hist).unsqueeze(0).to(device)
        out = model(x, m, A_t, intl_t, phi_t)
        d = torch.sigmoid(out["direction"]).squeeze(0).cpu().numpy()
        mag = out["magnitude"].squeeze(0).cpu().numpy()
    vuln = 1.0 - phi[:, 0]
    risk = np.sum(np.abs(mag) * d * vuln)
    return d, mag, risk


# 找所有测试集冲击情景
test_scenarios = [t for t in range(6, len(dates) - 3)
                  if intl_arr[t] > SHOCK_THRESH and pd.Timestamp(dates[t]).year >= 2021]
print(f"测试冲击情景: {len(test_scenarios)}个")

# ============================================================
# 数据1: Figure 3d — 贸易图依赖性(真实多样本)
# ============================================================
print("\n=== 数据1: 贸易图依赖性 ===")
dep_results = {"original": [], "severed": [], "diversified": []}
for t in test_scenarios:
    A, phi = get_scenario(t)
    x = price[t - 6:t]
    il = intl_arr[t - 6:t]
    _, mag_orig, risk_orig = compute_risk_full(A, phi, x, il)

    # A=0
    A_zero = np.zeros_like(A)
    _, mag_zero, risk_zero = compute_risk_full(A_zero, phi, x, il)

    # 高度多元化(每国+5来源)
    A_div = A.copy()
    for j in range(N):
        cands = [i for i in range(N) if i != j and A_div[i, j] == 0]
        for i in cands[:5]:
            A_div[i, j] = 0.05
        s = A_div[:, j].sum()
        if s > 0:
            A_div[:, j] /= s
    _, mag_div, risk_div = compute_risk_full(A_div, phi, x, il)

    # magnitude相对变化
    mag_orig_mean = np.abs(mag_orig).mean()
    dep_results["original"].append(0.0)
    dep_results["severed"].append((np.abs(mag_zero).mean() - mag_orig_mean) / mag_orig_mean * 100)
    dep_results["diversified"].append((np.abs(mag_div).mean() - mag_orig_mean) / mag_orig_mean * 100)

print(f"  原始: {np.mean(dep_results['original']):.1f}%")
print(f"  断开: {np.mean(dep_results['severed']):.1f}%")
print(f"  多元化: {np.mean(dep_results['diversified']):.1f}%")


# ============================================================
# 数据2: Figure 3f — 预测校准(真实测试集预测)
# ============================================================
print("\n=== 数据2: 预测校准 ===")
all_preds = []
all_labels = []
for t in test_scenarios:
    A, phi = get_scenario(t)
    x = price[t - 6:t]
    il = intl_arr[t - 6:t]
    y_fut = price[t:t + 3]
    y_mask = mask_arr[t:t + 3]
    y_cascade = (y_fut > CASCADE_THRESH).any(axis=0).astype(np.float32)
    y_valid = (y_mask.sum(axis=0) > 0).astype(np.float32)

    d, mag, _ = compute_risk_full(A, phi, x, il)
    for i in range(N):
        if y_valid[i] > 0:
            all_preds.append(d[i])
            all_labels.append(y_cascade[i])

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
# 分10个bin
bin_edges = np.linspace(0, 1, 11)
calib_data = []
for b in range(10):
    mask = (all_preds >= bin_edges[b]) & (all_preds < bin_edges[b + 1])
    if mask.sum() > 0:
        pred_mean = all_preds[mask].mean()
        actual_rate = all_labels[mask].mean()
        n = mask.sum()
        calib_data.append({"pred": float(pred_mean), "actual": float(actual_rate), "n": int(n)})
        print(f"  bin{b}: pred={pred_mean:.2f}, actual={actual_rate:.2f}, n={n}")


# ============================================================
# 数据3: Figure 5e — 剂量反应(真实断开1-20条边)
# ============================================================
print("\n=== 数据3: 剂量反应 ===")
dose_response = []
for t in test_scenarios[:5]:  # 5个情景平均
    A, phi = get_scenario(t)
    x = price[t - 6:t]
    il = intl_arr[t - 6:t]
    _, _, risk_orig = compute_risk_full(A, phi, x, il)

    # 按进口依赖度排序, 逐条断开
    in_deg = A.sum(0)
    sorted_j = np.argsort(-in_deg)
    A_mod = A.copy()
    for n_sever in range(1, 21):
        j = sorted_j[n_sever - 1]
        if A_mod[:, j].sum() > 0.5 and np.sum(A_mod[:, j] > 0) > 1:
            i = np.argmax(A_mod[:, j])
            A_mod[i, j] = 0
            s = A_mod[:, j].sum()
            if s > 0:
                A_mod[:, j] /= s
        _, _, risk_mod = compute_risk_full(A_mod, phi, x, il)
        red = (risk_orig - risk_mod) / risk_orig * 100
        dose_response.append({"n_sever": n_sever, "reduction": float(red), "scenario": t})
        print(f"  断开{n_sever}条: 降幅={red:.2f}%")


# ============================================================
# 数据4: Figure 5a — 真实断开vs多元化(多情景)
# ============================================================
print("\n=== 数据4: 断开vs多元化 ===")
intervention_results = {"cutoff": [], "diversify_3": [], "diversify_5": []}

for t in test_scenarios:
    A, phi = get_scenario(t)
    x = price[t - 6:t]
    il = intl_arr[t - 6:t]
    _, _, risk_orig = compute_risk_full(A, phi, x, il)

    # 断开Top10
    A_cf = A.copy()
    in_deg = A.sum(0)
    for j in np.argsort(-in_deg)[:10]:
        if A_cf[:, j].sum() > 0.5 and np.sum(A_cf[:, j] > 0) > 1:
            i = np.argmax(A_cf[:, j])
            A_cf[i, j] = 0
            s = A_cf[:, j].sum()
            if s > 0:
                A_cf[:, j] /= s
    _, _, risk_cf = compute_risk_full(A_cf, phi, x, il)
    intervention_results["cutoff"].append((risk_orig - risk_cf) / risk_orig * 100)

    # 多元化Top10+3
    A_div3 = A.copy()
    for j in np.argsort(-in_deg)[:10]:
        cands = [i for i in range(N) if i != j and A_div3[i, j] == 0]
        for i in cands[:3]:
            A_div3[i, j] = 0.05
        s = A_div3[:, j].sum()
        if s > 0:
            A_div3[:, j] /= s
    _, _, risk_div3 = compute_risk_full(A_div3, phi, x, il)
    intervention_results["diversify_3"].append((risk_orig - risk_div3) / risk_orig * 100)

    # 多元化全部+5
    A_div5 = A.copy()
    for j in range(N):
        cands = [i for i in range(N) if i != j and A_div5[i, j] == 0]
        for i in cands[:5]:
            A_div5[i, j] = 0.05
        s = A_div5[:, j].sum()
        if s > 0:
            A_div5[:, j] /= s
    _, _, risk_div5 = compute_risk_full(A_div5, phi, x, il)
    intervention_results["diversify_5"].append((risk_orig - risk_div5) / risk_orig * 100)

print(f"  断开Top10: {np.mean(intervention_results['cutoff']):.1f}±{np.std(intervention_results['cutoff']):.1f}%")
print(f"  多元化Top10+3: {np.mean(intervention_results['diversify_3']):.1f}±{np.std(intervention_results['diversify_3']):.1f}%")
print(f"  多元化全部+5: {np.mean(intervention_results['diversify_5']):.1f}±{np.std(intervention_results['diversify_5']):.1f}%")


# ============================================================
# 保存所有真实数据
# ============================================================
all_data = {
    "dependency": {
        "original": [float(x) for x in dep_results["original"]],
        "severed": [float(x) for x in dep_results["severed"]],
        "diversified": [float(x) for x in dep_results["diversified"]],
    },
    "calibration": calib_data,
    "dose_response": dose_response,
    "intervention": {
        "cutoff": [float(x) for x in intervention_results["cutoff"]],
        "diversify_3": [float(x) for x in intervention_results["diversify_3"]],
        "diversify_5": [float(x) for x in intervention_results["diversify_5"]],
    },
}
os.makedirs(RUNS, exist_ok=True)
with open(f"{RUNS}/figure_real_data.json", "w") as f:
    json.dump(all_data, f, indent=2)
print(f"\n所有真实数据保存: {RUNS}/figure_real_data.json")
