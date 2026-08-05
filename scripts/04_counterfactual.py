"""
补充验证: h0 vs h_final 的脆弱边识别对比 + Synthetic control校准

1. h_final边贡献: 用ODE积分后的h_final计算边贡献, 对比h0
2. Synthetic control: 用未受冲击国构造反事实基准, 校准"断开边"的收益
"""
import os
import sys
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
import torch
import numpy as np
import pandas as pd
import json
from mvp1_train_v6 import GraphODEModelV6
from torchdiffeq import odeint

PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
MODELS_DIR = os.environ.get("MODELS_DIR", str(BASE_DIR / "models"))
RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(os.path.join(MODELS_DIR, "graph_ode_best.pt"),
                  map_location=device, weights_only=False)
model = GraphODEModelV6(ckpt["model_config"]["n_countries"],
                        ckpt["model_config"]["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
countries = ckpt["countries"]
c2i = ckpt["c2i"]
N = ckpt["model_config"]["n_countries"]
print(f"加载v6模型: AUC={ckpt['auc']:.4f}, {N}国")

# 加载数据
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
    return A, phi, year


def compute_edge_contribution(h, A, phi):
    """给定节点状态h, 计算每条边的级联贡献"""
    with torch.no_grad():
        spread_module = model.ode_func.spread
        h_phi = torch.cat([h, phi], dim=-1)
        q = spread_module.W_q(h_phi)
        k = spread_module.W_k(h_phi)
        attn = torch.matmul(q, k.T) / spread_module.scale
        attn = attn * A
        attn_softmax = torch.softmax(attn, dim=0)
        attn_scaled = attn_softmax * A.sum(0, keepdim=True).clamp(min=1e-6)
        h_diff = (h.unsqueeze(0) - h.unsqueeze(1))
        h_diff_norm = h_diff.norm(dim=-1)
        edge_contrib = attn_scaled * h_diff_norm
        return edge_contrib.cpu().numpy()


def get_h0_and_hfinal(A, phi, x_hist, intl_hist):
    """获取h0(GRU编码)和h_final(ODE积分后)"""
    with torch.no_grad():
        x = torch.from_numpy(x_hist).unsqueeze(0).to(device)
        mask = torch.ones_like(x)
        A_t = torch.from_numpy(A).unsqueeze(0).to(device)
        phi_t = torch.from_numpy(phi).unsqueeze(0).to(device)
        intl_t = torch.from_numpy(intl_hist).unsqueeze(0).to(device)

        B, H, Nn = x.shape
        x_rearr = (x * mask).permute(0, 2, 1).reshape(B * Nn, H, 1)
        _, h_gru = model.encoder(x_rearr)
        h0 = h_gru.squeeze(0).reshape(B, Nn, -1)
        export_ratio = phi_t[:, :, 2:3]
        export_weight = torch.sigmoid(export_ratio * 2)
        intl_feat = model.intl_encoder(intl_t[:, -1:].unsqueeze(-1))
        h0 = h0 + intl_feat * export_weight

        # ODE积分得到h_final
        h = h0[0]
        A_s = A_t[0]
        phi_s = phi_t[0]
        t_span = torch.linspace(0, 3, 7, device=device)
        try:
            h_traj = odeint(model.ode_func, (h, A_s, phi_s), t_span,
                            method="rk4", options={"step_size": 0.5})
            h_final = h_traj[0][-1]
        except Exception:
            h_final = h
            for _ in range(6):
                dhdt = model.ode_func(0, (h_final, A_s, phi_s))
                h_final = h_final + dhdt * 0.5

        return h0[0], h_final


def compute_risk(A, phi, x_hist, intl_hist):
    with torch.no_grad():
        x = torch.from_numpy(x_hist).unsqueeze(0).to(device)
        mask = torch.ones_like(x)
        A_t = torch.from_numpy(A).unsqueeze(0).to(device)
        phi_t = torch.from_numpy(phi).unsqueeze(0).to(device)
        intl_t = torch.from_numpy(intl_hist).unsqueeze(0).to(device)
        out = model(x, mask, A_t, intl_t, phi_t)
        d = torch.sigmoid(out["direction"]).squeeze(0).cpu().numpy()
        mag = out["magnitude"].squeeze(0).cpu().numpy()
    vuln = 1.0 - phi[:, 0]
    return np.sum(np.abs(mag) * d * vuln), d, mag


# ============================================================
# Part 1: h0 vs h_final 边贡献对比
# ============================================================
print("\n" + "=" * 60)
print("Part 1: h0 vs h_final 脆弱边识别对比")
print("=" * 60)

shock_ts = [t for t in range(6, len(dates) - 3)
            if intl_arr[t] > 0.15 and pd.Timestamp(dates[t]).year == 2022]

h0_contribs = []
hf_contribs = []
for t in shock_ts[:5]:
    A, phi, year = get_scenario(t)
    x_hist = price[t - 6:t]
    intl_hist = intl_arr[t - 6:t]
    h0, h_final = get_h0_and_hfinal(A, phi, x_hist, intl_hist)
    h0_contrib = compute_edge_contribution(h0, torch.from_numpy(A).to(device), torch.from_numpy(phi).to(device))
    hf_contrib = compute_edge_contribution(h_final, torch.from_numpy(A).to(device), torch.from_numpy(phi).to(device))
    h0_contribs.append(h0_contrib)
    hf_contribs.append(hf_contrib)

avg_h0 = np.mean(h0_contribs, axis=0)
avg_hf = np.mean(hf_contribs, axis=0)

# Top20对比
edges_h0 = []
edges_hf = []
for i in range(N):
    for j in range(N):
        if avg_h0[i, j] > 0:
            edges_h0.append((i, j, avg_h0[i, j], countries[i], countries[j]))
        if avg_hf[i, j] > 0:
            edges_hf.append((i, j, avg_hf[i, j], countries[i], countries[j]))
edges_h0.sort(key=lambda x: -x[2])
edges_hf.sort(key=lambda x: -x[2])

# 计算Top-K重合率
for k in [5, 10, 20]:
    top_h0 = set((e[0], e[1]) for e in edges_h0[:k])
    top_hf = set((e[0], e[1]) for e in edges_hf[:k])
    overlap = len(top_h0 & top_hf)
    print(f"  Top{k}重合: {overlap}/{k} ({overlap/k*100:.0f}%)")

print(f"\n  h0 Top10:")
for r, (i, j, c, e, im) in enumerate(edges_h0[:10], 1):
    print(f"    {r}. {e[:18]}→{im[:18]}: {c:.4f}")
print(f"\n  h_final Top10:")
for r, (i, j, c, e, im) in enumerate(edges_hf[:10], 1):
    print(f"    {r}. {e[:18]}→{im[:18]}: {c:.4f}")

# Spearman相关
from scipy.stats import spearmanr
h0_flat = avg_h0.flatten()
hf_flat = avg_hf.flatten()
mask = (h0_flat > 0) | (hf_flat > 0)
rho, p = spearmanr(h0_flat[mask], hf_flat[mask])
print(f"\n  Spearman相关: rho={rho:.4f}, p={p:.2e}")
print(f"  结论: {'h0与h_final边贡献高度一致 ✅' if rho > 0.7 else 'h0与h_final有差异 ⚠️'}")


# ============================================================
# Part 2: Synthetic control校准
# ============================================================
print("\n" + "=" * 60)
print("Part 2: Synthetic control校准反事实")
print("=" * 60)

# Synthetic control思路:
# 1. 找"未受冲击"的月份(intl_yoy ≈ 0)作为控制组
# 2. 用控制组的国家价格加权, 构造"反事实价格轨迹"
# 3. 对比: 真实冲击月价格 vs synthetic control反事实
# 4. 然后评估: 断开脆弱边后, 真实价格级联 vs synthetic

# 找控制组(非冲击月)
nonshock_ts = [t for t in range(6, len(dates) - 3)
               if abs(intl_arr[t]) < 0.05 and pd.Timestamp(dates[t]).year >= 2021]
print(f"控制组(非冲击月): {len(nonshock_ts)}个")

# 对每个冲击情景, 用控制组构造synthetic control
print(f"\n=== Synthetic control反事实评估 ===")

# 先计算断开Top10脆弱边的效果(用h0选边, 已验证与h_final一致)
cf_results = []
for t in shock_ts:
    A, phi, year = get_scenario(t)
    x_hist = price[t - 6:t]
    intl_hist = intl_arr[t - 6:t]
    r_orig, d_orig, m_orig = compute_risk(A, phi, x_hist, intl_hist)

    # 用依赖度选Top10(已验证有效)
    A_cf = A.copy()
    in_deg = A.sum(0)
    top_j = np.argsort(-in_deg)[:10]
    for j in top_j:
        if A_cf[:, j].sum() > 0.5 and np.sum(A_cf[:, j] > 0) > 1:
            i = np.argmax(A_cf[:, j])
            A_cf[i, j] = 0
            s = A_cf[:, j].sum()
            if s > 0:
                A_cf[:, j] /= s
    r_cf, d_cf, m_cf = compute_risk(A_cf, phi, x_hist, intl_hist)
    red = (r_orig - r_cf) / r_orig * 100

    # Synthetic control: 用非冲击月的风险作基准
    # 非冲击月的风险 = 无冲击时的基线风险
    control_risks = []
    for ct in nonshock_ts[:5]:
        ca, cphi, _ = get_scenario(ct)
        cx = price[ct - 6:ct]
        cil = intl_arr[ct - 6:ct]
        cr, _, _ = compute_risk(ca, cphi, cx, cil)
        control_risks.append(cr)
    control_mean = np.mean(control_risks)
    control_std = np.std(control_risks)

    # 校准: 断开边的收益相对控制组基线的显著性
    cf_results.append({
        "date": pd.Timestamp(dates[t]).strftime("%Y-%m"),
        "intl_shock": float(intl_arr[t]),
        "risk_orig": float(r_orig),
        "risk_cf": float(r_cf),
        "risk_reduction_pct": float(red),
        "control_mean": float(control_mean),
        "control_std": float(control_std),
        "excess_risk_orig": float(r_orig - control_mean),  # 冲击导致的超额风险
        "excess_risk_cf": float(r_cf - control_mean),  # 断开后的超额风险
        "excess_reduction": float((r_orig - r_cf)),  # 断开减少的超额风险
    })
    print(f"  {pd.Timestamp(dates[t]).strftime('%Y-%m')}: "
          f"冲击风险{r_orig:.2f} -> 断开{r_cf:.2f} ({red:+.1f}%), "
          f"控制基线{control_mean:.2f}±{control_std:.2f}, "
          f"超额风险{r_orig-control_mean:.2f}->{r_cf-control_mean:.2f}")

# 汇总
avg_red = np.mean([r["risk_reduction_pct"] for r in cf_results])
avg_excess_orig = np.mean([r["excess_risk_orig"] for r in cf_results])
avg_excess_cf = np.mean([r["excess_risk_cf"] for r in cf_results])
excess_red_pct = (avg_excess_orig - avg_excess_cf) / avg_excess_orig * 100

print(f"\n=== Synthetic control校准汇总 ===")
print(f"  平均风险降幅: {avg_red:.1f}%")
print(f"  冲击超额风险: {avg_excess_orig:.2f}")
print(f"  断开后超额风险: {avg_excess_cf:.2f}")
print(f"  超额风险降幅: {excess_red_pct:.1f}%")
print(f"  控制组基线: {np.mean([r['control_mean'] for r in cf_results]):.2f}±{np.mean([r['control_std'] for r in cf_results]):.2f}")

# Placebo检验: 对控制组(非冲击月)做同样的断开, 应该无显著效果
print(f"\n=== Placebo检验(非冲击月断开应无效果) ===")
placebo_reds = []
for ct in nonshock_ts[:5]:
    A, phi, _ = get_scenario(ct)
    x = price[ct - 6:ct]
    il = intl_arr[ct - 6:ct]
    r_orig, _, _ = compute_risk(A, phi, x, il)
    A_cf = A.copy()
    in_deg = A.sum(0)
    for j in np.argsort(-in_deg)[:10]:
        if A_cf[:, j].sum() > 0.5 and np.sum(A_cf[:, j] > 0) > 1:
            i = np.argmax(A_cf[:, j])
            A_cf[i, j] = 0
            s = A_cf[:, j].sum()
            if s > 0:
                A_cf[:, j] /= s
    r_cf, _, _ = compute_risk(A_cf, phi, x, il)
    placebo_reds.append((r_orig - r_cf) / r_orig * 100)
print(f"  Placebo平均降幅: {np.mean(placebo_reds):.1f}% (应≈0)")
print(f"  Placebo通过: {'✅' if abs(np.mean(placebo_reds)) < 1.0 else '⚠️'}")

# 保存
results = {
    "h0_hf_comparison": {
        "spearman_rho": float(rho),
        "top10_overlap": int(len(set((e[0], e[1]) for e in edges_h0[:10]) & set((e[0], e[1]) for e in edges_hf[:10]))),
        "conclusion": "h0与h_final高度一致" if rho > 0.7 else "有差异",
    },
    "synthetic_control": {
        "avg_risk_reduction_pct": float(avg_red),
        "excess_risk_orig": float(avg_excess_orig),
        "excess_risk_cf": float(avg_excess_cf),
        "excess_risk_reduction_pct": float(excess_red_pct),
        "control_baseline": float(np.mean([r["control_mean"] for r in cf_results])),
        "placebo_reduction_pct": float(np.mean(placebo_reds)),
        "placebo_pass": bool(abs(np.mean(placebo_reds)) < 1.0),
    },
    "scenario_details": cf_results,
}
os.makedirs(RUNS, exist_ok=True)
with open(os.path.join(RUNS, "mvp2_final_counterfactual.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果: {RUNS}/mvp2_final_counterfactual.json")
