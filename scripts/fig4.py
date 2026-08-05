"""
Figure 4 重新设计: 聚焦论点, 表达清晰

新设计(2行2列):
a) Top10脆弱边: 双列水平柱状图(出口国+进口国), 清晰标注贡献值
b) 脆弱边流向图: 桑基图风格, 出口国→进口国, 宽度=贡献, 直观展示"冲击从哪传到哪"
c) Graph ODE vs 度中心性: 分组对比, 同一条边在两种指标下的排名差异
d) 俄罗斯出口边的脆弱性: 俄罗斯对各进口国的贡献分布, 突出最大贡献国
"""
import os
import sys
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
import torch
import json
from mvp1_train_v6 import GraphODEModelV6

PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
MODELS_DIR = os.environ.get("MODELS_DIR", str(BASE_DIR / "models"))
FIG_DIR = os.environ.get("FIG_DIR", str(BASE_DIR / "figures"))
RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

# 国家名缩写
NAME_MAP = {
    "Russian Federation": "Russia", "United States of America": "USA",
    "United Kingdom": "UK", "Iran (Islamic Republic of)": "Iran",
    "United Arab Emirates": "UAE", "South Africa": "S.Africa",
    "Korea, Republic of": "Korea", "Czechia": "Czech",
    "Bosnia and Herzegovina": "Bosnia", "TÃ¼rkiye": "TÃ¼rkiye",
}

def short(name):
    return NAME_MAP.get(name, name)[:14]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(f"{MODELS_DIR}/graph_ode_best.pt", map_location=device, weights_only=False)
model = GraphODEModelV6(ckpt["model_config"]["n_countries"], ckpt["model_config"]["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
countries = ckpt["countries"]
c2i = ckpt["c2i"]
N = 66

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

# 2022年3月
shock_ts = [t for t in range(6, len(dates)-3) if intl_arr[t]>0.15 and pd.Timestamp(dates[t]).year==2022]
t = shock_ts[2]
year = pd.Timestamp(dates[t]).year
A = np.zeros((N,N), dtype=np.float32)
for _, r in trade[trade["year"]==year-1].iterrows():
    if r["exporter"] in c2i and r["importer"] in c2i:
        A[c2i[r["exporter"]], c2i[r["importer"]]] = r["dependency"]
phi = np.zeros((N,3), dtype=np.float32)
sub = node_feat[node_feat["Year"]==year-1].set_index("Area")
for i, c in enumerate(countries):
    if c in sub.index:
        r = sub.loc[c]
        phi[i] = [r["self_sufficiency"], np.log1p(r["production"]), r["net_export_ratio"]]
x_hist = price[t-6:t]
intl_hist = intl_arr[t-6:t]

# 计算边贡献
with torch.no_grad():
    x = torch.from_numpy(x_hist).unsqueeze(0).to(device)
    mask = torch.ones_like(x)
    A_t = torch.from_numpy(A).unsqueeze(0).to(device)
    phi_t = torch.from_numpy(phi).unsqueeze(0).to(device)
    intl_t = torch.from_numpy(intl_hist).unsqueeze(0).to(device)
    B, H, Nn = x.shape
    x_rearr = (x * mask).permute(0,2,1).reshape(B*Nn, H, 1)
    _, h_gru = model.encoder(x_rearr)
    h0 = h_gru.squeeze(0).reshape(B, Nn, -1)
    export_ratio = phi_t[:,:,2:3]
    export_weight = torch.sigmoid(export_ratio*2)
    intl_feat = model.intl_encoder(intl_t[:,-1:].unsqueeze(-1))
    h0 = h0 + intl_feat * export_weight
    h = h0[0]; phi_s = phi_t[0]; A_s = A_t[0]
    spread_module = model.ode_func.spread
    h_phi = torch.cat([h, phi_s], dim=-1)
    q = spread_module.W_q(h_phi); k = spread_module.W_k(h_phi)
    attn = torch.matmul(q, k.T) / spread_module.scale
    attn = attn * A_s
    attn_softmax = torch.softmax(attn, dim=0)
    attn_scaled = attn_softmax * A_s.sum(0, keepdim=True).clamp(min=1e-6)
    h_diff = (h.unsqueeze(0) - h.unsqueeze(1))
    h_diff_norm = h_diff.norm(dim=-1)
    edge_contrib = (attn_scaled * h_diff_norm).cpu().numpy()

# 收集所有边
edges = []
for i in range(N):
    for j in range(N):
        if edge_contrib[i,j] > 0:
            edges.append((i, j, edge_contrib[i,j], countries[i], countries[j]))
edges.sort(key=lambda x: -x[2])

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35,
                       left=0.08, right=0.96, top=0.95, bottom=0.07)

# ============================================================
# a) Top10脆弱边: 清晰的双列水平柱状图
# ============================================================
ax_a = fig.add_subplot(gs[0, 0])
top10 = edges[:10]
labels = [f"{short(e[3])} > {short(e[4])}" for e in top10]
vals = [e[2] for e in top10]
# 颜色: 俄罗斯红, 乌克兰橙, 其他蓝
colors_a = []
for e in top10:
    if "Russian" in e[3]:
        colors_a.append("#e41a1c")
    elif "Ukraine" in e[3]:
        colors_a.append("#ff7f0e")
    else:
        colors_a.append("#3182bd")

y_pos = np.arange(len(top10))[::-1]
bars = ax_a.barh(y_pos, vals, color=colors_a, edgecolor="black", linewidth=0.5, height=0.7)
ax_a.set_yticks(y_pos)
ax_a.set_yticklabels(labels, fontsize=7)
ax_a.set_xlabel("Cascade contribution")
ax_a.set_title("a) Top-10 vulnerable edges (Mar 2022)")
# 数值标注在柱右侧
for i, (yp, v) in enumerate(zip(y_pos, vals)):
    ax_a.text(v + 0.005, yp, f"{v:.3f}", va="center", fontsize=6)

red_p = mpatches.Patch(color="#e41a1c", label="Russia origin")
orange_p = mpatches.Patch(color="#ff7f0e", label="Ukraine origin")
blue_p = mpatches.Patch(color="#3182bd", label="Other origin")
ax_a.legend(handles=[red_p, orange_p, blue_p], loc="lower right", fontsize=6)

# ============================================================
# b) 脆弱边流向: 出口国→进口国的贡献热图
# ============================================================
ax_b = fig.add_subplot(gs[0, 1])
# 取Top10边的出口国和进口国, 构建贡献矩阵
top_exporters = list(dict.fromkeys(e[3] for e in top10))  # 去重保序
top_importers = list(dict.fromkeys(e[4] for e in top10))
contrib_matrix = np.zeros((len(top_exporters), len(top_importers)))
for e in top10:
    ei = top_exporters.index(e[3])
    ij = top_importers.index(e[4])
    contrib_matrix[ei, ij] = e[2]

im = ax_b.imshow(contrib_matrix, cmap="YlOrRd", aspect="auto", interpolation="nearest")
ax_b.set_xticks(range(len(top_importers)))
ax_b.set_yticks(range(len(top_exporters)))
ax_b.set_xticklabels([short(c) for c in top_importers], rotation=45, ha="right", fontsize=6.5)
ax_b.set_yticklabels([short(c) for c in top_exporters], fontsize=6.5)
# 在非零格子标注数值
for i in range(len(top_exporters)):
    for j in range(len(top_importers)):
        if contrib_matrix[i, j] > 0:
            ax_b.text(j, i, f"{contrib_matrix[i,j]:.3f}", ha="center", va="center",
                      fontsize=6, color="black" if contrib_matrix[i,j] < 0.2 else "white")
ax_b.set_xlabel("Importer")
ax_b.set_ylabel("Exporter")
ax_b.set_title("b) Vulnerable edge flow (exporter -> importer)")
cbar = plt.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
cbar.set_label("Cascade contribution", fontsize=7)
cbar.ax.tick_params(labelsize=6)

# ============================================================
# c) Graph ODE vs 度中心性: 排名对比
# ============================================================
ax_c = fig.add_subplot(gs[1, 0])
out_deg = A.sum(1)  # 出口度中心性
# 对Top10边, 对比两种指标
graph_ode_ranks = list(range(1, 11))  # Graph ODE排名1-10
# 度中心性排名: 这条边的出口国的度中心性在所有出口国中的排名
all_out_deg = [(i, out_deg[i]) for i in range(N)]
all_out_deg.sort(key=lambda x: -x[1])
deg_rank_map = {idx[0]: r+1 for r, idx in enumerate(all_out_deg)}
deg_ranks = [deg_rank_map[e[0]] for e in top10]

x_pos = np.arange(10)
width = 0.35
bars1 = ax_c.bar(x_pos - width/2, graph_ode_ranks, width, color="#3182bd",
                 edgecolor="black", linewidth=0.5, label="Graph ODE rank")
bars2 = ax_c.bar(x_pos + width/2, deg_ranks, width, color="#fdbb84",
                 edgecolor="black", linewidth=0.5, label="Degree centrality rank")
ax_c.set_xticks(x_pos)
ax_c.set_xticklabels([f"E{r+1}" for r in range(10)], fontsize=6.5)
ax_c.set_ylabel("Rank (1=most important)")
ax_c.set_title("c) Graph ODE vs degree centrality ranking")
ax_c.legend(fontsize=6.5)
ax_c.set_ylim(0, max(max(deg_ranks), 10) + 2)
# 标注: 排名差异大的边
for i, (gr, dr) in enumerate(zip(graph_ode_ranks, deg_ranks)):
    if abs(gr - dr) >= 3:
        ax_c.annotate(f"{short(top10[i][3])[:6]}>{short(top10[i][4])[:6]}",
                      (i, max(gr, dr) + 0.5), fontsize=4.5, ha="center")

# ============================================================
# d) 出口国脆弱性分布: 按出口国聚合的边贡献
# ============================================================
ax_d = fig.add_subplot(gs[1, 1])
# 按出口国聚合Top30边的贡献
top30 = edges[:30]
exporter_contrib = {}
for e in top30:
    name = short(e[3])
    if name not in exporter_contrib:
        exporter_contrib[name] = []
    exporter_contrib[name].append(e[2])

# 按总贡献排序
exporter_total = {k: sum(v) for k, v in exporter_contrib.items()}
sorted_exporters = sorted(exporter_total.keys(), key=lambda x: -exporter_total[x])[:8]

# 堆叠柱状图: 每个出口国的各条边贡献
bottom = np.zeros(len(sorted_exporters))
colors_d = plt.cm.Set2(np.linspace(0, 1, 10))
for edge_idx in range(10):  # 最多10条边
    vals_d = []
    for exp in sorted_exporters:
        if edge_idx < len(exporter_contrib[exp]):
            vals_d.append(exporter_contrib[exp][edge_idx])
        else:
            vals_d.append(0)
    if sum(vals_d) > 0:
        ax_d.bar(range(len(sorted_exporters)), vals_d, bottom=bottom,
                 color=colors_d[edge_idx], edgecolor="black", linewidth=0.3, width=0.6)
        bottom += np.array(vals_d)

ax_d.set_xticks(range(len(sorted_exporters)))
ax_d.set_xticklabels(sorted_exporters, rotation=30, ha="right", fontsize=6.5)
ax_d.set_ylabel("Total cascade contribution")
ax_d.set_title("d) Exporter vulnerability (top-30 edges aggregated)")
# 标注总数
for i, exp in enumerate(sorted_exporters):
    total = exporter_total[exp]
    ax_d.text(i, total + 0.01, f"{total:.2f}", ha="center", fontsize=5.5)

plt.savefig(f"{FIG_DIR}/figure4_vulnerable_edges.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{FIG_DIR}/figure4_vulnerable_edges.pdf", bbox_inches="tight")
print(f"Saved: {FIG_DIR}/figure4_vulnerable_edges.png/pdf")
plt.close()
