"""
Figure 2 修正版: 修复遮挡问题
- 增大figsize和间距
- 子图a: 日期标签旋转45度防重叠
- 子图b: 热图字体调小, 避免数字重叠
- 子图d: 散点标注偏移防遮挡
- 子图e: 图例位置调整
- 子图f: 双轴图例放外面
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
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch
from mvp1_train_v6 import GraphODEModelV6

PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
MODELS_DIR = os.environ.get("MODELS_DIR", str(BASE_DIR / "models"))
FIG_DIR = os.environ.get("FIG_DIR", str(BASE_DIR / "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "axes.grid": False,
})

wheat = pd.read_parquet(f"{PROCESSED}/price_returns_panel.parquet")
wheat = wheat[wheat["commodity"] == "Wheat"]
intl = pd.read_parquet(f"{PROCESSED}/international_shock.parquet")
intl_wheat = intl[intl["commodity"] == "Wheat"]
trade = pd.read_parquet(f"{PROCESSED}/wheat_trade_graph.parquet")
node_feat = pd.read_parquet(f"{PROCESSED}/wheat_node_features.parquet")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(f"{MODELS_DIR}/graph_ode_best.pt", map_location=device, weights_only=False)
model = GraphODEModelV6(ckpt["model_config"]["n_countries"], ckpt["model_config"]["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
countries = ckpt["countries"]
c2i = ckpt["c2i"]
N = 66

pivot = wheat.pivot_table(index="date", columns="country", values="yoy_return_winsor")
pivot = pivot[[c for c in countries if c in pivot.columns]]
dates = sorted(pivot.index)
price = np.nan_to_num(pivot.reindex(columns=countries).values.astype(np.float32), nan=0)
intl_pv = intl_wheat.set_index("date")["intl_yoy_return"]
intl_arr = np.array([intl_pv.get(d, 0.0) for d in dates], dtype=np.float32)

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.4,
                       left=0.06, right=0.96, top=0.95, bottom=0.07)

# a) 2022俄乌月度价格级联
ax_a = fig.add_subplot(gs[0, 0])
countries_show = ["Ukraine", "Egypt", "United States of America", "France"]
colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
for c, col in zip(countries_show, colors):
    sub = wheat[(wheat["country"] == c) & (wheat["Year"].isin([2021, 2022]))].sort_values("date")
    sub = sub[sub["date"] >= "2021-06-01"]
    ax_a.plot(sub["date"], sub["yoy_return_winsor"], label=c[:12], color=col, linewidth=1.2)
intl_sub = intl_wheat[intl_wheat["date"] >= "2021-06-01"].sort_values("date")
ax_a.plot(intl_sub["date"], intl_sub["intl_yoy_return"], label="Intl (WB)",
          color="black", linewidth=1.5, linestyle="--")
ax_a.axhline(y=0, color="gray", linewidth=0.5)
ax_a.axvline(x=pd.Timestamp("2022-02-24"), color="red", linewidth=0.8, linestyle=":", alpha=0.7)
ax_a.text(pd.Timestamp("2022-03-01"), 0.62, "Feb 2022", fontsize=6, color="red")
ax_a.set_ylabel("YoY log return")
ax_a.set_title("a) 2022 wheat price cascade")
ax_a.legend(loc="upper left", framealpha=0.8, ncol=2)
ax_a.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax_a.tick_params(axis="x", rotation=45)

# b) 跨国相关性热图
ax_b = fig.add_subplot(gs[0, 1])
key_countries = ["Ukraine", "Russian Federation", "Egypt", "United States of America",
                 "France", "Germany", "China, mainland", "India", "Italy", "Japan"]
pivot_corr = wheat[wheat["Year"].between(2020, 2022)].pivot_table(
    index="date", columns="country", values="yoy_return_winsor")
avail = [c for c in key_countries if c in pivot_corr.columns]
corr = pivot_corr[avail].corr()
im = ax_b.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
short_names_map = {"Ukraine": "Ukraine", "Russian Federation": "Russia", "Egypt": "Egypt",
                   "United States of America": "USA", "France": "France", "Germany": "Germany",
                   "China, mainland": "China", "India": "India", "Italy": "Italy", "Japan": "Japan"}
short_names = [short_names_map[c] for c in avail]
ax_b.set_xticks(range(len(avail)))
ax_b.set_yticks(range(len(avail)))
ax_b.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
ax_b.set_yticklabels(short_names, fontsize=6)
for i in range(len(avail)):
    for j in range(len(avail)):
        val = corr.values[i, j]
        text_color = "white" if abs(val) > 0.7 else "black"
        ax_b.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=4.5, color=text_color)
ax_b.set_title("b) Cross-country price correlation")
cbar = plt.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=6)

# c) 冲击vs非冲击
ax_c = fig.add_subplot(gs[0, 2])
shock_dates = set(intl_wheat[intl_wheat["intl_yoy_return"] > 0.15]["date"])
nonshock_dates = set(intl_wheat[intl_wheat["intl_yoy_return"].abs() <= 0.1]["date"])
shock_panel = wheat[wheat["date"].isin(shock_dates)]
nonshock_panel = wheat[wheat["date"].isin(nonshock_dates)]
shock_rate = (shock_panel["yoy_return_winsor"].abs() > 0.3).mean() * 100
nonshock_rate = (nonshock_panel["yoy_return_winsor"].abs() > 0.3).mean() * 100
bars = ax_c.bar(["Non-shock\nmonths", "Shock\nmonths"], [nonshock_rate, shock_rate],
                color=["#bdbdbd", "#e41a1c"], edgecolor="black", linewidth=0.5, width=0.5)
ax_c.set_ylabel("% countries with |return| > 0.3")
ax_c.set_title("c) Cascade signal: shock vs non-shock")
for bar, v in zip(bars, [nonshock_rate, shock_rate]):
    ax_c.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
ax_c.set_ylim(0, max(shock_rate, nonshock_rate) * 1.2)

# d) 衰减-传播分解
ax_d = fig.add_subplot(gs[1, 0])
t = None
for i, d in enumerate(dates):
    if pd.Timestamp(d).year == 2022 and pd.Timestamp(d).month == 3:
        t = i; break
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
x_hist = price[t - 6:t]
intl_hist = intl_arr[t - 6:t]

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
    h = h0[0]; phi_s = phi_t[0]; A_s = A_t[0]
    decay = model.ode_func.decay(h, phi_s) * h
    spread = model.ode_func.spread(h, A_s, phi_s)
    decay_norm = decay.norm(dim=-1).cpu().numpy()
    spread_norm = spread.norm(dim=-1).cpu().numpy()

total = decay_norm + spread_norm
top_idx = np.argsort(-total)[:12]
sc = ax_d.scatter(decay_norm[top_idx], spread_norm[top_idx], c=range(12), cmap="viridis",
                  s=50, edgecolor="black", linewidth=0.5, zorder=5)
# 标注偏移防遮挡
offsets = [(0.002, 0.002), (0.002, -0.003), (-0.008, 0.002), (0.002, 0.002),
           (0.002, -0.003), (-0.01, 0.002), (0.002, 0.002), (-0.008, -0.003),
           (0.002, 0.002), (0.002, -0.003), (-0.01, 0.002), (0.002, 0.002)]
for i, (idx, (dx, dy)) in enumerate(zip(top_idx, offsets)):
    ax_d.annotate(countries[idx][:8], (decay_norm[idx], spread_norm[idx]),
                  xytext=(decay_norm[idx]+dx, spread_norm[idx]+dy), fontsize=5, ha="left",
                  arrowprops=dict(arrowstyle="-", color="gray", lw=0.3))
ax_d.set_xlabel("Decay term (recovery)")
ax_d.set_ylabel("Spread term (transmission)")
ax_d.set_title("d) Decay-spread decomposition (Mar 2022)")
ax_d.axline((0, 0), slope=1, color="gray", linestyle=":", linewidth=0.5)

# e) 潜在状态演化
ax_e = fig.add_subplot(gs[1, 1])
with torch.no_grad():
    h_evol = []
    h_curr = h.clone()
    for step in range(31):
        h_evol.append(h_curr.cpu().numpy())
        dhdt = model.ode_func(0, (h_curr, A_s, phi_s))
        h_curr = h_curr + dhdt * 0.1
    h_evol = np.array(h_evol)

show_countries_idx = [c2i[c] for c in ["Ukraine", "Egypt", "Russian Federation", "France", "Japan"] if c in c2i]
show_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
show_names = ["Ukraine", "Egypt", "Russia", "France", "Japan"]
for idx, col, name in zip(show_countries_idx, show_colors, show_names):
    h_norm = np.linalg.norm(h_evol[:, idx, :], axis=1)
    ax_e.plot(np.linspace(0, 3, 31), h_norm, label=name, color=col, linewidth=1.2)
ax_e.set_xlabel("ODE integration time")
ax_e.set_ylabel("Latent state norm")
ax_e.set_title("e) Latent state evolution (ODE)")
ax_e.legend(loc="best", framealpha=0.8, ncol=2)

# f) 2022各月系统性风险
ax_f = fig.add_subplot(gs[1, 2])
shock_ts_2022 = [t for t in range(6, len(dates)-3)
                 if intl_arr[t] > 0.15 and pd.Timestamp(dates[t]).year == 2022]
risk_by_month = []
intl_by_month = []
month_labels = []
for t in shock_ts_2022:
    A_m = np.zeros((N,N), dtype=np.float32)
    yr = pd.Timestamp(dates[t]).year
    for _, r in trade[trade["year"]==yr-1].iterrows():
        if r["exporter"] in c2i and r["importer"] in c2i:
            A_m[c2i[r["exporter"]], c2i[r["importer"]]] = r["dependency"]
    phi_m = np.zeros((N,3), dtype=np.float32)
    sub_m = node_feat[node_feat["Year"]==yr-1].set_index("Area")
    for i, c in enumerate(countries):
        if c in sub_m.index:
            r = sub_m.loc[c]
            phi_m[i] = [r["self_sufficiency"], np.log1p(r["production"]), r["net_export_ratio"]]
    x_m = price[t-6:t]; il_m = intl_arr[t-6:t]
    with torch.no_grad():
        xt = torch.from_numpy(x_m).unsqueeze(0).to(device)
        At = torch.from_numpy(A_m).unsqueeze(0).to(device)
        pt = torch.from_numpy(phi_m).unsqueeze(0).to(device)
        it = torch.from_numpy(il_m).unsqueeze(0).to(device)
        m_t = torch.ones_like(xt)
        out = model(xt, m_t, At, it, pt)
        d = torch.sigmoid(out["direction"]).squeeze(0).cpu().numpy()
        mag = out["magnitude"].squeeze(0).cpu().numpy()
    risk = np.sum(np.abs(mag)*d*(1-phi_m[:,0]))
    risk_by_month.append(risk)
    intl_by_month.append(intl_arr[t])
    month_labels.append(pd.Timestamp(dates[t]).strftime("%b"))

x_pos = range(len(month_labels))
bars = ax_f.bar(x_pos, risk_by_month, color="#e41a1c", edgecolor="black", linewidth=0.5,
                alpha=0.7, width=0.6, label="SysRisk")
ax_f2 = ax_f.twinx()
ax_f2.plot(x_pos, intl_by_month, "ko-", markersize=4, linewidth=1, label="Intl shock")
ax_f.set_xticks(x_pos)
ax_f.set_xticklabels(month_labels, fontsize=6.5)
ax_f.set_ylabel("Systemic risk", color="#e41a1c")
ax_f2.set_ylabel("Intl price shock (yoy)", color="black")
ax_f.set_title("f) Monthly systemic risk (2022)")
ax_f.tick_params(axis="y", labelcolor="#e41a1c")
# 合并图例
lines1, labels1 = ax_f.get_legend_handles_labels()
lines2, labels2 = ax_f2.get_legend_handles_labels()
ax_f.legend(lines1+lines2, labels1+labels2, loc="upper left", fontsize=5.5, framealpha=0.8)

plt.savefig(f"{FIG_DIR}/figure2_architecture.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{FIG_DIR}/figure2_architecture.pdf", bbox_inches="tight")
print(f"保存: {FIG_DIR}/figure2_architecture.png/pdf")
plt.close()
