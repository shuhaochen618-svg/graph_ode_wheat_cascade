"""Figure 3 修正版: 修复遮挡"""
import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json

FIG_DIR = os.environ.get("FIG_DIR", str(BASE_DIR / "figures"))
RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

with open(f"{RUNS}/mvp1_v6_results.json") as f:
    v6 = json.load(f)
with open(f"{RUNS}/figure_real_data.json") as f:
    real = json.load(f)
with open(f"{RUNS}/ablation_5seed.json") as f:
    abl = json.load(f)

models = ["Persistence", "SIR", "LinearVAR", "GraphODE"]
colors = ["#bdbdbd", "#fdbb84", "#74c476", "#3182bd"]
auc_means = [v6[m]["auc_mean"] for m in models]
auc_stds = [v6[m]["auc_std"] for m in models]
p10_means = [v6[m]["p10_mean"] for m in models]
rmse_means = [v6[m]["rmse_mean"] for m in models]

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.4,
                       left=0.06, right=0.96, top=0.95, bottom=0.07)

# a) AUC对比
ax_a = fig.add_subplot(gs[0, 0])
x = np.arange(len(models))
bars = ax_a.bar(x, auc_means, yerr=auc_stds, color=colors, edgecolor="black",
                linewidth=0.7, capsize=3, width=0.55)
for bar, v, s in zip(bars, auc_means, auc_stds):
    ax_a.text(bar.get_x() + bar.get_width()/2, v + s + 0.015,
              f"{v:.3f}", ha="center", fontsize=6.5)
# Δ标注放在图内右侧
ax_a.annotate("", xy=(3.4, auc_means[1]), xytext=(3.4, auc_means[3]),
              arrowprops=dict(arrowstyle="<->", color="red", lw=1.2))
ax_a.text(3.55, (auc_means[1]+auc_means[3])/2, f"+{auc_means[3]-auc_means[1]:.3f}",
          fontsize=6.5, color="red", va="center")
ax_a.set_xticks(x)
ax_a.set_xticklabels(models, rotation=20, ha="right", fontsize=7)
ax_a.set_ylabel("AUC")
ax_a.set_title("a) Cascade prediction AUC")
ax_a.set_ylim(0.4, 0.92)
ax_a.axhline(y=0.5, color="gray", linestyle=":", linewidth=0.5)

# b) P@10和RMSE
ax_b = fig.add_subplot(gs[0, 1])
width = 0.3
bars1 = ax_b.bar(x - width/2, p10_means, width, color=colors, edgecolor="black",
                 linewidth=0.5, label="P@10")
ax_b.set_ylabel("Precision@10")
ax_b.set_xticks(x)
ax_b.set_xticklabels(models, rotation=20, ha="right", fontsize=7)
ax_b.set_ylim(0, 1)
ax_b2 = ax_b.twinx()
bars2 = ax_b2.bar(x + width/2, rmse_means, width, color=[c+"80" for c in colors],
                  edgecolor="black", linewidth=0.5, label="RMSE")
ax_b2.set_ylabel("RMSE")
ax_b2.set_ylim(0, max(rmse_means)*1.3)
lines1, labels1 = ax_b.get_legend_handles_labels()
lines2, labels2 = ax_b2.get_legend_handles_labels()
ax_b.legend(lines1+lines2, labels1+labels2, loc="upper left", fontsize=6)
ax_b.set_title("b) Precision@10 & RMSE")

# c) 多seed稳定性
ax_c = fig.add_subplot(gs[0, 2])
np.random.seed(42)
for i, m in enumerate(models):
    seeds = v6[m].get("auc_seeds", [v6[m]["auc_mean"]]*3)
    jitter = np.random.normal(0, 0.06, len(seeds))
    ax_c.scatter(np.full(len(seeds), i) + jitter, seeds, color=colors[i], s=25,
                 edgecolor="black", linewidth=0.5, zorder=3)
    ax_c.errorbar(i, np.mean(seeds), yerr=np.std(seeds), fmt="none",
                  color="black", capsize=4, linewidth=1.2, zorder=2)
ax_c.set_xticks(range(len(models)))
ax_c.set_xticklabels(models, rotation=20, ha="right", fontsize=7)
ax_c.set_ylabel("AUC (individual seeds)")
ax_c.set_title("c) Multi-seed stability")
ax_c.axhline(y=0.5, color="gray", linestyle=":", linewidth=0.5)
ax_c.set_ylim(0.3, 0.95)

# d) 贸易图依赖性(箱线图)
ax_d = fig.add_subplot(gs[1, 0])
dep = real["dependency"]
dep_data = [dep["original"], dep["severed"], dep["diversified"]]
positions = [1, 2, 3]
labels_d = ["Original", "No edges\n(A=0)", "Edge added"]
colors_d = ["#3182bd", "#e41a1c", "#fdbb84"]
bp = ax_d.boxplot(dep_data, positions=positions, widths=0.5, patch_artist=True,
                  medianprops=dict(color="black", linewidth=1.5),
                  flierprops=dict(marker="o", markersize=3))
for patch, col in zip(bp["boxes"], colors_d):
    patch.set_facecolor(col); patch.set_alpha(0.7)
ax_d.set_xticks(positions)
ax_d.set_xticklabels(labels_d, fontsize=7)
ax_d.set_ylabel("Magnitude change (%)")
ax_d.set_title("d) Trade graph dependency (22 scenarios)")
ax_d.axhline(y=0, color="black", linewidth=0.5)

# e) 消融实验
ax_e = fig.add_subplot(gs[1, 1])
abl_names = ["Full\nmodel", "w/o node\nfeatures", "w/o directional\nlabels", "w/o export-wt\nshock"]
abl_vals = [abl["full"]["auc_mean"], abl["no_phi"]["auc_mean"],
            abl["abs_label"]["auc_mean"], abl["uniform_shock"]["auc_mean"]]
abl_stds = [abl["full"]["auc_std"], abl["no_phi"]["auc_std"],
            abl["abs_label"]["auc_std"], abl["uniform_shock"]["auc_std"]]
colors_ab = ["#3182bd", "#fdae6b", "#fdae6b", "#fdae6b"]
bars = ax_e.bar(range(len(abl_names)), abl_vals, yerr=abl_stds, color=colors_ab,
                edgecolor="black", linewidth=0.5, capsize=3, width=0.55)
ax_e.set_xticks(range(len(abl_names)))
ax_e.set_xticklabels(abl_names, fontsize=6.5)
ax_e.set_ylabel("AUC")
ax_e.set_title("e) Ablation study (5 seeds)")
ax_e.set_ylim(0.5, 0.88)
ax_e.axhline(y=abl_vals[0], color="#3182bd", linestyle="--", linewidth=0.8, alpha=0.5)
for bar, v in zip(bars, abl_vals):
    ax_e.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
              ha="center", fontsize=6.5)

# f) 预测校准
ax_f = fig.add_subplot(gs[1, 2])
calib = real["calibration"]
preds = [c["pred"] for c in calib]
actuals = [c["actual"] for c in calib]
ns = [c["n"] for c in calib]
sizes = [n / max(ns) * 150 + 40 for n in ns]
ax_f.scatter(preds, actuals, s=sizes, color="#3182bd", edgecolor="black", linewidth=0.5, alpha=0.7)
ax_f.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
# 标注放在点上方
for p, a in zip(preds, actuals):
    ax_f.annotate(f"{a:.2f}", (p, a), fontsize=5, ha="center", va="bottom",
                  xytext=(0, 4), textcoords="offset points")
ax_f.set_xlabel("Predicted probability")
ax_f.set_ylabel("Actual cascade rate")
ax_f.set_title("f) Prediction calibration (test set)")
ax_f.set_xlim(0.35, 0.9)
ax_f.set_ylim(0, 1.05)
ax_f.legend(loc="upper left", fontsize=6)
ax_f.text(0.95, 0.1, "Bubble size\n= sample count", transform=ax_f.transAxes,
          fontsize=5, color="gray", ha="right")

plt.savefig(f"{FIG_DIR}/figure3_results.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{FIG_DIR}/figure3_results.pdf", bbox_inches="tight")
print(f"保存: {FIG_DIR}/figure3_results.png/pdf")
plt.close()
