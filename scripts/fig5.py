"""Figure 5 修正版: 修复遮挡"""
import sys
sys.path.insert(0, "/home/csh/FAO_3_RL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json

FIG_DIR = "/home/csh/FAO_3_RL/figures"
RUNS = "/home/csh/FAO_3_RL/runs"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

with open(f"{RUNS}/figure_real_data.json") as f:
    real = json.load(f)
with open(f"{RUNS}/mvp2_final_counterfactual.json") as f:
    cf = json.load(f)

scenarios = cf["scenario_details"]
months = [s["date"] for s in scenarios]
risk_orig = [s["risk_orig"] for s in scenarios]
risk_cf = [s["risk_cf"] for s in scenarios]
red_pct = [s["risk_reduction_pct"] for s in scenarios]
excess_orig = [s["excess_risk_orig"] for s in scenarios]
excess_cf = [s["excess_risk_cf"] for s in scenarios]
control_mean = cf["synthetic_control"]["control_baseline"]
placebo = cf["synthetic_control"]["placebo_reduction_pct"]

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.4,
                       left=0.06, right=0.96, top=0.95, bottom=0.07)

# a) 断开vs多元化
ax_a = fig.add_subplot(gs[0, 0])
interv = real["intervention"]
methods = ["Sever top-10\nedges", "Diversify\ntop-10 (+3)", "Diversify\nall (+5)"]
means = [np.mean(interv["cutoff"]), np.mean(interv["diversify_3"]), np.mean(interv["diversify_5"])]
stds = [np.std(interv["cutoff"]), np.std(interv["diversify_3"]), np.std(interv["diversify_5"])]
colors_a = ["#2ca02c", "#ff7f0e", "#d62728"]
bars = ax_a.bar(methods, means, yerr=stds, color=colors_a, edgecolor="black",
                linewidth=0.7, capsize=3, width=0.5)
ax_a.axhline(y=0, color="black", linewidth=0.8)
ax_a.set_ylabel("Systemic risk change (%)")
ax_a.set_title("a) Sever vs diversify (22 scenarios)")
for bar, v, s in zip(bars, means, stds):
    y_pos = v + s + 0.15 if v >= 0 else v - s - 0.35
    ax_a.text(bar.get_x() + bar.get_width()/2, y_pos, f"{v:+.1f}%",
              ha="center", fontsize=7, fontweight="bold")
ax_a.set_ylim(min(means) - 1, max(means) + 1)

# b) 逐月反事实
ax_b = fig.add_subplot(gs[0, 1])
x = np.arange(len(months))
width = 0.35
ax_b.bar(x - width/2, risk_orig, width, label="Original", color="#e41a1c", edgecolor="black", linewidth=0.5)
ax_b.bar(x + width/2, risk_cf, width, label="After severing", color="#2ca02c", edgecolor="black", linewidth=0.5)
ax_b.axhline(y=control_mean, color="gray", linestyle="--", linewidth=1, label=f"Control ({control_mean:.1f})")
ax_b.set_xticks(x)
ax_b.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_b.set_ylabel("Systemic risk")
ax_b.set_title("b) Monthly counterfactual (2022)")
ax_b.legend(loc="upper right", fontsize=5.5)

# c) Synthetic control
ax_c = fig.add_subplot(gs[0, 2])
ax_c.bar(x - width/2, excess_orig, width, label="Excess (orig)", color="#e41a1c", edgecolor="black", linewidth=0.5)
ax_c.bar(x + width/2, excess_cf, width, label="Excess (severed)", color="#2ca02c", edgecolor="black", linewidth=0.5)
ax_c.axhline(y=0, color="black", linewidth=0.8)
ax_c.set_xticks(x)
ax_c.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_c.set_ylabel("Excess systemic risk")
ax_c.set_title("c) Synthetic control: excess risk")
ax_c.legend(loc="upper right", fontsize=5.5)

# d) Placebo检验
ax_d = fig.add_subplot(gs[1, 0])
labels_p = ["Shock months\n(2022)", "Placebo\n(non-shock)"]
vals_p = [np.mean(red_pct), placebo]
colors_p = ["#e41a1c", "#bdbdbd"]
bars = ax_d.bar(labels_p, vals_p, color=colors_p, edgecolor="black", linewidth=0.7, width=0.5)
ax_d.axhline(y=0, color="black", linewidth=0.8)
ax_d.set_ylabel("Risk reduction (%)")
ax_d.set_title("d) Placebo test")
for bar, v in zip(bars, vals_p):
    ax_d.text(bar.get_x() + bar.get_width()/2, v + 0.05, f"{v:.1f}%",
              ha="center", fontsize=8)
ax_d.text(0.5, 0.2, "Placebo ~ 0\n-> shock-specific", transform=ax_d.transAxes,
          fontsize=6, ha="center", style="italic", color="gray")

# e) 剂量反应
ax_e = fig.add_subplot(gs[1, 1])
dose = real["dose_response"]
n_severs = sorted(set(d["n_sever"] for d in dose))
avg_reds = []
std_reds = []
for n in n_severs:
    reds_n = [d["reduction"] for d in dose if d["n_sever"] == n]
    avg_reds.append(np.mean(reds_n))
    std_reds.append(np.std(reds_n))
ax_e.plot(n_severs, avg_reds, "o-", color="#3182bd", markersize=5, linewidth=1.5)
ax_e.fill_between(n_severs, np.array(avg_reds)-np.array(std_reds),
                  np.array(avg_reds)+np.array(std_reds), alpha=0.2, color="#3182bd")
ax_e.axhline(y=0, color="black", linewidth=0.5)
ax_e.set_xlabel("Number of edges severed")
ax_e.set_ylabel("Risk reduction (%)")
ax_e.set_title("e) Dose-response (5 scenarios)")
# 标注放在右下角避免遮挡
ax_e.text(0.95, 0.05, "Non-monotonic:\nrenormalization\neffect at 6-8 edges",
          transform=ax_e.transAxes, fontsize=5.5, ha="right", va="bottom",
          color="gray", style="italic")

# f) 逐月风险降幅
ax_f = fig.add_subplot(gs[1, 2])
colors_f = ["#2ca02c" if r > 0 else "#e41a1c" for r in red_pct]
ax_f.bar(x, red_pct, color=colors_f, edgecolor="black", linewidth=0.5, width=0.6)
ax_f.axhline(y=0, color="black", linewidth=0.5)
ax_f.axhline(y=np.mean(red_pct), color="blue", linestyle="--", linewidth=1,
             label=f"Mean ({np.mean(red_pct):.1f}%)")
ax_f.set_xticks(x)
ax_f.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_f.set_ylabel("Risk reduction (%)")
ax_f.set_title("f) Monthly risk reduction (severing top-10)")
ax_f.legend(fontsize=6, loc="upper right")

plt.savefig(f"{FIG_DIR}/figure5_counterfactual.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{FIG_DIR}/figure5_counterfactual.pdf", bbox_inches="tight")
print(f"Saved: {FIG_DIR}/figure5_counterfactual.png/pdf")
plt.close()
