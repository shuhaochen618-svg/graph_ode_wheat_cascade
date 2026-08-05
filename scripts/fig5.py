"""Generate Figure 5 counterfactual stress-test panels."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
FIG_DIR = Path(os.environ.get("FIG_DIR", str(BASE_DIR / "figures")))
RUNS = Path(os.environ.get("RUNS_DIR", str(BASE_DIR / "runs")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    }
)

with open(RUNS / "figure_real_data.json", encoding="utf-8") as f:
    real = json.load(f)
with open(RUNS / "mvp2_final_counterfactual.json", encoding="utf-8") as f:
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
gs = fig.add_gridspec(
    2, 3, hspace=0.45, wspace=0.4, left=0.06, right=0.96, top=0.95, bottom=0.07
)

# a) Edge removal vs. edge addition
ax_a = fig.add_subplot(gs[0, 0])
interv = real["intervention"]
methods = [
    "Remove top-10\nconcentrated edges",
    "Add edges to\ntop-10 (+3)",
    "Add edges to\nall (+5)",
]
means = [
    np.mean(interv["cutoff"]),
    np.mean(interv["diversify_3"]),
    np.mean(interv["diversify_5"]),
]
stds = [
    np.std(interv["cutoff"]),
    np.std(interv["diversify_3"]),
    np.std(interv["diversify_5"]),
]
colors_a = ["#2ca02c", "#ff7f0e", "#d62728"]
bars = ax_a.bar(
    methods,
    means,
    yerr=stds,
    color=colors_a,
    edgecolor="black",
    linewidth=0.7,
    capsize=3,
    width=0.5,
)
ax_a.axhline(y=0, color="black", linewidth=0.8)
ax_a.set_ylabel("Risk reduction (%)")
ax_a.set_title("a) Edge removal vs. edge addition (22 scenarios)")
for bar, value, std in zip(bars, means, stds):
    y_pos = value + std + 0.15 if value >= 0 else value - std - 0.35
    ax_a.text(
        bar.get_x() + bar.get_width() / 2,
        y_pos,
        f"{value:+.1f}%",
        ha="center",
        fontsize=7,
        fontweight="bold",
    )
ax_a.set_ylim(min(means) - 1, max(means) + 1)

# b) Monthly counterfactual
ax_b = fig.add_subplot(gs[0, 1])
x = np.arange(len(months))
width = 0.35
ax_b.bar(
    x - width / 2,
    risk_orig,
    width,
    label="Original",
    color="#e41a1c",
    edgecolor="black",
    linewidth=0.5,
)
ax_b.bar(
    x + width / 2,
    risk_cf,
    width,
    label="Post-removal",
    color="#2ca02c",
    edgecolor="black",
    linewidth=0.5,
)
ax_b.axhline(
    y=control_mean,
    color="gray",
    linestyle="--",
    linewidth=1,
    label=f"Control ({control_mean:.1f})",
)
ax_b.set_xticks(x)
ax_b.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_b.set_ylabel("Systemic risk")
ax_b.set_title("b) Monthly counterfactual (2022)")
ax_b.legend(loc="upper right", fontsize=5.5)

# c) Control baseline
ax_c = fig.add_subplot(gs[0, 2])
ax_c.bar(
    x - width / 2,
    excess_orig,
    width,
    label="Original excess",
    color="#e41a1c",
    edgecolor="black",
    linewidth=0.5,
)
ax_c.bar(
    x + width / 2,
    excess_cf,
    width,
    label="Post-removal excess",
    color="#2ca02c",
    edgecolor="black",
    linewidth=0.5,
)
ax_c.axhline(y=0, color="black", linewidth=0.8)
ax_c.set_xticks(x)
ax_c.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_c.set_ylabel("Excess systemic risk")
ax_c.set_title("c) Control baseline: excess risk")
ax_c.legend(loc="upper right", fontsize=5.5)

# d) Placebo check
ax_d = fig.add_subplot(gs[1, 0])
labels_p = ["Shock months\n(2022)", "Placebo\n(non-shock)"]
vals_p = [np.mean(red_pct), placebo]
colors_p = ["#e41a1c", "#bdbdbd"]
bars = ax_d.bar(
    labels_p,
    vals_p,
    color=colors_p,
    edgecolor="black",
    linewidth=0.7,
    width=0.5,
)
ax_d.axhline(y=0, color="black", linewidth=0.8)
ax_d.set_ylabel("Risk reduction (%)")
ax_d.set_title("d) Placebo test")
for bar, value in zip(bars, vals_p):
    ax_d.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.05,
        f"{value:.1f}%",
        ha="center",
        fontsize=8,
    )
ax_d.text(
    0.5,
    0.2,
    "Placebo small\n0.5% change",
    transform=ax_d.transAxes,
    fontsize=6,
    ha="center",
    style="italic",
    color="gray",
)

# e) Dose response
ax_e = fig.add_subplot(gs[1, 1])
dose = real["dose_response"]
n_removed = sorted(set(d["n_sever"] for d in dose))
avg_reds = []
std_reds = []
for n in n_removed:
    reds_n = [d["reduction"] for d in dose if d["n_sever"] == n]
    avg_reds.append(np.mean(reds_n))
    std_reds.append(np.std(reds_n))
ax_e.plot(n_removed, avg_reds, "o-", color="#3182bd", markersize=5, linewidth=1.5)
ax_e.fill_between(
    n_removed,
    np.array(avg_reds) - np.array(std_reds),
    np.array(avg_reds) + np.array(std_reds),
    alpha=0.2,
    color="#3182bd",
)
ax_e.axhline(y=0, color="black", linewidth=0.5)
ax_e.set_xlabel("Number of removed edges")
ax_e.set_ylabel("Risk reduction (%)")
ax_e.set_title("e) Dose-response (5 scenarios)")
ax_e.text(
    0.95,
    0.05,
    "Non-monotonic:\nrenormalization\neffect at 6-8 edges",
    transform=ax_e.transAxes,
    fontsize=5.5,
    ha="right",
    va="bottom",
    color="gray",
    style="italic",
)

# f) Monthly risk reduction
ax_f = fig.add_subplot(gs[1, 2])
colors_f = ["#2ca02c" if r > 0 else "#e41a1c" for r in red_pct]
ax_f.bar(x, red_pct, color=colors_f, edgecolor="black", linewidth=0.5, width=0.6)
ax_f.axhline(y=0, color="black", linewidth=0.5)
ax_f.axhline(
    y=np.mean(red_pct),
    color="blue",
    linestyle="--",
    linewidth=1,
    label=f"Mean ({np.mean(red_pct):.1f}%)",
)
ax_f.set_xticks(x)
ax_f.set_xticklabels([m[2:] for m in months], fontsize=5.5)
ax_f.set_ylabel("Risk reduction (%)")
ax_f.set_title("f) Monthly risk reduction (edge removal)")
ax_f.legend(fontsize=6, loc="upper right")

plt.savefig(FIG_DIR / "figure5_counterfactual.png", dpi=300, bbox_inches="tight")
plt.savefig(FIG_DIR / "figure5_counterfactual.pdf", bbox_inches="tight")
print(f"Saved: {FIG_DIR / 'figure5_counterfactual.png'}")
print(f"Saved: {FIG_DIR / 'figure5_counterfactual.pdf'}")
plt.close()
