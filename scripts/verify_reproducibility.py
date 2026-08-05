"""Verify all paper numbers against actual experimental data.

Run from the package root directory:
    python scripts/verify_reproducibility.py
"""
import json
import os
import numpy as np

DEFAULT_RUNS_DIR = os.path.join(os.path.dirname(__file__), "..", "runs")
RUNS_DIR = os.environ.get("RUNS_DIR", DEFAULT_RUNS_DIR)


def load(name):
    path = os.path.join(RUNS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cannot find {path}. Ensure RUNS_DIR points to a result directory."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    v6 = load("mvp1_v6_results.json")
    real = load("figure_real_data.json")
    cf = load("mvp2_final_counterfactual.json")
    abl = load("ablation_5seed.json")
    v10 = load("v6_10seed_verify.json")

    go = v6["GraphODE"]
    sir = v6["SIR"]
    pers = v6["Persistence"]
    var = v6["LinearVAR"]
    sc = cf["synthetic_control"]
    iv = real["intervention"]

    checks = []

    def check(name, actual, paper, tol=0.005):
        ok = abs(actual - paper) < tol
        checks.append((name, actual, paper, ok))

    # --- Abstract / Conclusion ---
    check("AUC=0.773", go["auc_mean"], 0.773)
    check("median=0.804", v10["median"], 0.804)
    check("DeltaAUC vs SIR=0.192", go["auc_mean"] - sir["auc_mean"], 0.192)

    # --- Table 1: all baselines (AUC, std, P@10, RMSE) ---
    for name, key, paper_auc, paper_std, paper_p10, paper_rmse in [
        ("Persistence", pers, 0.646, 0.241, 0.747, 0.389),
        ("SIR", sir, 0.581, 0.060, 0.693, 0.441),
        ("LinearVAR", var, 0.674, 0.196, 0.740, 0.497),
        ("GraphODE", go, 0.773, 0.066, 0.713, 0.274),
    ]:
        seeds = np.array(key["auc_seeds"])
        check(f"{name} AUC", key["auc_mean"], paper_auc)
        check(f"{name} AUC std", float(np.std(seeds)), paper_std, tol=0.001)
        check(f"{name} P@10", key["p10_mean"], paper_p10, tol=0.001)
        check(f"{name} RMSE", key["rmse_mean"], paper_rmse, tol=0.001)

    # --- Ablation (5 seeds) ---
    d_label = abl["abs_label"]["auc_mean"] - abl["full"]["auc_mean"]
    d_shock = abl["uniform_shock"]["auc_mean"] - abl["full"]["auc_mean"]
    d_nophi = abl["no_phi"]["auc_mean"] - abl["full"]["auc_mean"]
    check("Ablation d_label=-0.013", d_label, -0.013, tol=0.002)
    check("Ablation d_shock=-0.027", d_shock, -0.027, tol=0.005)
    check("Ablation d_nophi=+0.007", d_nophi, 0.007, tol=0.002)

    # --- Table 2: counterfactual (22 scenarios) ---
    cutoff = np.array(iv["cutoff"])
    div3 = np.array(iv["diversify_3"])
    div5 = np.array(iv["diversify_5"])
    check("Edge removal mean=+0.8%", cutoff.mean(), 0.8, tol=0.05)
    check("Edge removal std=0.5", float(np.std(cutoff)), 0.5, tol=0.05)
    check("Edge addition top-10 mean=+0.3%", div3.mean(), 0.3, tol=0.05)
    check("Edge addition top-10 std=0.3", float(np.std(div3)), 0.3, tol=0.05)
    check("Broad edge addition mean=-1.5%", div5.mean(), -1.5, tol=0.05)
    check("Broad edge addition std=1.3", float(np.std(div5)), 1.3, tol=0.05)
    check("n_scenarios=22", len(cutoff), 22, tol=0.5)

    # --- Synthetic control ---
    check("Excess risk reduction=2.8%", sc["excess_risk_reduction_pct"], 2.8, tol=0.1)
    check("Control baseline=2.99", sc["control_baseline"], 2.99, tol=0.01)
    check("Excess risk orig=2.64", sc["excess_risk_orig"], 2.64, tol=0.01)
    check("Excess risk cf=2.57", sc["excess_risk_cf"], 2.57, tol=0.01)
    check("Placebo=0.5%", sc["placebo_reduction_pct"], 0.5, tol=0.1)

    # --- Spearman correlation ---
    check("Spearman rho=0.23", cf["h0_hf_comparison"]["spearman_rho"], 0.23, tol=0.01)

    # --- 10-seed stability ---
    aucs = np.array(v10["aucs"])
    n_above_075 = int(np.sum(aucs > 0.75))
    check("8 of 10 seeds > 0.75", n_above_075, 8, tol=0.5)

    # --- Print results ---
    print("=" * 65)
    print("Paper Numbers vs Experimental Data")
    print("=" * 65)
    print(f"Result directory: {os.path.abspath(RUNS_DIR)}")
    print(f"\n{'Check':<35} {'Actual':>10} {'Paper':>10} {'Status':>8}")
    print("-" * 65)
    all_ok = True
    for name, actual, paper, ok in checks:
        status = "OK" if ok else "MISMATCH"
        if not ok:
            all_ok = False
        print(f"{name:<35} {actual:>10.4f} {paper:>10.3f} {status:>8}")

    print("-" * 65)
    n_ok = sum(1 for _, _, _, ok in checks if ok)
    print(f"\n{n_ok}/{len(checks)} checks passed")
    print("ALL OK" if all_ok else "HAS MISMATCH - see above")
    return 0 if all_ok else 1


if __name__ == "__main__":
    exit(main())
