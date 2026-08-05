"""Run deterministic 5-seed ablation experiments.

The original script wrote directly to a fixed server path and created
models before setting each seed. This version is path-portable and seeds the
RNG before model construction.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))

from mvp1_train_v6 import (  # noqa: E402
    CascadeDatasetV6,
    GraphODEModelV6,
    collate,
    set_seed,
    train_seed,
)
from ablation_real import (  # noqa: E402
    CascadeDatasetAbsLabel,
    GraphODEModelNoPhi,
    GraphODEModelUniformShock,
)

RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
SEEDS = [0, 1, 3, 4, 5]


def summarize(values):
    return {
        "auc_mean": float(np.mean(values)),
        "auc_std": float(np.std(values)),
        "seeds": [float(x) for x in values],
    }


def run_variant(name, model_factory, train_loader, test_loader, n_nodes, device):
    print(f"\n=== {name} ===")
    aucs = []
    for seed in SEEDS:
        set_seed(seed)
        model = model_factory(n_nodes).to(device)
        metrics = train_seed(
            model,
            train_loader,
            test_loader,
            device,
            epochs=100,
            lr=1e-3,
            seed=seed,
            patience=25,
        )
        aucs.append(metrics["auc"])
        print(f"  seed{seed}: {metrics['auc']:.4f}")
    print(f"  {name}: {np.mean(aucs):.4f}+/-{np.std(aucs):.4f}")
    return summarize(aucs)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output runs dir: {RUNS}")

    train_ds = CascadeDatasetV6(is_train=True)
    test_ds = CascadeDatasetV6(is_train=False)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate)

    train_abs = CascadeDatasetAbsLabel(is_train=True)
    test_abs = CascadeDatasetAbsLabel(is_train=False)
    train_abs_loader = DataLoader(train_abs, batch_size=8, shuffle=True, collate_fn=collate)
    test_abs_loader = DataLoader(test_abs, batch_size=8, shuffle=False, collate_fn=collate)

    n_nodes = train_ds.n
    results = {
        "full": run_variant(
            "Full model",
            lambda n: GraphODEModelV6(n, hidden_dim=32),
            train_loader,
            test_loader,
            n_nodes,
            device,
        ),
        "no_phi": run_variant(
            "w/o node features",
            lambda n: GraphODEModelNoPhi(n, hidden_dim=32),
            train_loader,
            test_loader,
            n_nodes,
            device,
        ),
        "abs_label": run_variant(
            "w/o directional labels",
            lambda n: GraphODEModelV6(n, hidden_dim=32),
            train_abs_loader,
            test_abs_loader,
            n_nodes,
            device,
        ),
        "uniform_shock": run_variant(
            "w/o export-weighted shock",
            lambda n: GraphODEModelUniformShock(n, hidden_dim=32),
            train_loader,
            test_loader,
            n_nodes,
            device,
        ),
    }

    os.makedirs(RUNS, exist_ok=True)
    output_path = os.path.join(RUNS, "ablation_5seed.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved: {output_path}")
    print(f"\n=== Ablation summary seeds={SEEDS} ===")
    full_auc = results["full"]["auc_mean"]
    for name, result in results.items():
        delta = result["auc_mean"] - full_auc
        print(f"  {name}: {result['auc_mean']:.4f}+/-{result['auc_std']:.4f} (delta={delta:+.4f})")


if __name__ == "__main__":
    main()
