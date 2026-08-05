"""Ablation components for the Graph ODE wheat cascade model.

This module is intentionally import-safe. It defines ablation model/dataset
variants, and only runs a quick ablation when executed as a script.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))

from mvp1_train_v6 import (  # noqa: E402
    CASCADE_THRESH,
    CascadeDatasetV6,
    GraphODEModelV6,
    collate,
    set_seed,
    train_seed,
)

RUNS = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))


class GraphODEModelNoPhi(nn.Module):
    """Graph ODE ablation that removes node features from decay/spread terms."""

    def __init__(self, n_countries, hidden_dim=32, feat_dim=3, history=6, horizon=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.history = history
        self.horizon = horizon
        self.encoder = nn.GRU(1, hidden_dim, batch_first=True)
        self.intl_encoder = nn.Linear(1, hidden_dim)
        self.decay_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.magnitude_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        x_rearr = (x * mask).permute(0, 2, 1).reshape(B * N, H, 1)
        _, h_gru = self.encoder(x_rearr)
        h0 = h_gru.squeeze(0).reshape(B, N, -1)
        export_ratio = phi[:, :, 2:3]
        export_weight = torch.sigmoid(export_ratio * 2)
        intl_feat = self.intl_encoder(intl[:, -1:].unsqueeze(-1))
        h0 = h0 + intl_feat * export_weight

        directions, magnitudes = [], []
        for b in range(B):
            h = h0[b]
            A_b = A[b]
            for _ in range(6):
                decay = self.decay_net(h) * h
                attn = torch.matmul(self.W_q(h), self.W_k(h).T) / self.scale
                attn = attn * A_b
                attn = torch.softmax(attn, dim=0)
                attn = attn * A_b.sum(0, keepdim=True).clamp(min=1e-6)
                spread = torch.matmul(attn.T, h) - h * attn.sum(1, keepdim=True)
                h = h + (-decay + spread) * 0.5
            directions.append(self.direction_head(h).squeeze(-1))
            magnitudes.append(self.magnitude_head(h).squeeze(-1))
        return {"direction": torch.stack(directions), "magnitude": torch.stack(magnitudes)}


class CascadeDatasetAbsLabel(CascadeDatasetV6):
    """Ablation dataset that uses absolute-value cascade labels."""

    def __getitem__(self, idx):
        t = self.samples[idx]
        year = pd.Timestamp(self.dates[t]).year
        x = self.price[t - self.history:t]
        mask = self.mask[t - self.history:t]
        A = self.adj_cache[year]
        phi = self.node_feat_cache[year]
        intl = self.intl[t - self.history:t]
        y_fut = self.price[t:t + self.horizon]
        y_mask = self.mask[t:t + self.horizon]
        y_cascade = (np.abs(y_fut) > CASCADE_THRESH).any(axis=0).astype(np.float32)
        y_mag = np.abs(y_fut).max(axis=0).astype(np.float32)
        y_valid = (y_mask.sum(axis=0) > 0).astype(np.float32)
        return {
            "x": torch.from_numpy(x),
            "mask": torch.from_numpy(mask),
            "A": torch.from_numpy(A),
            "phi": torch.from_numpy(phi),
            "intl": torch.from_numpy(intl),
            "y_cascade": torch.from_numpy(y_cascade),
            "y_max_mag": torch.from_numpy(y_mag),
            "y_valid": torch.from_numpy(y_valid),
        }


class GraphODEModelUniformShock(GraphODEModelV6):
    """Ablation that injects the international shock equally into all nodes."""

    def forward(self, x, mask, A, intl, phi, **kw):
        B, H, N = x.shape
        x_rearr = (x * mask).permute(0, 2, 1).reshape(B * N, H, 1)
        _, h_gru = self.encoder(x_rearr)
        h0 = h_gru.squeeze(0).reshape(B, N, -1)
        intl_feat = self.intl_encoder(intl[:, -1:].unsqueeze(-1))
        h0 = h0 + intl_feat

        directions, magnitudes = [], []
        for b in range(B):
            h = h0[b]
            A_b = A[b]
            phi_b = phi[b]
            try:
                from torchdiffeq import odeint

                t_span = torch.linspace(0, self.horizon, 7, device=h.device)
                h_traj = odeint(
                    self.ode_func,
                    (h, A_b, phi_b),
                    t_span,
                    method="rk4",
                    options={"step_size": 0.5},
                )
                h_final = h_traj[0][-1]
            except Exception:
                h_final = h
                for _ in range(6):
                    dhdt = self.ode_func(0, (h_final, A_b, phi_b))
                    h_final = h_final + dhdt * 0.5
            directions.append(self.direction_head(h_final).squeeze(-1))
            magnitudes.append(self.magnitude_head(h_final).squeeze(-1))
        return {"direction": torch.stack(directions), "magnitude": torch.stack(magnitudes)}


def run_quick_ablation(seeds=(0, 1, 2)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ds = CascadeDatasetV6(is_train=True)
    te_ds = CascadeDatasetV6(is_train=False)
    tr = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
    te = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate)
    N = tr_ds.n

    configs = {
        "full": lambda: (GraphODEModelV6(N, hidden_dim=32), tr, te),
        "no_phi": lambda: (GraphODEModelNoPhi(N, hidden_dim=32), tr, te),
        "abs_label": lambda: (
            GraphODEModelV6(N, hidden_dim=32),
            DataLoader(CascadeDatasetAbsLabel(is_train=True), batch_size=8, shuffle=True, collate_fn=collate),
            DataLoader(CascadeDatasetAbsLabel(is_train=False), batch_size=8, shuffle=False, collate_fn=collate),
        ),
        "uniform_shock": lambda: (GraphODEModelUniformShock(N, hidden_dim=32), tr, te),
    }

    results = {}
    for name, factory in configs.items():
        print(f"\n=== {name} ===")
        aucs = []
        for seed in seeds:
            set_seed(seed)
            model, train_loader, test_loader = factory()
            model = model.to(device)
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
            print(f"  seed{seed}: AUC={metrics['auc']:.4f}")
        results[name] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "seeds": [float(x) for x in aucs],
        }

    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, "ablation_real.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")
    return results


if __name__ == "__main__":
    run_quick_ablation()
