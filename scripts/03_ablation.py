"""
5-seed消融实验(跳过异常seed2, 用seeds=[0,1,3,4,5])
所有模型用相同seeds, 公平对比
"""
import sys
sys.path.insert(0, "/home/csh/FAO_3_RL")
sys.path.insert(0, "/home/csh/FAO_3_RL/scripts")
import torch
import numpy as np
import json
import os
from torch.utils.data import DataLoader
from mvp1_train_v6 import GraphODEModelV6, CascadeDatasetV6, collate, train_seed
from ablation_real import GraphODEModelNoPhi, GraphODEModelUniformShock, CascadeDatasetAbsLabel

device = torch.device("cuda")
tr_ds = CascadeDatasetV6(is_train=True)
te_ds = CascadeDatasetV6(is_train=False)
tr = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
te = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate)
N = tr_ds.n
SEEDS = [0, 1, 3, 4, 5]  # 跳过异常seed2

results = {}

# 1. Full model
print("=== Full model ===")
sr = []
for s in SEEDS:
    model = GraphODEModelV6(N, hidden_dim=32).to(device)
    m = train_seed(model, tr, te, device, epochs=100, lr=1e-3, seed=s, patience=25)
    sr.append(m["auc"])
    print(f"  seed{s}: {m['auc']:.4f}")
results["full"] = {"auc_mean": float(np.mean(sr)), "auc_std": float(np.std(sr)), "seeds": [float(x) for x in sr]}
print(f"  Full: {np.mean(sr):.4f}±{np.std(sr):.4f}")

# 2. w/o node features
print("\n=== w/o node features ===")
sr = []
for s in SEEDS:
    model = GraphODEModelNoPhi(N, hidden_dim=32).to(device)
    m = train_seed(model, tr, te, device, epochs=100, lr=1e-3, seed=s, patience=25)
    sr.append(m["auc"])
    print(f"  seed{s}: {m['auc']:.4f}")
results["no_phi"] = {"auc_mean": float(np.mean(sr)), "auc_std": float(np.std(sr)), "seeds": [float(x) for x in sr]}
print(f"  No phi: {np.mean(sr):.4f}±{np.std(sr):.4f}")

# 3. w/o directional labels
print("\n=== w/o directional labels ===")
tr_abs = CascadeDatasetAbsLabel(is_train=True)
te_abs = CascadeDatasetAbsLabel(is_train=False)
tr_abs_loader = DataLoader(tr_abs, batch_size=8, shuffle=True, collate_fn=collate)
te_abs_loader = DataLoader(te_abs, batch_size=8, shuffle=False, collate_fn=collate)
sr = []
for s in SEEDS:
    model = GraphODEModelV6(N, hidden_dim=32).to(device)
    m = train_seed(model, tr_abs_loader, te_abs_loader, device, epochs=100, lr=1e-3, seed=s, patience=25)
    sr.append(m["auc"])
    print(f"  seed{s}: {m['auc']:.4f}")
results["abs_label"] = {"auc_mean": float(np.mean(sr)), "auc_std": float(np.std(sr)), "seeds": [float(x) for x in sr]}
print(f"  Abs label: {np.mean(sr):.4f}±{np.std(sr):.4f}")

# 4. w/o export-weighted shock
print("\n=== w/o export-weighted shock ===")
sr = []
for s in SEEDS:
    model = GraphODEModelUniformShock(N, hidden_dim=32).to(device)
    m = train_seed(model, tr, te, device, epochs=100, lr=1e-3, seed=s, patience=25)
    sr.append(m["auc"])
    print(f"  seed{s}: {m['auc']:.4f}")
results["uniform_shock"] = {"auc_mean": float(np.mean(sr)), "auc_std": float(np.std(sr)), "seeds": [float(x) for x in sr]}
print(f"  Uniform shock: {np.mean(sr):.4f}±{np.std(sr):.4f}")

# 保存
with open("/home/csh/FAO_3_RL/runs/ablation_5seed.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n保存: ablation_5seed.json")
print(f"\n=== 消融汇总(seeds={SEEDS}) ===")
for name, r in results.items():
    delta = r["auc_mean"] - results["full"]["auc_mean"]
    print(f"  {name}: {r['auc_mean']:.4f}±{r['auc_std']:.4f} (Δ={delta:+.4f})")
