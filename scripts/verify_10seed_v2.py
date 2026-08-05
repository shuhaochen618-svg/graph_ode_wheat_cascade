"""10-seed验证: 用与v6完全相同的参数(epochs=150, patience=30)"""
import sys
import os
from pathlib import Path
BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))
import torch
import numpy as np
import json
from torch.utils.data import DataLoader
from mvp1_train_v6 import GraphODEModelV6, CascadeDatasetV6, collate, train_seed, set_seed

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tr_ds = CascadeDatasetV6(is_train=True)
te_ds = CascadeDatasetV6(is_train=False)
tr = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
te = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate)
N = tr_ds.n

SEEDS = list(range(10))
print(f"10-seed验证 (epochs=150, patience=30, 与v6相同)")
sr = []
for s in SEEDS:
    set_seed(s)
    model = GraphODEModelV6(N, hidden_dim=32).to(device)
    m = train_seed(model, tr, te, device, epochs=150, lr=1e-3, seed=s, patience=30)
    sr.append(m["auc"])
    print(f"  seed{s}: AUC={m['auc']:.4f}")

sr_arr = np.array(sr)
print(f"\n=== 10-seed结果 ===")
print(f"  Mean: {np.mean(sr_arr):.4f}")
print(f"  Std: {np.std(sr_arr):.4f}")
print(f"  Median: {np.median(sr_arr):.4f}")
print(f"  >0.7: {np.sum(sr_arr > 0.7)}/10")
print(f"  >0.75: {np.sum(sr_arr > 0.75)}/10")

results = {"seeds": SEEDS, "aucs": [float(x) for x in sr],
           "mean": float(np.mean(sr_arr)), "std": float(np.std(sr_arr)),
           "median": float(np.median(sr_arr))}
runs_dir = os.environ.get("RUNS_DIR", str(BASE_DIR / "runs"))
os.makedirs(runs_dir, exist_ok=True)
with open(os.path.join(runs_dir, "v6_10seed_verify.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\n保存: v6_10seed_verify.json")
