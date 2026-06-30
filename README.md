# Decomposable Graph Neural ODE for Global Wheat Price Cascade Prediction and Counterfactual Trade Network Intervention

> Learning how food price shocks propagate through the global trade network — and how to stop them.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Preprint-orange.svg)]()

---

## Why This Matters

When the 2022 Russia–Ukraine crisis hit, international wheat prices surged **58%** in a single month. But the shock didn't spread evenly — Egypt's prices jumped **39%**, while Ukraine's paradoxically *fell* 14%. Why? Because **trade network topology** determines who gets hit, and how hard.

This project introduces a **Graph Ordinary Differential Equation (Graph ODE)** that learns these cascade dynamics directly from data — predicting which countries will be affected by a price shock, identifying the most dangerous trade edges, and evaluating counterfactual policy interventions.

---

## Key Results

| Metric | Value | Comparison |
|--------|-------|------------|
| **Cascade prediction AUC** | **0.773** (median 0.804, 10 seeds) | SIR: 0.581 · VAR: 0.674 |
| **Magnitude RMSE** | **0.274** | Lowest among all models |
| **Severing risk reduction** | **+0.8%** (22 scenarios) | Placebo: 0.5% (shock-specific) |
| **Excess risk reduction** | **2.8%** | Synthetic control validated |
| **Diversification effect** | **−1.5%** (broad) | Adds transmission pathways |

### The Counterintuitive Finding

**Severing concentrated import dependencies reduces cascade risk, while trade diversification increases it.**

This challenges the prevailing policy assumption that diversification universally enhances resilience. In a price cascade network, each trade edge is a transmission pathway — adding edges creates new routes for shocks to travel, even if each route carries less weight.

---

## What's Inside

### Model: Decomposable Graph ODE

The cascade dynamics are modeled as an ODE on the trade graph, with an **interpretable decomposition**:

```
ḣ_i(t) = -γ_θ(h_i, φ_i) · h_i    +    Σ_j α_θ(h_j, h_i, A_ij, φ_j)
          └── decay (recovery) ──┘    └─── spread (transmission) ───┘
```

- **Decay term** γ: neural network → country-specific recovery capacity (higher self-sufficiency = faster recovery)
- **Spread term** α: graph attention → trade-edge transmission intensity (modulated by dependency weight & price differential)
- **Integration**: RK4, 6 steps
- **Input**: 6-month price history (GRU encoder) + trade graph (lag-1 year) + node features (lag-1 year)

This decomposition enables **edge-level vulnerability attribution** — something neither standard GNNs (node-level only) nor VAR models (no graph structure) can provide.

### Counterfactual Analysis Framework

| Component | Method |
|-----------|--------|
| Vulnerable edge identification | Cascade contribution = α_ij × ‖h_i − h_j‖ |
| Intervention evaluation | Forward simulation with modified adjacency matrix |
| Causal validation | Synthetic control (non-shock months as baseline) |
| Robustness check | Placebo test (intervention on non-shock months ≈ 0%) |
| Dose-response | Non-monotonic: threshold at ~10 severed edges |

### Data

All publicly available — fully reproducible:

| Dataset | Source | Coverage |
|---------|--------|----------|
| Monthly producer prices | FAOSTAT | 134 countries, 2010–2025 |
| Bilateral trade matrix | FAOSTAT | 195×220 countries, 1986–2024 |
| International benchmarks | World Bank Pink Sheet | Global, 1960–2026 |
| Production & trade stats | FAOSTAT | 158 countries, 1961–2024 |

**Signal design**: Year-over-year log returns (r = log p_t − log p_{t-12}) — cross-country comparable without exchange rate conversion, robust to currency redenominations.

---

## Quick Start

### Verify all results (1 minute)

```bash
git clone <repo-url>
cd graph_ode_wheat_cascade
pip install -r requirements.txt
python scripts/verify_reproducibility.py
```

This runs **36 automated checks** comparing every number in the paper against the experimental data. Expected output:

```
36/36 checks passed
ALL OK
```

### Full reproduction

```bash
# Step 1: Build processed data (requires raw downloads in data/raw/)
python scripts/01_build_data.py

# Step 2: Train Graph ODE (10 seeds, ~30 min on 1 GPU)
python scripts/02_train_model.py

# Step 3: Ablation experiments (5 seeds, ~25 min)
python scripts/03_ablation.py

# Step 4: Counterfactual analysis + synthetic control (~5 min)
python scripts/04_counterfactual.py

# Step 5: Generate all figures
python scripts/05_generate_figures.py
```

---

## Directory Structure

```
graph_ode_wheat_cascade/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                    # Raw FAO/World Bank data
│   └── processed/              # 4 parquet files (ready to use)
├── src/
│   ├── models/
│   │   └── graph_ode.py        # Graph ODE (decay + spread decomposition)
│   ├── baselines/
│   │   └── baselines.py        # SIR, LinearVAR, Persistence
│   ├── rl/
│   │   └── env.py              # Forward simulation environment
│   └── data/
│       └── build_panel.py      # Data preprocessing
├── scripts/
│   ├── 01_build_data.py
│   ├── 02_train_model.py
│   ├── 03_ablation.py
│   ├── 04_counterfactual.py
│   ├── 05_generate_figures.py
│   └── verify_reproducibility.py   # 36-check automated verification
├── figures/                    # 4 figures (PNG + PDF)
├── runs/                       # 6 JSON result files
└── models/                     # Trained checkpoint
```

---

## Highlights

### 1. Interpretable by Design
Unlike black-box GNNs, every prediction decomposes into country-level recovery capacity (decay) and edge-level transmission (spread). Policymakers can see *which* trade relationships are dangerous and *why*.

### 2. Causally Validated Counterfactuals
The severing intervention is validated with synthetic control + placebo testing — the same causal inference framework used in policy evaluation. The placebo (intervention on non-shock months) yields only 0.5% change, confirming the effect is shock-specific.

### 3. Honest About Limitations
- Training set is small (25 shock months) — we report 10-seed variability transparently
- We tried 8 RL approaches for network optimization; none beat greedy search. We report this negative result honestly.
- The finding applies to *price transmission risk*, not supply availability — we discuss this distinction explicitly.

---

## Technical Details

### Node Features (lag-1 year to prevent leakage)
- Self-sufficiency rate (production / consumption)
- Log production scale
- Net export ratio

### Training
- **Task**: Given an international shock month (yoy > 0.15), predict which countries experience significant positive cascade (yoy > 0.3) within 3 months
- **Split**: Train 2011–2020 (25 shock months), Test 2021–2024 (22 shock months)
- **Labels**: Directional (positive cascades only) — international surges transmit as positive shocks to importers
- **Shock injection**: Export-weighted — export-facing countries receive stronger signals

### Baselines
| Model | Description | AUC |
|-------|-------------|-----|
| Persistence | Last-month prediction | 0.646 |
| SIR | Fixed β, γ propagation rules | 0.581 |
| Linear VAR | Country-independent autoregression | 0.674 |
| **Graph ODE** | **Learned dynamics + trade structure** | **0.773** |

---

## Citation

A manuscript is currently under review. Citation will be provided upon publication.

```bibtex
@misc{graph_ode_wheat_cascade,
  title  = {Decomposable Graph Neural ODE for Global Wheat Price Cascade Prediction and Counterfactual Trade Network Intervention},
  year   = {2026},
  note   = {Manuscript under review}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

Data provided by FAOSTAT and the World Bank. Computational resources acknowledged in the manuscript.
