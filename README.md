# Interpretable Graph ODEs Identify Wheat Price Transmission Pathways in Global Trade Networks

<p align="center">
  <img src="figures/figure1_framework.png" alt="Framework of the Graph ODE wheat price cascade analysis" width="900">
</p>

This repository contains the code, processed data, archived model outputs, and figure-generation scripts for a manuscript on wheat price cascade prediction in global trade networks.

The project uses a decomposable Graph Ordinary Differential Equation (Graph ODE) to predict short-run positive wheat price cascades, attribute model-implied transmission to exporter-importer pathways, and run counterfactual stress tests on modified trade-network structures. The counterfactual results are model-based stress-test evidence, not estimates of real-world policy effects.

## Main Results

| Quantity | Paper value | Interpretation |
|---|---:|---|
| Graph ODE AUC | 0.773 | Mean test AUC across 10 seeds |
| Graph ODE median AUC | 0.804 | Median in the 10-seed stability check |
| SIR AUC | 0.581 | Trainable SIR-inspired baseline |
| Linear VAR AUC | 0.674 | Linear autoregressive baseline without graph propagation |
| Graph ODE RMSE | 0.274 | Lowest magnitude-prediction RMSE among tested models |
| Edge-removal stress test | +0.8% | Lower model-defined risk over 22 scenarios |
| Excess model-risk reduction | 2.8% | Reduction relative to the non-shock control baseline |
| Placebo edge removal | +0.5% | Small change in non-shock months |
| Broad edge addition | -1.5% | Higher model-defined risk under broad edge addition |

Positive stress-test values indicate risk reduction under the model-defined systemic-risk metric. Negative values indicate risk increase under that same metric.

## Model

The trade system is represented as a directed weighted graph. The adjacency entry `A_ji(t)` denotes the dependence of importer `i` on exporter `j`, measured as the share of importer `i`'s wheat imports supplied by exporter `j`. In the implementation, adjacency rows index exporters and columns index importers.

The Graph ODE uses a decomposable right-hand side:

```text
dh_i(t)/dt = -gamma_theta(h_i, phi_i) * h_i
             + sum_j alpha_theta(h_j, h_i, A_ji, phi_j) * (h_j - h_i)
```

- `gamma_theta` is the model-implied country-level recovery term.
- `alpha_theta` is the learned edge-transmission term.
- The spread term is proportional to `(h_j - h_i)`, so latent price-state differences modulate modeled transmission.
- Node features `phi_i` include self-sufficiency, log production scale, and net export ratio.

## Data Signal

The manuscript uses monthly producer-price year-over-year log returns:

```text
r_i,t = log(p_i,t) - log(p_i,t-12)
```

This avoids direct exchange-rate conversion and is more robust to currency redenomination and local-currency scale differences. For model input and threshold labels, returns are winsorized to `[-2, 2]` to reduce the effect of extreme price records and currency breaks.

## Prediction Task

For each international wheat price shock month, the model predicts which countries will experience a positive domestic cascade within the following 3 months.

- Shock month: World Bank wheat benchmark year-over-year return greater than `0.15`.
- Positive cascade label: domestic wheat producer-price year-over-year return greater than `0.30` within 3 months.
- Train split: 2011-2020, 25 shock months.
- Test split: 2021-2024, 22 shock months.
- Leakage control: trade graphs and node features are lagged by 1 year.

## Baselines

The baselines use the same train-test split and labels:

| Model | Description | AUC |
|---|---|---:|
| Persistence | Trainable persistence-style baseline using the last observed return and self-sufficiency | 0.646 |
| SIR | SIR-inspired baseline with learned beta/gamma propagation parameters | 0.581 |
| Linear VAR | Linear autoregressive baseline using 6-month price history without graph propagation | 0.674 |
| Graph ODE | Learned decay-spread dynamics with explicit trade structure | 0.773 |

## Counterfactual Stress Tests

The counterfactual analysis modifies adjacency matrices and re-runs the Graph ODE forward pass. It is a stress test of price-transmission pathways, not a policy recommendation to remove or add real trade links.

| Component | Implementation |
|---|---|
| High-contribution edge ranking | `alpha_ji * ||h_i - h_j||` for exporter-to-importer edge `j -> i` |
| Edge-removal test | Remove selected concentrated import-dependency edges by setting `A_ji = 0` and renormalizing the importer's remaining incoming dependencies |
| Edge-addition test | Add stylized alternative import-source edges and re-run the forward pass |
| Control baseline | Non-shock months with World Bank year-over-year `|r| < 0.05` |
| Placebo check | Apply the same edge-removal modification in non-shock months |

The manuscript reports a 0.8% lower model-defined risk for removing the top-10 concentrated import-dependency edges, a 2.8% reduction in excess model-defined risk relative to the non-shock baseline, and a small 0.5% placebo change.

## Reproduce the Archived Paper Numbers

Run the verifier from the package root:

```bash
cd graph_ode_wheat_cascade
python scripts/verify_reproducibility.py
```

Expected result:

```text
36/36 checks passed
ALL OK
```

The verifier checks archived paper artifacts in `runs/`. Keep `runs/`, `models/`, and `figures/` as immutable paper artifacts. New retraining runs are stochastic and should write to separate output directories.

## Full Retraining Workflow

Use separate output folders so archived paper artifacts are not overwritten:

```bash
cd graph_ode_wheat_cascade
export FAO_3_RL_ROOT="$PWD"
export RUNS_DIR="$PWD/runs_retrain"
export MODELS_DIR="$PWD/models_retrain"
export FIG_DIR="$PWD/figures_retrain"
mkdir -p "$RUNS_DIR" "$MODELS_DIR" "$FIG_DIR"

python scripts/01_build_data.py
python scripts/mvp1_train_v6.py
python scripts/02_train_model.py
python scripts/verify_10seed_v2.py
python scripts/03_ablation.py
python scripts/generate_real_data.py
python scripts/04_counterfactual.py
python scripts/05_generate_figures.py
```

Do not expect a stochastic retraining run to match the archived paper values exactly. Treat new runs as robustness checks unless the same seeds, data, package versions, and archived outputs are used.

## Repository Layout

```text
graph_ode_wheat_cascade/
  data/          Raw and processed data
  figures/       Archived manuscript figures
  models/        Archived trained checkpoint
  runs/          Archived JSON results used by the paper
  scripts/       Data processing, training, counterfactual, figure, and verification scripts
  src/           Model, baseline, data, and simulation modules
```

## Scope and Limitations

- The stress-test metric is model-defined systemic risk, not directly observed welfare, cost, or food-security loss.
- The counterfactual analysis assumes that the trained Graph ODE generalizes to modified trade topologies.
- The placebo and non-shock baseline reduce concern about purely topology-driven artifacts, but they do not establish causal policy effects.
- The analysis is limited to wheat and to the post-2010 FAO monthly producer-price window.
- The training set contains only 25 shock months, so seed sensitivity remains a real limitation.

## Citation

A manuscript is in preparation/review. Formal citation details will be added after publication.
