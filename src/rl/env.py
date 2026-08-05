"""
MVP-2 环境 v2: 用v6模型 + magnitude风险指标

关键修正(相比v1):
1. 风险用magnitude(已验证对A敏感, 31.3%变化), 而非spread范数(无经济学依据)
2. 用graph_ode_best.pt(v6 best checkpoint; paper reports 10-seed mean AUC=0.773, 已验证贸易图依赖)
3. SysRisk = Σ|magnitude_i| × direction_i × vulnerability_i
   - magnitude: 传导幅度(对A敏感)
   - direction: 传导概率
   - vulnerability: 1-自给率(进口依赖国更脆弱)

验证: A=0时SysRisk应显著下降(>20%)
"""
import torch
import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, "/home/csh/FAO_3_RL")
sys.path.insert(0, "/home/csh/FAO_3_RL/scripts")
PROCESSED = "/home/csh/FAO_3_RL/data/processed"
MODELS_DIR = "/home/csh/FAO_3_RL/models"
SHOCK_THRESH = 0.15


class GraphODEEnvV2:
    """v6模型 + magnitude风险指标的环境"""
    def __init__(self, lambda_eff=1.0, budget=20, device="cuda"):
        self.device = torch.device(device)
        self.lambda_eff = lambda_eff
        self.budget = budget

        # 加载v6模型(best checkpoint; paper reports 10-seed mean AUC=0.773)
        ckpt = torch.load(os.path.join(MODELS_DIR, "graph_ode_best.pt"),
                          map_location=self.device, weights_only=False)
        from mvp1_train_v6 import GraphODEModelV6
        cfg = ckpt["model_config"]
        self.model = GraphODEModelV6(cfg["n_countries"], cfg["hidden_dim"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.n = cfg["n_countries"]
        self.countries = ckpt["countries"]
        self.c2i = ckpt["c2i"]
        print(f"  加载v6模型: AUC={ckpt['auc']:.4f}, {self.n}国")

        self._load_data()

    def _load_data(self):
        wheat = pd.read_parquet(f"{PROCESSED}/price_returns_panel.parquet")
        wheat = wheat[wheat["commodity"] == "Wheat"].copy()
        trade = pd.read_parquet(f"{PROCESSED}/wheat_trade_graph.parquet")
        intl = pd.read_parquet(f"{PROCESSED}/international_shock.parquet")
        intl = intl[intl["commodity"] == "Wheat"].copy()
        node_feat = pd.read_parquet(f"{PROCESSED}/wheat_node_features.parquet")

        pivot = wheat.pivot_table(index="date", columns="country", values="yoy_return_winsor")
        pivot = pivot[[c for c in self.countries if c in pivot.columns]]
        self.dates = sorted(pivot.index)
        pm = pivot.reindex(columns=self.countries).values
        self.price_mask = (~np.isnan(pm)).astype(np.float32)
        self.price = np.nan_to_num(pm, nan=0.0).astype(np.float32)

        intl_pv = intl.set_index("date")["intl_yoy_return"]
        self.intl = np.array([intl_pv.get(d, 0.0) for d in self.dates], dtype=np.float32)

        self.adj_cache = {}
        self.node_feat_cache = {}
        for y in set(pd.Timestamp(d).year for d in self.dates):
            self.adj_cache[y] = self._build_adj(trade, y)
            self.node_feat_cache[y] = self._build_node_feat(node_feat, y)

        self.scenarios = []
        for t in range(6, len(self.dates) - 3 + 1):
            if self.intl[t] > SHOCK_THRESH:
                self.scenarios.append(t)
        print(f"  冲击情景池: {len(self.scenarios)}个")

    def _build_adj(self, trade, year):
        A = np.zeros((self.n, self.n), dtype=np.float32)
        for _, r in trade[trade["year"] == year - 1].iterrows():
            if r["exporter"] in self.c2i and r["importer"] in self.c2i:
                A[self.c2i[r["exporter"]], self.c2i[r["importer"]]] = r["dependency"]
        return A

    def _build_node_feat(self, node_feat, year):
        F = np.zeros((self.n, 3), dtype=np.float32)
        sub = node_feat[node_feat["Year"] == year - 1].set_index("Area")
        for i, c in enumerate(self.countries):
            if c in sub.index:
                r = sub.loc[c]
                F[i, 0] = r["self_sufficiency"]
                F[i, 1] = np.log1p(r["production"])
                F[i, 2] = r["net_export_ratio"]
        return F

    def rollout(self, A, phi, x_history, intl_history):
        """前向推演: 返回direction[N], magnitude[N]"""
        with torch.no_grad():
            x = torch.from_numpy(x_history).unsqueeze(0).to(self.device)
            mask = torch.ones_like(x)
            A_t = torch.from_numpy(A).unsqueeze(0).to(self.device)
            intl_t = torch.from_numpy(intl_history).unsqueeze(0).to(self.device)
            phi_t = torch.from_numpy(phi).unsqueeze(0).to(self.device)
            out = self.model(x, mask, A_t, intl_t, phi_t)
            direction = torch.sigmoid(out["direction"]).squeeze(0).cpu().numpy()
            magnitude = out["magnitude"].squeeze(0).cpu().numpy()
        return direction, magnitude

    def compute_sysrisk(self, direction, magnitude, phi):
        """系统性风险 = Σ|magnitude| × direction × vulnerability

        经济学含义:
        - |magnitude|: 传导幅度(价格变化大小)
        - direction: 传导概率
        - vulnerability = 1 - self_sufficiency: 进口依赖国更脆弱
        """
        vulnerability = 1.0 - phi[:, 0]  # 自给率低=脆弱
        risk = np.sum(np.abs(magnitude) * direction * vulnerability)
        return float(risk)

    def compute_effloss(self, A_orig, A_new):
        """效率损失 = 新增边数 / 原始边数"""
        n_new = np.sum((A_new > 0) & (A_orig == 0))
        n_orig = max(np.sum(A_orig > 0), 1)
        return float(n_new / n_orig)

    def reset(self, scenario_idx=None):
        if scenario_idx is None:
            scenario_idx = np.random.randint(len(self.scenarios))
        t = self.scenarios[scenario_idx]
        self.t = t
        year = pd.Timestamp(self.dates[t]).year
        self.A_orig = self.adj_cache[year].copy()
        self.A = self.A_orig.copy()
        self.phi = self.node_feat_cache[year]
        self.intl_curr = self.intl[t]
        self.x_history = self.price[t - 6:t]
        self.intl_history = self.intl[t - 6:t]
        self.k_used = 0

        d0, m0 = self.rollout(self.A_orig, self.phi, self.x_history, self.intl_history)
        self.baseline_risk = self.compute_sysrisk(d0, m0, self.phi)
        self.current_risk = self.baseline_risk
        return self._get_state()

    def _get_state(self):
        return {
            "A": self.A.copy(), "phi": self.phi.copy(),
            "intl_curr": self.intl_curr, "k_used": self.k_used,
            "baseline_risk": self.baseline_risk, "current_risk": self.current_risk,
        }

    def step(self, action):
        """执行新增边action: {importer: j, exporter: i}"""
        j = action["importer"]
        i = action["exporter"]
        if self.A[i, j] == 0 and i != j:
            self.A[i, j] = 0.15
            self._renormalize(j)
            self.k_used += 1

        d, m = self.rollout(self.A, self.phi, self.x_history, self.intl_history)
        new_risk = self.compute_sysrisk(d, m, self.phi)
        effloss = self.compute_effloss(self.A_orig, self.A)
        reward = -(new_risk - self.current_risk)
        self.current_risk = new_risk
        done = self.k_used >= self.budget
        return self._get_state(), reward, done, {"risk": new_risk, "effloss": effloss}

    def _renormalize(self, j):
        col_sum = self.A[:, j].sum()
        if col_sum > 0:
            self.A[:, j] = self.A[:, j] / col_sum

    def evaluate_topology(self, A):
        d, m = self.rollout(A, self.phi, self.x_history, self.intl_history)
        risk = self.compute_sysrisk(d, m, self.phi)
        effloss = self.compute_effloss(self.A_orig, A)
        return risk, effloss


if __name__ == "__main__":
    print("=" * 60)
    print("Graph ODE环境V2验证(magnitude风险指标)")
    print("=" * 60)
    env = GraphODEEnvV2(lambda_eff=1.0, budget=20)
    state = env.reset(scenario_idx=0)
    print(f"\n基线风险: {state['baseline_risk']:.4f}")
    print(f"非零边: {(state['A']>0).sum()}")

    # 关键验证: A=0时风险应显著下降
    A_zero = np.zeros_like(env.A_orig)
    risk_zero, _ = env.evaluate_topology(A_zero)
    print(f"\nA=0风险: {risk_zero:.4f} (变化{(risk_zero-state['baseline_risk'])/state['baseline_risk']*100:+.1f}%)")

    # 多元化
    A_div = env.A_orig.copy()
    for j in range(env.n):
        for i in range(env.n):
            if i != j and A_div[i, j] == 0:
                A_div[i, j] = 0.05
        s = A_div[:, j].sum()
        if s > 0:
            A_div[:, j] /= s
    risk_div, _ = env.evaluate_topology(A_div)
    print(f"多元化风险: {risk_div:.4f} (变化{(risk_div-state['baseline_risk'])/state['baseline_risk']*100:+.1f}%)")

    # 多情景验证
    print(f"\n=== 多情景A=0验证 ===")
    changes = []
    for idx in range(min(10, len(env.scenarios))):
        s = env.reset(scenario_idx=idx)
        bl = s["baseline_risk"]
        r0, _ = env.evaluate_topology(np.zeros_like(env.A_orig))
        chg = (r0 - bl) / bl * 100
        changes.append(chg)
        print(f"  情景{idx}: 基线{bl:.4f} -> A=0 {r0:.4f} ({chg:+.1f}%)")
    print(f"  平均: {np.mean(changes):+.1f}%")
    dep = abs(np.mean(changes)) > 20
    print(f"\n环境对A敏感: {'✅' if dep else '❌'}")
