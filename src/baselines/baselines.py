"""
MVP-1 基线模型

1. SIR传播基线: 手设传播规则, 不学习动力学
   - 冲击沿贸易边按固定beta传播, 按gamma恢复
   - 验证: Graph ODE学到的动力学是否优于手设规则

2. 线性VAR基线: 向量自回归, 无图结构
   - 验证: 图结构+非线性是否优于线性无图

3. 持久化基线: 用最后一月值预测(下界)
"""
import torch
import torch.nn as nn
import numpy as np


class SIRBaseline(nn.Module):
    """SIR传播基线: 手设beta/gamma, 冲击沿贸易边传播

    不学习传播动力学, 用固定规则:
    - 感染: beta * A * h (沿贸易边传播)
    - 恢复: gamma * h
    - beta, gamma可学习但传播规则固定(线性)
    """
    def __init__(self, n_countries, hidden_dim=16):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(0.5))  # 传播率
        self.gamma = nn.Parameter(torch.tensor(0.3))  # 恢复率
        self.direction_head = nn.Linear(1, 1)
        self.magnitude_head = nn.Linear(1, 1)

    def forward(self, x, mask, A, intl, **kwargs):
        B, H, N = x.shape
        # 用最后一月的价格状态作为初始"感染"
        h0 = x[:, -1, :]  # [B, N]
        # SIR传播(1步简化)
        # 新感染 = beta * (A^T @ h) - gamma * h
        h_next = self.beta * torch.bmm(A.transpose(1, 2), h0.unsqueeze(-1)).squeeze(-1) - self.gamma * h0
        # 加国际冲击
        h_next = h_next + 0.5 * intl[:, -1:].expand(-1, N)
        direction = self.direction_head(h_next.unsqueeze(-1)).squeeze(-1)
        magnitude = self.magnitude_head(h_next.unsqueeze(-1)).squeeze(-1)
        return {"direction": direction, "magnitude": magnitude}


class LinearVARBaseline(nn.Module):
    """线性VAR基线: 无图结构, 各国独立线性自回归"""
    def __init__(self, n_countries, history_months=6, hidden_dim=32):
        super().__init__()
        self.history = history_months
        # 各国独立的线性AR: [H] -> [1]
        self.ar = nn.Linear(history_months, 1)
        self.direction_head = nn.Linear(1, 1)
        self.magnitude_head = nn.Linear(1, 1)

    def forward(self, x, mask, A, intl, **kwargs):
        B, H, N = x.shape
        # 每国独立AR
        x_flat = x.permute(0, 2, 1).reshape(B * N, H)  # [B*N, H]
        x_flat = x_flat * mask.permute(0, 2, 1).reshape(B * N, H)
        h = self.ar(x_flat)  # [B*N, 1]
        h = h.reshape(B, N)
        direction = self.direction_head(h.unsqueeze(-1)).squeeze(-1)
        magnitude = self.magnitude_head(h.unsqueeze(-1)).squeeze(-1)
        return {"direction": direction, "magnitude": magnitude}


class PersistenceBaseline(nn.Module):
    """持久化基线: 用最后一月值预测(下界)"""
    def __init__(self, n_countries):
        super().__init__()
        self.direction_head = nn.Linear(1, 1)
        self.magnitude_head = nn.Linear(1, 1)

    def forward(self, x, mask, A, intl, **kwargs):
        B, H, N = x.shape
        h = x[:, -1, :]  # [B, N] 最后一月
        direction = self.direction_head(h.unsqueeze(-1)).squeeze(-1)
        magnitude = self.magnitude_head(h.unsqueeze(-1)).squeeze(-1)
        return {"direction": direction, "magnitude": magnitude}


class GATBaseline(nn.Module):
    """GAT基线: 图注意力网络但无ODE动力学(对照Graph ODE的ODE约束价值)"""
    def __init__(self, n_countries, hidden_dim=32, history_months=6, n_heads=4):
        super().__init__()
        self.encoder = nn.GRU(1, hidden_dim, batch_first=True)
        # 简化GAT: 1层图注意力
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.direction_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.magnitude_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.hidden_dim = hidden_dim

    def gat_layer(self, h, A):
        """单层GAT: A为邻接掩码"""
        N, D = h.shape
        h_trans = self.W(h)  # [N, D]
        # 注意力
        h_i = h_trans.unsqueeze(1).expand(N, N, D)
        h_j = h_trans.unsqueeze(0).expand(N, N, D)
        attn_input = torch.cat([h_i, h_j], dim=-1)  # [N, N, 2D]
        attn = torch.nn.functional.leaky_relu(self.attn(attn_input)).squeeze(-1)  # [N, N]
        attn = attn.masked_fill(A == 0, -1e9)
        attn = torch.softmax(attn, dim=1)
        attn = attn * (A > 0).float()
        h_out = torch.matmul(attn, h_trans)
        return h_out

    def forward(self, x, mask, A, intl, **kwargs):
        B, H, N = x.shape
        x_rearr = x.permute(0, 2, 1).reshape(B * N, H, 1) * mask.permute(0, 2, 1).reshape(B * N, H, 1)
        _, h_gru = self.encoder(x_rearr)
        h0 = h_gru.squeeze(0).reshape(B, N, -1)
        # GAT 1层
        directions, magnitudes = [], []
        for b in range(B):
            h = self.gat_layer(h0[b], A[b])
            d = self.direction_head(h).squeeze(-1)
            m = self.magnitude_head(h).squeeze(-1)
            directions.append(d)
            magnitudes.append(m)
        return {
            "direction": torch.stack(directions),
            "magnitude": torch.stack(magnitudes),
        }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, H, N = 4, 6, 66
    x = torch.randn(B, H, N).to(device)
    mask = torch.ones(B, H, N).to(device)
    A = torch.rand(N, N).to(device) * 0.1
    A = (A > 0.05).float()
    intl = torch.randn(B, H).to(device)

    for name, cls in [("SIR", SIRBaseline), ("LinearVAR", LinearVARBaseline),
                      ("Persistence", PersistenceBaseline), ("GAT", GATBaseline)]:
        model = cls(N).to(device)
        A_batch = A.unsqueeze(0).expand(B, -1, -1).to(device)  # [B, N, N]
        out = model(x, mask, A_batch, intl)
        n = sum(p.numel() for p in model.parameters())
        print(f"{name:15s}: params={n:6d}, dir={out['direction'].shape}, mag={out['magnitude'].shape}")
    print("\n✅ 基线模型验证通过")
