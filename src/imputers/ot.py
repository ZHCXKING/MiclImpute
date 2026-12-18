# %%
"""
最优传输填补器 (OTImputer / Sinkhorn)
参考论文: Muzellec, Josse, Boyer, & Cuturi, "Missing Data Imputation using Optimal Transport", ICML 2020.
实现支持样本外泛化 (Out-of-Sample Imputation) 的参数化 Meta Sinkhorn Imputation (原论文 Algorithm 2)
以及非参数直接优化 (Algorithm 1 Batch Sinkhorn Refinement)。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from ..utils import get_device, set_seed
from .base import BaseImputer


# %%
def _sinkhorn_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 0.1,
    n_iters: int = 20,
) -> torch.Tensor:
    """
    计算两个 mini-batch 经验分布之间的去偏 Sinkhorn Divergence (原论文 Eq. 3):
    S_eps(x, y) = OT_eps(x, y) - 0.5 * (OT_eps(x, x) + OT_eps(y, y))
    在対数域中进行 Sinkhorn 迭代以保证数值稳定性。
    """

    def _ot_eps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        n, m = a.size(0), b.size(0)
        # 计算成对平方欧氏距离矩阵 C_ij = ||a_i - b_j||^2
        c = torch.cdist(a, b, p=2.0) ** 2
        eps = max(epsilon, 1e-3)
        f = torch.zeros(n, device=a.device, dtype=a.dtype)
        g = torch.zeros(m, device=a.device, dtype=a.dtype)
        log_n = float(np.log(n))
        log_m = float(np.log(m))

        for _ in range(n_iters):
            f = -eps * torch.logsumexp((g.unsqueeze(0) - c) / eps - log_m, dim=1)
            g = -eps * torch.logsumexp((f.unsqueeze(1) - c) / eps - log_n, dim=0)

        log_p = (f.unsqueeze(1) + g.unsqueeze(0) - c) / eps - log_n - log_m
        p = torch.exp(log_p.clamp(max=0.0))
        return torch.sum(p * c)

    ot_xy = _ot_eps(x, y)
    ot_xx = _ot_eps(x, x)
    ot_yy = _ot_eps(y, y)
    return torch.clamp(ot_xy - 0.5 * (ot_xx + ot_yy), min=0.0)


class _OTMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x_init: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([x_init, m], dim=1))
        return m * x_init + (1.0 - m) * out


# %%
class OTImputer(BaseImputer):
    """基于去偏 Sinkhorn 最优传输散度的表格缺失值填补器 (ICML 2020)"""

    def __init__(
        self,
        batch_size: int = 128,
        epochs: int = 150,
        lr: float = 1e-2,
        epsilon: Optional[float] = None,
        n_pairs: int = 2,
        n_sinkhorn_iters: int = 15,
        hidden_dim: int = 64,
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="OTImpute", seed=seed, **kwargs)
        self.batch_size: int = batch_size
        self.epochs: int = epochs
        self.lr: float = lr
        self.epsilon: Optional[float] = epsilon
        self.n_pairs: int = n_pairs
        self.n_sinkhorn_iters: int = n_sinkhorn_iters
        self.hidden_dim: int = hidden_dim
        self.device: torch.device = get_device(device)
        self.scaler: StandardScaler = StandardScaler()
        self.model_: Optional[_OTMLP] = None
        self.eps_val_: float = 0.1

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        set_seed(self.seed)
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.fit_transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        M_t = torch.tensor(mask_np, dtype=torch.float32, device=self.device)
        n_samples, dim = X_t.shape

        # 按照原论文 Section 4，epsilon 设为初始化样本间中位距离的 5%
        if self.epsilon is None:
            with torch.no_grad():
                sub = X_t[: min(256, n_samples)]
                dists = torch.cdist(sub, sub, p=2.0) ** 2
                med = float(torch.median(dists).item())
                self.eps_val_ = max(0.05 * med, 0.05)
        else:
            self.eps_val_ = float(self.epsilon)

        self.model_ = _OTMLP(dim=dim, hidden_dim=max(self.hidden_dim, dim * 2)).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-5)

        b_size = min(self.batch_size, max(4, n_samples // 2))
        self.model_.train()

        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss_total = torch.tensor(0.0, device=self.device)
            for _ in range(self.n_pairs):
                perm = torch.randperm(n_samples, device=self.device)
                idx1 = perm[:b_size]
                idx2 = perm[b_size : 2 * b_size]
                if len(idx2) < 2:
                    idx2 = perm[:b_size]

                x1_imp = self.model_(X_t[idx1], M_t[idx1])
                x2_imp = self.model_(X_t[idx2], M_t[idx2])
                loss_total = loss_total + _sinkhorn_loss(
                    x1_imp, x2_imp, epsilon=self.eps_val_, n_iters=self.n_sinkhorn_iters
                )

            loss = loss_total / float(self.n_pairs)
            loss.backward()
            optimizer.step()

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        M_t = torch.tensor(mask_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            x_hat = self.model_(X_t, M_t).cpu().numpy()

        return self.scaler.inverse_transform(x_hat).astype("float64")
