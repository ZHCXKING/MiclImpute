# %%
"""
生成对抗填补网络 (GAINImputer)
参考论文: Yoon, Jordon, & van der Schaar, "GAIN: Missing Data Imputation using Generative Adversarial Nets", ICML 2018.
严格对应原论文 Algorithm 1:
- 内部使用 MinMaxScaler 缩放到 [0, 1]（仅基于观测值计算 min/max，避免缺失位置填 0 污染极值）
- 提示矩阵 H = B * M + 0.5 * (1 - B)
- 判别器损失 L_D 与生成器对抗损失 L_G + alpha * L_M
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from ..utils import get_device, set_seed
from .base import BaseImputer


# %%
class _GAINGenerator(nn.Module):
    def __init__(self, dim: int, h_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, m], dim=1)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        return torch.sigmoid(self.fc3(h))


class _GAINDiscriminator(nn.Module):
    def __init__(self, dim: int, h_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, h], dim=1)
        hidden = F.relu(self.fc1(inp))
        hidden = F.relu(self.fc2(hidden))
        return torch.sigmoid(self.fc3(hidden))


# %%
class GAINImputer(BaseImputer):
    """生成对抗填补网络 (GAIN)"""

    def __init__(
        self,
        batch_size: int = 256,
        hint_rate: float = 0.9,
        alpha: float = 100.0,
        epochs: int = 200,
        lr: float = 1e-3,
        hidden_dim: Optional[int] = None,
        seed: int = 42,
        device: Optional[str] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        # 兼容 epoch / learning_rate 别名参数
        if "epoch" in kwargs:
            epochs = int(kwargs.pop("epoch"))
        if "learning_rate" in kwargs:
            lr = float(kwargs.pop("learning_rate"))
        super().__init__(name="GAIN", seed=seed, **kwargs)
        self.batch_size: int = batch_size
        self.hint_rate: float = hint_rate
        self.alpha: float = alpha
        self.epochs: int = epochs
        self.lr: float = lr
        self.hidden_dim: Optional[int] = hidden_dim
        self.device: torch.device = get_device(device)
        self.verbose: bool = verbose
        self.scaler: MinMaxScaler = MinMaxScaler()
        self.G_: Optional[_GAINGenerator] = None
        self.D_: Optional[_GAINDiscriminator] = None

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        set_seed(self.seed)
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        # MinMaxScaler 直接支持含 NaN 的矩阵，仅在观测值上统计 min/max
        X_scaled = self.scaler.fit_transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        M_t = torch.tensor(mask_np, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(X_t, M_t), batch_size=self.batch_size, shuffle=True)

        _, dim = X_t.shape
        h_dim = self.hidden_dim if self.hidden_dim is not None else max(32, dim * 2)
        self.G_ = _GAINGenerator(dim, h_dim).to(self.device)
        self.D_ = _GAINDiscriminator(dim, h_dim).to(self.device)

        opt_G = torch.optim.Adam(self.G_.parameters(), lr=self.lr)
        opt_D = torch.optim.Adam(self.D_.parameters(), lr=self.lr)

        self.G_.train()
        self.D_.train()
        for _ in range(self.epochs):
            for x, m in loader:
                # 1. 更新判别器 D
                z = torch.rand_like(x) * 0.01
                b = torch.bernoulli(torch.full_like(m, self.hint_rate))
                h = b * m + 0.5 * (1.0 - b)
                x_tilde = m * x + (1.0 - m) * z

                with torch.no_grad():
                    x_bar = self.G_(x_tilde, m)
                    x_hat = m * x + (1.0 - m) * x_bar

                d_prob = self.D_(x_hat, h)
                d_loss = -torch.mean(
                    m * torch.log(d_prob + 1e-8) + (1.0 - m) * torch.log(1.0 - d_prob + 1e-8)
                )
                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()

                # 2. 更新生成器 G
                z = torch.rand_like(x) * 0.01
                b = torch.bernoulli(torch.full_like(m, self.hint_rate))
                h = b * m + 0.5 * (1.0 - b)
                x_tilde = m * x + (1.0 - m) * z

                x_bar = self.G_(x_tilde, m)
                x_hat = m * x + (1.0 - m) * x_bar
                d_prob = self.D_(x_hat, h)

                g_adv = -torch.mean((1.0 - m) * torch.log(d_prob + 1e-8))
                g_mse = torch.sum(m * (x - x_bar) ** 2) / (torch.sum(m) + 1e-8)
                g_loss = g_adv + self.alpha * g_mse

                opt_G.zero_grad()
                g_loss.backward()
                opt_G.step()

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.G_ is not None
        self.G_.eval()
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        x = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        m = torch.tensor(mask_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            z = torch.rand_like(x) * 0.01
            x_tilde = m * x + (1.0 - m) * z
            x_bar = self.G_(x_tilde, m)
            x_hat = m * x + (1.0 - m) * x_bar

        x_inv = self.scaler.inverse_transform(x_hat.cpu().numpy())
        return x_inv.astype("float64")
