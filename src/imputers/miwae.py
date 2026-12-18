# %%
r"""
缺失数据重要性加权自编码器 (MIWAEImputer)
参考论文: Mattei & Frellsen, "MIWAE: Deep Generative Modelling and Imputation of Incomplete Data Sets", ICML 2019.
- 内部使用 StandardScaler (遵循约定，在 TabularCoder 之上应用自身缩放，缺失位置填 0 作为零插补函数 \iota(x^o))
- 训练阶段最大化 K 个重要性采样样本的观测似然下界 (Eq. 4)
- 推理阶段使用 L 个重要性样本的自归一化重要性加权期望 (Eq. 10 & Eq. 11) 进行填补
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.distributions import Normal
from torch.utils.data import DataLoader, TensorDataset

from ..utils import get_device, set_seed
from .base import BaseImputer


# %%
class _MIWAENet(nn.Module):
    def __init__(self, x_dim: int, h_dim: int = 128, z_dim: int = 10) -> None:
        super().__init__()
        self.enc_h1 = nn.Linear(x_dim, h_dim)
        self.enc_h2 = nn.Linear(h_dim, h_dim)
        self.enc_mu = nn.Linear(h_dim, z_dim)
        self.enc_logvar = nn.Linear(h_dim, z_dim)

        self.dec_h1 = nn.Linear(z_dim, h_dim)
        self.dec_h2 = nn.Linear(h_dim, h_dim)
        self.dec_mu = nn.Linear(h_dim, x_dim)
        self.dec_logvar = nn.Linear(h_dim, x_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.enc_h1(x))
        h = torch.tanh(self.enc_h2(h))
        return self.enc_mu(h), self.enc_logvar(h).clamp(-6.0, 4.0)

    def decode(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.dec_h1(z))
        h = torch.tanh(self.dec_h2(h))
        # 按照原论文 Section 4.3，限制观测模型最小标准差 >= 0.01 以防止方差坍缩
        return self.dec_mu(h), self.dec_logvar(h).clamp(-4.6, 4.0)

    def forward(
        self, x: torch.Tensor, K: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, x_dim = x.shape
        mu_q, logvar_q = self.encode(x)
        std_q = torch.exp(0.5 * logvar_q) + 1e-4
        eps = torch.randn(K, batch_size, mu_q.shape[1], device=x.device)
        z = mu_q.unsqueeze(0) + eps * std_q.unsqueeze(0)

        z_flat = z.reshape(-1, z.shape[-1])
        mu_p_flat, logvar_p_flat = self.decode(z_flat)
        mu_p = mu_p_flat.view(K, batch_size, x_dim)
        logvar_p = logvar_p_flat.view(K, batch_size, x_dim)
        return mu_q, logvar_q, z, mu_p, logvar_p


# %%
class MIWAEImputer(BaseImputer):
    """重要性加权变分自编码器填补器 (MIWAE)"""

    def __init__(
        self,
        n_hidden: int = 128,
        n_latent: int = 10,
        K: int = 20,
        L: int = 200,
        batch_size: int = 256,
        epochs: int = 200,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        if "epoch" in kwargs:
            epochs = int(kwargs.pop("epoch"))
        if "learning_rate" in kwargs:
            lr = float(kwargs.pop("learning_rate"))
        super().__init__(name="MIWAE", seed=seed, **kwargs)
        self.n_hidden: int = n_hidden
        self.n_latent: int = n_latent
        self.K: int = K
        self.L: int = L
        self.batch_size: int = batch_size
        self.epochs: int = epochs
        self.lr: float = lr
        self.device: torch.device = get_device(device)
        self.verbose: bool = verbose
        self.scaler: StandardScaler = StandardScaler()
        self.model_: Optional[_MIWAENet] = None

    def _compute_loss(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
        z: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
    ) -> torch.Tensor:
        K = z.shape[0]
        x_rep = x.unsqueeze(0).expand(K, -1, -1)
        m_rep = m.unsqueeze(0).expand(K, -1, -1)

        std_p = torch.exp(0.5 * logvar_p) + 1e-3
        log_p_x_given_z = Normal(mu_p, std_p).log_prob(x_rep)
        log_p_x_given_z = (log_p_x_given_z * m_rep).sum(dim=-1)

        log_p_z = Normal(0.0, 1.0).log_prob(z).sum(dim=-1)
        std_q = torch.exp(0.5 * logvar_q) + 1e-4
        log_q_z_given_x = Normal(mu_q.unsqueeze(0), std_q.unsqueeze(0)).log_prob(z).sum(dim=-1)

        log_w = log_p_x_given_z + log_p_z - log_q_z_given_x
        log_mean_w = torch.logsumexp(log_w, dim=0) - float(np.log(K))
        return -torch.mean(log_mean_w)

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        set_seed(self.seed)
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.fit_transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        M_t = torch.tensor(mask_np, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(X_t, M_t), batch_size=self.batch_size, shuffle=True)

        dim = X_t.shape[1]
        z_dim = min(self.n_latent, max(2, dim))
        self.model_ = _MIWAENet(x_dim=dim, h_dim=self.n_hidden, z_dim=z_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

        self.model_.train()
        for _ in range(self.epochs):
            for x_batch, m_batch in loader:
                optimizer.zero_grad()
                mu_q, logvar_q, z, mu_p, logvar_p = self.model_(x_batch, K=self.K)
                loss = self._compute_loss(x_batch, m_batch, mu_q, logvar_q, z, mu_p, logvar_p)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                optimizer.step()

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        # 张量直接驻留 GPU, 整体一次 D2H (避免逐批次往返)
        tensor_x = torch.as_tensor(X_scaled, dtype=torch.float32, device=self.device)
        tensor_m = torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(tensor_x, tensor_m), batch_size=self.batch_size, shuffle=False)

        imputed_batches = []
        with torch.no_grad():
            for x_batch, m_batch in loader:
                mu_q, logvar_q, z, mu_p, logvar_p = self.model_(x_batch, K=self.L)

                std_p = torch.exp(0.5 * logvar_p) + 1e-3
                x_exp = x_batch.unsqueeze(0).expand(self.L, -1, -1)
                m_exp = m_batch.unsqueeze(0).expand(self.L, -1, -1)

                log_p_x_given_z = Normal(mu_p, std_p).log_prob(x_exp)
                log_p_x_given_z = (log_p_x_given_z * m_exp).sum(dim=-1)
                log_p_z = Normal(0.0, 1.0).log_prob(z).sum(dim=-1)
                std_q = torch.exp(0.5 * logvar_q) + 1e-4
                log_q_z_given_x = Normal(mu_q.unsqueeze(0), std_q.unsqueeze(0)).log_prob(z).sum(dim=-1)

                log_w = log_p_x_given_z + log_p_z - log_q_z_given_x
                w = F.softmax(log_w, dim=0)
                imputed_batches.append((w.unsqueeze(-1) * mu_p).sum(dim=0))

        x_imputed_scaled = torch.cat(imputed_batches, dim=0).cpu().numpy()
        x_imputed = self.scaler.inverse_transform(x_imputed_scaled)
        return x_imputed.astype("float64")
