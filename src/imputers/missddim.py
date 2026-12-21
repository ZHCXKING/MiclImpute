# %%
r"""
MissDDIM: 确定性条件 DDIM 表格填补器 (CIKM 2025)
参考: Zhou, Bouadjenek & Aryal, "MissDDIM: Deterministic and Efficient Conditional
Diffusion for Tabular Data Imputation", CIKM 2025 (arXiv:2508.03083)

严格对应原文:
- 条件 DDPM 训练 (Eq 4-6, 8): 噪声预测网络 eps_theta(x_t^mis, t | x_0^obs) 只对
  目标 (真缺失/伪缺失) 维度建模, 观测维度作为条件上下文; 目标维前向加噪
  x_t^mis = sqrt(ab_t)·x0^mis + sqrt(1-ab_t)·eps, 损失仅计目标维;
- 自掩码训练 (§2.3.3): 每批次从观测格随机抽取子集作伪目标, 其余观测格作条件,
  无需完整数据与外部预填补;
- 确定性 DDIM 采样 (Eq 7, eta=0): 非马尔可夫更新
  x_{t-1} = sqrt(ab_{t-1})·(x_t - sqrt(1-ab_t)·eps)/sqrt(ab_t)
            + sqrt(1-ab_{t-1})·eps, 单次前向、输出可复现;
- 骨干 (§2.4, 官方基于 TabCSDI 裁剪): 逐特征 token 的 Transformer 编码器 +
  逐特征残差 MLP 头 (官方移除时序模块仅保留特征级结构)。

协议适配 (与其他深度基线一致): TabularCoder 整数类别码视作连续维,
StandardScaler 在其上再缩放; beta 线性调度 1e-4→0.02, T=100 (原文同值)。
自掩码比例: 逐行 ~U(0.2, 0.8) (原文 "随机子集" 未给定点值, 覆盖评测缺失率区间)。
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from ..utils import get_device, set_seed
from .base import BaseImputer


# %%
class _SinusoidalTime(nn.Module):
    """标量时间 t/T 的正弦位置编码 (dim 维)"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, dtype=torch.float32, device=u.device)
                           * (-math.log(10000.0) / max(1, half)))
        args = u[:, None] * freqs[None, :] * 100.0
        return torch.cat([args.cos(), args.sin()], dim=1)


# %%
class _CondDenoiser(nn.Module):
    """TabCSDI 裁剪版条件噪声网络: 逐特征 token (x_t, x_obs, ctx) + 时间/位置嵌入
    -> TransformerEncoder -> 逐特征 MLP 头 -> eps 预测 (B, D)"""

    def __init__(self, d: int, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 dropout: float = 0.1, t_dim: int = 64) -> None:
        super().__init__()
        self.time_map = nn.Sequential(
            _SinusoidalTime(t_dim), nn.Linear(t_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.inp = nn.Linear(3, d_model)          # [x_t_j, x_obs_j, ctx_j]
        self.pos = nn.Parameter(torch.randn(1, d, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 2, dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers, enable_nested_tensor=False)
        self.head_w = nn.Parameter(torch.randn(1, d, d_model) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(1, d))

    def forward(self, x_t: torch.Tensor, x_obs: torch.Tensor, ctx: torch.Tensor,
                t_emb: torch.Tensor) -> torch.Tensor:
        feats = torch.stack([x_t, x_obs, ctx], dim=2)          # (B, D, 3)
        tok = self.inp(feats) + self.time_map(t_emb).unsqueeze(1) + self.pos
        h = self.encoder(tok)
        return (h * self.head_w).sum(dim=-1) + self.head_b       # (B, D)


# %%
class MissDDIMImputer(BaseImputer):
    """条件 DDPM 训练 + 确定性 DDIM 采样的表格填补器 (MissDDIM, CIKM 2025)"""

    def __init__(
        self,
        T: int = 100,               # 官方扩散步数 (Table 2: T=100)
        sampling_steps: int = 100,  # DDIM 采样步数 (<=T; 官方亦测 50/20)
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        epochs: int = 200,
        batch_size: int = 256,
        lr: float = 1e-3,
        self_mask_low: float = 0.2,
        self_mask_high: float = 0.8,
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if "epoch" in kwargs:
            epochs = int(kwargs.pop("epoch"))
        super().__init__(name="MissDDIM", seed=seed, **kwargs)
        self.T = T
        self.sampling_steps = min(sampling_steps, T)
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.self_mask_low = self_mask_low
        self.self_mask_high = self_mask_high
        self.device = get_device(device)
        self.scaler = StandardScaler()
        self.net_: Optional[_CondDenoiser] = None

        # beta 线性调度 1e-4 -> 0.02 (DDPM 标准)
        betas = np.linspace(1e-4, 0.02, T, dtype="float64")
        ab = np.cumprod(1.0 - betas)
        self._ab = np.concatenate([[1.0], ab])            # 索引 0..T, ab[0]=1
        self._sqrt_ab = np.sqrt(self._ab)
        self._sqrt_1mab = np.sqrt(np.maximum(1e-12, 1.0 - self._ab))

    # %%
    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        set_seed(self.seed)
        arr = X_nan.to_numpy(dtype="float64")
        obs_np = ~np.isnan(arr)
        Xs = np.nan_to_num(self.scaler.fit_transform(arr), nan=0.0)

        dev = self.device
        X = torch.as_tensor(Xs, dtype=torch.float32, device=dev)
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=dev)  # 1=观测
        sqrt_ab = torch.as_tensor(self._sqrt_ab, dtype=torch.float32, device=dev)
        sqrt_1mab = torch.as_tensor(self._sqrt_1mab, dtype=torch.float32, device=dev)

        n, d = X.shape
        self.net_ = _CondDenoiser(d, self.d_model, self.n_layers, self.n_heads,
                                 self.dropout).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed)

        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen, device=dev)
            for i in range(0, n, self.batch_size):
                rows = perm[i: i + self.batch_size]
                x0 = X[rows]
                ob = obs[rows]
                b = x0.shape[0]

                # 自掩码: 逐行比率 ~ U(low, high), 从观测格抽伪目标
                rate = self.self_mask_low + (self.self_mask_high - self.self_mask_low) \
                    * torch.rand(b, 1, generator=gen, device=dev)
                tgt = (torch.rand(b, d, generator=gen, device=dev) < rate) & ob.bool()
                ctx = ob * (~tgt).float()                  # 条件上下文格

                t_idx = torch.randint(1, self.T + 1, (b,), generator=gen, device=dev)
                sab = sqrt_ab[t_idx].unsqueeze(1)
                s1m = sqrt_1mab[t_idx].unsqueeze(1)
                eps = torch.randn(b, d, generator=gen, device=dev)

                x_t = sab * x0 + s1m * eps                  # 目标维前向加噪
                x_t = x_t * tgt.float()                    # 上下文维置零
                x_ctx = x0 * ctx                            # 条件值 (目标维置零)
                t_emb = t_idx.float() / float(self.T)

                pred = self.net_(x_t, x_ctx, ctx, t_emb)
                sel = tgt.float()
                loss = ((pred - eps) ** 2 * sel).sum() / sel.sum().clamp_min(1.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net_.eval()

    # %%
    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.net_ is not None
        arr = X_nan.to_numpy(dtype="float64")
        obs = torch.as_tensor(~np.isnan(arr), dtype=torch.float32, device=self.device)
        Xs = np.nan_to_num(self.scaler.transform(arr), nan=0.0)
        x0 = torch.as_tensor(Xs, dtype=torch.float32, device=self.device)
        n, d = x0.shape

        dev = self.device
        sqrt_ab = torch.as_tensor(self._sqrt_ab, dtype=torch.float32, device=dev)
        sqrt_1mab = torch.as_tensor(self._sqrt_1mab, dtype=torch.float32, device=dev)
        miss = 1.0 - obs
        ctx = obs

        # DDIM 确定性采样 (eta=0): 目标(缺失)维从纯噪声反向, 上下文维全程置零
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed + 1)
        steps = torch.linspace(self.T, 1, self.sampling_steps).round().long()
        x = torch.randn(n, d, generator=gen, device=dev) * sqrt_1mab[self.T]

        with torch.no_grad():
            for i in range(len(steps)):
                t = int(steps[i])
                t_prev = int(steps[i + 1]) if i + 1 < len(steps) else 0
                t_emb = torch.full((n,), t / float(self.T), dtype=torch.float32, device=dev)
                eps = self.net_(x * miss, x0 * ctx, ctx, t_emb)
                x0_pred = (x - sqrt_1mab[t] * eps) / sqrt_ab[t].clamp_min(1e-6)
                if t_prev > 0:
                    x = sqrt_ab[t_prev] * x0_pred + sqrt_1mab[t_prev] * eps
                    x = x * miss                     # 只在缺失维演化
                else:
                    x = x0_pred * miss               # 最后一档: 直接取 x0 预测
        out = (x * miss + x0 * ctx).cpu().numpy()     # 观测格锁定
        return self.scaler.inverse_transform(out)
