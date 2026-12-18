# %%
"""
掩码自编码器填补器 (ReMaskerImputer)
参考论文: Du, Melis, & Wang, "ReMasker: Imputing Tabular Data with Masked Autoencoding", ICLR 2024.
严格对应原论文 Section 3.2 & Algorithm 1:
- 对每个特征 j 学习线性编码 enc_j(x_j) = w_j * x_j + b_j，并加上特征位置编码 (Positional Encoding)
- 训练时在已观测掩码 M (m_i = 1) 上随机采样重掩码 M' (remask, ratio=mask_ratio)
- 被掩码或原本缺失的位置填入共享的可学习 [MASK] Token，通过非对称 Transformer Encoder-Decoder 重构
- 损失函数同时计算 I_remask (重掩码位置) 与 I_unmask (未掩码观测位置) 的 MSE (原论文 Table 3 证明 I_remask U I_unmask 最优)
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from ..utils import get_device, set_seed
from .base import BaseImputer


# %%
def _build_sinusoidal_pe(num_features: int, embed_dim: int, device: torch.device) -> torch.Tensor:
    """生成 (1, num_features, embed_dim) 的正余弦特征位置编码"""
    pe = torch.zeros(num_features, embed_dim, device=device)
    position = torch.arange(0, num_features, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / embed_dim)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: embed_dim // 2])
    return pe.unsqueeze(0)


class _ReMaskerNet(nn.Module):
    def __init__(
        self,
        num_features: int,
        embed_dim: int = 32,
        encoder_depth: int = 4,
        decoder_depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.embed_dim = embed_dim

        # 逐特征独立线性编码: enc_j(x_j) = w_j * x_j + b_j
        self.weight = nn.Parameter(torch.randn(1, num_features, embed_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(1, num_features, embed_dim))
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_depth, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(embed_dim)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_depth, enable_nested_tensor=False)
        self.dec_norm = nn.LayerNorm(embed_dim)

        # 逐特征投影回标量值
        self.head_w = nn.Parameter(torch.randn(1, num_features, embed_dim) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(1, num_features))

    def forward(self, x: torch.Tensor, visible_mask: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        """
        x: (B, D) 输入特征
        visible_mask: (B, D) 1.0 表示当前可见特征 (I_unmask)，0.0 表示缺失或被重掩码特征
        pe: (1, D, E) 位置编码
        """
        vis = visible_mask.unsqueeze(-1)  # (B, D, 1)
        feat_emb = x.unsqueeze(-1) * self.weight + self.bias  # (B, D, E)

        # Encoder 仅利用可见特征信息（不可见位置用零向量 + key_padding_mask 屏蔽）
        enc_in = feat_emb * vis + pe
        # 防止某行全被掩码导致 MultiheadAttention softmax NaN (向量化回退为仅第 0 列可见)
        pad_mask = visible_mask <= 0.5
        all_masked = pad_mask.all(dim=1, keepdim=True)  # (B, 1)
        first_col = torch.zeros_like(pad_mask)
        first_col[:, 0] = True
        pad_mask = torch.where(all_masked, first_col, pad_mask)

        z = self.encoder(enc_in, src_key_padding_mask=pad_mask)
        z = self.enc_norm(z)

        # Decoder 在不可见位置填入可学习的共享 [MASK] token，并再次加上位置编码
        mask_tokens = self.mask_token.expand(x.size(0), self.num_features, -1)
        dec_in = z * vis + mask_tokens * (1.0 - vis) + pe
        dec_out = self.dec_norm(self.decoder(dec_in))

        pred = (dec_out * self.head_w).sum(dim=-1) + self.head_b
        return pred


# %%
class ReMaskerImputer(BaseImputer):
    """基于 Transformer 掩码自编码器的表格填补器 (ReMasker, ICLR 2024)"""

    def __init__(
        self,
        embed_dim: int = 32,
        encoder_depth: int = 4,
        decoder_depth: int = 2,
        num_heads: int = 4,
        mask_ratio: float = 0.5,
        batch_size: int = 128,
        epochs: int = 150,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="ReMasker", seed=seed, **kwargs)
        self.embed_dim: int = embed_dim
        self.encoder_depth: int = encoder_depth
        self.decoder_depth: int = decoder_depth
        self.num_heads: int = num_heads
        self.mask_ratio: float = mask_ratio
        self.batch_size: int = batch_size
        self.epochs: int = epochs
        self.lr: float = lr
        self.weight_decay: float = weight_decay
        self.device: torch.device = get_device(device)
        self.scaler: MinMaxScaler = MinMaxScaler()
        self.model_: Optional[_ReMaskerNet] = None
        self.pe_: Optional[torch.Tensor] = None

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
        self.pe_ = _build_sinusoidal_pe(dim, self.embed_dim, self.device)
        self.model_ = _ReMaskerNet(
            num_features=dim,
            embed_dim=self.embed_dim,
            encoder_depth=self.encoder_depth,
            decoder_depth=self.decoder_depth,
            num_heads=self.num_heads,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs), eta_min=1e-5)

        self.model_.train()
        for _ in range(self.epochs):
            for x_b, m_b in loader:
                # 在已观测位置 m_b == 1 上按 mask_ratio 进行二次随机掩码 (Re-masking)
                keep_prob = torch.full_like(m_b, 1.0 - self.mask_ratio)
                m_prime = torch.bernoulli(keep_prob)
                vis_mask = m_b * m_prime
                remask = m_b * (1.0 - m_prime)

                # 确保每行至少保留 1 个可见特征 (向量化回退, 无同步)
                has_obs = m_b.sum(dim=1, keepdim=True) > 0
                no_vis = vis_mask.sum(dim=1, keepdim=True) == 0
                fix = has_obs & no_vis
                vis_mask = torch.where(fix, m_b, vis_mask)
                remask = torch.where(fix, torch.zeros_like(remask), remask)

                pred = self.model_(x_b, vis_mask, self.pe_)

                # 计算 I_remask 与 I_unmask 上的重构 MSE (原论文 Table 3)
                diff_sq = (pred - x_b) ** 2
                loss_remask = (diff_sq * remask).sum() / (remask.sum() + 1e-8)
                loss_unmask = (diff_sq * vis_mask).sum() / (vis_mask.sum() + 1e-8)
                loss = loss_remask + 0.5 * loss_unmask

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None and self.pe_ is not None
        self.model_.eval()
        X_np = X_nan.to_numpy(dtype="float32")
        mask_np = (~np.isnan(X_np)).astype("float32")

        X_scaled = self.scaler.transform(X_np)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0).astype("float32")

        # 张量直接驻留 GPU, 整体一次 D2H (避免逐批次往返)
        tensor_x = torch.as_tensor(X_scaled, dtype=torch.float32, device=self.device)
        tensor_m = torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(tensor_x, tensor_m), batch_size=self.batch_size, shuffle=False)

        preds = []
        with torch.no_grad():
            for x_b, m_b in loader:
                pred_b = self.model_(x_b, m_b, self.pe_)
                preds.append(m_b * x_b + (1.0 - m_b) * pred_b)

        x_hat = torch.cat(preds, dim=0).cpu().numpy()
        return self.scaler.inverse_transform(x_hat).astype("float64")
