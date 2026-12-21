# %%
r"""
DiffPuter: 扩散模型 + EM 的缺失值填补器 (ICLR 2025 Spotlight)
参考: Zhang, Fang, Wu & Yu, "DiffPuter: Empowering Diffusion Models for Missing Data
Imputation", ICLR 2025 (arXiv:2405.20690; 官方实现 github.com/hengruizhang98/DiffPuter)

严格对应原文/官方代码的组件:
- M-step (Algorithm 1): EDM 参数化 (Karras et al. 2022) —— Precond
  D(x, sigma) = c_skip·x + c_out·F(c_in·x, c_noise), sigma_data=0.5;
  EDMLoss (P_mean=-1.2, P_std=1.2); 数据先 z-score 再 /2 (std≈0.5=sigma_data,
  官方 main.py 同款 `X = (X-mean)/std/2`); MLPDiffusion 骨干 (Linear 投影 +
  4 层 MLP, 时间位置编码交换 sin/cos);
- E-step (Algorithm 2, 官方 diffusion_utils.impute_mask): RePaint 式混合采样 ——
  观测格取前向加噪值 x + sigma(t_next)·eps, 缺失格走 EDM Heun 二阶采样步
  (churn=1/num_steps), 每个时间步内做 N 次 RePaint 重噪声回环; 蒙特卡洛
  num_trials 次求均值; 观测格全程锁定;
- EM 外循环: 缺失格初始化为列均值 (=0), 每轮重新训练全新去噪网络 (M-step,
  官方同款 best-loss checkpoint + 早停), 再条件采样更新训练矩阵缺失格 (E-step);
  最后一轮网络用于 transform (out-of-sample: 官方同款单次 E-step)。

基准可行性缩放 (相对官方默认 max_iter=10 / 每轮至多 10001 epoch 早停 500 /
num_trials=20 / RePaint 回环 N=20, 全 150 组合网格量级约 60-250 小时):
默认 em_rounds=3, epochs=500 (早停 100), num_trials=5, repaint_n=5 ——
全部可显式调参复原官方值。编码空间约定与其他深度基线一致 (TabularCoder 整数
类别码视作连续维, StandardScaler 在其上再缩放)。
"""
from __future__ import annotations

import copy
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from ..utils import get_device, set_seed
from .base import BaseImputer

# EDM 采样常量 (官方 diffusion_utils.py 同值)
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0
S_CHURN, S_NOISE = 1.0, 1.0


# %%
class _PositionalEmbedding(nn.Module):
    """官方 model.py 同款 sin/cos 噪声位置编码 (主网络内交换 sin/cos 列)"""

    def __init__(self, num_channels: int, max_positions: int = 10000) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freqs = torch.arange(0, self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2)
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


# %%
class _MLPDenoiser(nn.Module):
    """官方 MLPDiffusion: Linear(d→dim) + dim→2dim→2dim→dim→d (SiLU) + 时间编码"""

    def __init__(self, d_in: int, dim_t: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t), nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = _PositionalEmbedding(dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))

    def forward(self, x: torch.Tensor, noise_labels: torch.Tensor) -> torch.Tensor:
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # 官方: 交换 sin/cos
        emb = self.time_embed(emb)
        return self.mlp(self.proj(x) + emb)


# %%
class _EDMPrecond(nn.Module):
    """官方 Precond: D(x, sigma) = c_skip·x + c_out·F(c_in·x, c_noise)"""

    def __init__(self, denoise_fn: nn.Module, sigma_data: float = 0.5) -> None:
        super().__init__()
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        sd2 = self.sigma_data ** 2
        c_skip = sd2 / (sigma ** 2 + sd2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + sd2).sqrt()
        c_in = 1 / (sd2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        f_x = self.denoise_fn_F((c_in * x).to(torch.float32), c_noise.flatten())
        return c_skip * x + c_out * f_x


# %%
class DiffPuterImputer(BaseImputer):
    """EDM 扩散 + EM 迭代的表格填补器 (DiffPuter, ICLR 2025)"""

    def __init__(
        self,
        hid_dim: int = 1024,
        batch_size: int = 4096,
        lr: float = 1e-4,
        em_rounds: int = 3,          # 官方 max_iter=10
        epochs: int = 500,           # 官方 10001 (早停 500)
        patience_epochs: int = 100,
        num_trials: int = 5,        # 官方 20 (蒙特卡洛采样次数)
        num_steps: int = 50,        # 官方 50 (EDM sigma 离散档数)
        repaint_n: int = 5,         # 官方硬编码 N=20 (每档 RePaint 回环数)
        sigma_data: float = 0.5,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if "epoch" in kwargs:
            epochs = int(kwargs.pop("epoch"))
        super().__init__(name="DiffPuter", seed=seed, **kwargs)
        self.hid_dim = hid_dim
        self.batch_size = batch_size
        self.lr = lr
        self.em_rounds = em_rounds
        self.epochs = epochs
        self.patience_epochs = patience_epochs
        self.num_trials = num_trials
        self.num_steps = num_steps
        self.repaint_n = repaint_n
        self.sigma_data = sigma_data
        self.P_mean = P_mean
        self.P_std = P_std
        self.device = get_device(device)
        self.scaler = StandardScaler()
        self.net_: Optional[_EDMPrecond] = None

    # %%
    # ---------------- M-step: EDM 训练 (每轮 EM 全新网络) ----------------
    def _train_denoiser(self, X_comp: torch.Tensor, gen) -> _EDMPrecond:
        n = X_comp.shape[0]
        net = _EDMPrecond(_MLPDenoiser(X_comp.shape[1], self.hid_dim), self.sigma_data).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=0)
        best_state, best_loss, wait = None, float("inf"), 0

        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen, device=self.device)
            epoch_loss = torch.zeros((), device=self.device)
            n_batches = 0
            for i in range(0, n, self.batch_size):
                x0 = X_comp[perm[i: i + self.batch_size]]
                rnd = torch.randn(x0.shape[0], generator=gen, device=self.device)
                sigma = (rnd * self.P_std + self.P_mean).exp()
                weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
                noise = torch.randn(x0.shape[0], x0.shape[1], generator=gen, device=self.device) \
                    * sigma.unsqueeze(1)
                d_yn = net(x0 + noise, sigma)
                loss = (weight.unsqueeze(1) * (d_yn - x0) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss = epoch_loss + loss.detach()
                n_batches += 1
            epoch_loss = float(epoch_loss) / max(1, n_batches)  # 每 epoch 一次出口级 D2H

            if epoch_loss < best_loss - 1e-6:
                best_loss, wait = epoch_loss, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                wait += 1
                if wait >= self.patience_epochs:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net

    # %%
    # ---------------- E-step: RePaint 式条件采样 ----------------
    def _sigma_schedule(self) -> torch.Tensor:
        idx = torch.arange(self.num_steps, dtype=torch.float32, device=self.device)
        t = (SIGMA_MAX ** (1 / RHO) + idx / (self.num_steps - 1)
             * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
        return torch.cat([t, torch.zeros_like(t[:1])])  # 末档 0

    def _sample_step(self, net, i: int, t_cur: torch.Tensor, t_next: torch.Tensor,
                     x: torch.Tensor) -> torch.Tensor:
        """官方 sample_step: churn + Euler + Heun 二阶修正"""
        gamma = min(S_CHURN / self.num_steps, float(np.sqrt(2) - 1))
        t_hat = t_cur + gamma * t_cur
        if gamma > 0:
            x = x + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * torch.randn_like(x)
        denoised = net(x, t_hat)
        d_cur = (x - denoised) / t_hat
        x_next = x + (t_next - t_hat) * d_cur
        if i < self.num_steps - 1:
            denoised2 = net(x_next, t_next)
            d_prime = (x_next - denoised2) / t_next
            x_next = x + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        return x_next

    def _impute_once(self, net, x: torch.Tensor, obs: torch.Tensor, gen) -> torch.Tensor:
        """官方 impute_mask (单次蒙特卡洛): 观测格取前向加噪值, 缺失格走反向采样,
        每个时间步内做 repaint_n 次 RePaint 重噪声回环 (最后一档无回环)"""
        n, d = x.shape
        t_steps = self._sigma_schedule()
        x_t = torch.randn(n, d, generator=gen, device=self.device) * t_steps[0]
        miss = 1.0 - obs  # 官方 mask: 1 = 缺失

        with torch.no_grad():
            for i in range(self.num_steps):
                t_cur, t_next = t_steps[i], t_steps[i + 1]
                if i < self.num_steps - 1:
                    for j in range(self.repaint_n):
                        x_known = x + torch.randn(n, d, generator=gen, device=self.device) * t_next
                        x_unknown = self._sample_step(net, i, t_cur, t_next, x_t)
                        x_prev = x_known * (1.0 - miss) + x_unknown * miss
                        if j == self.repaint_n - 1:
                            x_t = x_prev
                        else:
                            # RePaint 回环: 重新加噪回 t_cur
                            x_t = x_prev + torch.randn(n, d, generator=gen, device=self.device) \
                                * (t_cur.pow(2) - t_next.pow(2)).sqrt()
                else:
                    x_known = x + torch.randn(n, d, generator=gen, device=self.device) * t_next
                    x_unknown = self._sample_step(net, i, t_cur, t_next, x_t)
                    x_t = x_known * (1.0 - miss) + x_unknown * miss
        return x_t

    def _impute_mean(self, net, x: torch.Tensor, obs: torch.Tensor, gen) -> torch.Tensor:
        """蒙特卡洛均值 + 观测格锁定 (官方: rec_X·mask + X·(1-mask))"""
        acc = torch.zeros_like(x)
        with torch.no_grad():
            for _ in range(self.num_trials):
                acc = acc + self._impute_once(net, x, obs, gen)
        rec_mean = acc / float(self.num_trials)
        return rec_mean * obs + x * (1.0 - obs)

    # %%
    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        set_seed(self.seed)
        arr = X_nan.to_numpy(dtype="float64")
        obs_np = ~np.isnan(arr)
        Xs = self.scaler.fit_transform(arr)          # NaN 观测统计 (sklearn 约定)
        X_half = np.nan_to_num(Xs, nan=0.0) / 2.0    # 缺失=0(=均值), 官方 /2 缩放

        X_comp = torch.as_tensor(X_half, dtype=torch.float32, device=self.device)
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)

        # EM: M-step (全新网络) -> E-step (更新训练矩阵缺失格)
        for _ in range(self.em_rounds):
            net = self._train_denoiser(X_comp, gen)
            X_comp = self._impute_mean(net, X_comp, obs, gen)
            self.net_ = net  # 最后一轮 M-step 的网络用于 out-of-sample

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.net_ is not None
        arr = X_nan.to_numpy(dtype="float64")
        obs = torch.as_tensor(~np.isnan(arr), dtype=torch.float32, device=self.device)
        Xs = np.nan_to_num(self.scaler.transform(arr), nan=0.0) / 2.0
        x = torch.as_tensor(Xs, dtype=torch.float32, device=self.device)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + 1)
        rec = self._impute_mean(self.net_, x, obs, gen)   # out-of-sample: 单次 E-step
        return self.scaler.inverse_transform((rec * 2.0).cpu().numpy())
