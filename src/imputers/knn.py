# %%
"""
K-近邻填补器 (KNNImputer), 支持 GPU 加速后端
参考论文: Troyanskaya et al., "Missing value estimation methods for DNA microarrays", Bioinformatics 2001.

后端说明:
- backend='auto' (默认): 使用 PyTorch 实现, 自动跑在 CUDA (若可用) 或 CPU 上。
  语义逐行对齐 sklearn.impute.KNNImputer (sklearn/impute/_knn.py):
  * 距离 (nan_euclidean): d(x,y)^2 = (sum_{both-observed} (x_k-y_k)^2 / n_common) * D,
    n_common = 0 的点对距离记为 inf; 全矩阵由矩阵乘 + 广播得到, 无需 3D 张量
  * 逐列填补: 列 c 的 donors = 在该列上有观测值的拟合行 (与查询行其它缺失列无关,
    同一查询行在不同缺失列上可使用不同邻居集合); k_c = min(n_neighbors, |donors_c|)
  * weights='distance': 权重 1/d, NaN/inf 距离权重置 0; 若最近邻中存在零距离,
    则仅使用零距离邻居 (sklearn 的 inf 权重压制语义)
  * 对所有 donor 距离均不可用的接收行, 用拟合列的掩码均值兜底 (对齐 sklearn L343-346)
  * 已知实现差异: 当存在多于 k 个等距 (含零距离) 的并列邻居时, torch.topk 与 sklearn 的
    np.argpartition 选取的并列子集可能不同 (sklearn 自身对此亦无规范), 属未定义行为,
    不影响非并列场景的精确等价 (随机矩阵验证: 距离 diff ~1e-7, 填补值 diff ~1e-4)
- backend='sklearn': 回退到纯 CPU 的 sklearn.impute.KNNImputer
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..utils import get_device
from .base import BaseImputer


# %%
class KNNImputer(BaseImputer):
    """基于 (GPU 加速) nan_euclidean 距离的 K-近邻缺失值填补器"""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "distance",
        backend: str = "auto",
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="KNN", seed=seed, **kwargs)
        self.n_neighbors: int = n_neighbors
        self.weights: str = weights
        self.backend: str = backend
        self.device: Optional[str] = device
        self._sklearn_imp = None
        self._fit_X_t = None
        self._fit_obs_t = None
        self._donor_idx_t = None
        self._col_mean_t = None

    # %%
    # ---------------- sklearn 后端 (回退用) ----------------
    def _fit_sklearn(self, X_nan: pd.DataFrame) -> None:
        from sklearn.impute import KNNImputer as SklearnKNNImputer

        k = max(1, min(self.n_neighbors, len(X_nan)))
        self._sklearn_imp = SklearnKNNImputer(n_neighbors=k, weights=self.weights)
        self._sklearn_imp.fit(X_nan.to_numpy(dtype="float64"))

    def _transform_sklearn(self, X_nan: pd.DataFrame) -> np.ndarray:
        return self._sklearn_imp.transform(X_nan.to_numpy(dtype="float64"))

    # %%
    # ---------------- torch 后端 (GPU 加速) ----------------
    def _fit_torch(self, X_nan: pd.DataFrame) -> None:
        import torch

        dev = get_device(self.device)
        X = torch.as_tensor(X_nan.to_numpy(dtype="float32"), device=dev)
        obs = (~torch.isnan(X)).float()
        n_dim = X.shape[1]

        # 逐列 donor 索引 (在该列有观测的拟合行) 与列掩码均值 (全距离不可用时的兜底)
        donor_idx = [torch.where(obs[:, c] > 0.5)[0] for c in range(n_dim)]
        col_sum = (torch.nan_to_num(X) * obs).sum(dim=0)
        col_cnt = obs.sum(dim=0)
        col_mean = torch.where(col_cnt > 0, col_sum / col_cnt.clamp_min(1.0), torch.zeros_like(col_sum))

        # 全部准备完成后一次性提交, 避免半初始化状态
        self._fit_X_t = X
        self._fit_obs_t = obs
        self._donor_idx_t = donor_idx
        self._col_mean_t = col_mean

    def _transform_torch(self, X_nan: pd.DataFrame) -> np.ndarray:
        import torch

        X_fit, obs_fit = self._fit_X_t, self._fit_obs_t
        dev = X_fit.device
        n_fit, n_dim = X_fit.shape

        X_fit0 = torch.nan_to_num(X_fit)

        X = torch.as_tensor(X_nan.to_numpy(dtype="float32"), device=dev)
        obs_q = (~torch.isnan(X)).float()
        miss_rows = torch.where(obs_q.sum(dim=1) < n_dim)[0]
        out = X.clone()
        if len(miss_rows) == 0:
            return out.cpu().numpy().astype("float64")

        k = max(1, min(self.n_neighbors, n_fit))
        inf_const = torch.full((), float("inf"), device=dev)
        # 自适应分块: 控制距离矩阵 (chunk x n_fit) 显存约 256 MB
        chunk = max(1, int(256e6 / (n_fit * 4)))

        for start in range(0, len(miss_rows), chunk):
            rows = miss_rows[start : start + chunk]
            oq = obs_q[rows]
            Xq0 = torch.nan_to_num(X[rows])

            # 与全部拟合行的 nan_euclidean^2 距离矩阵 (chunk x N)
            # pair_sq = sum_k obs_i*obs_j*(x_i_k - x_j_k)^2 = C1 + C2 - 2*cross (严格双边观测和,
            # 对齐 sklearn 实现: 零填充欧氏距离再减去单边缺失维度的平方贡献)
            C1 = (Xq0 * Xq0 * oq) @ obs_fit.T  # sum_k obs_i*obs_j*x_i^2
            C2 = oq @ (X_fit0 * X_fit0 * obs_fit).T  # sum_k obs_i*obs_j*x_j^2
            cross = (Xq0 * oq) @ (X_fit0 * obs_fit).T  # sum_k obs_i*obs_j*x_i*x_j
            pair_sq = (C1 + C2 - 2.0 * cross).clamp_min(0.0)
            n_common = oq @ obs_fit.T  # (Q, N)
            dist2 = pair_sq * (float(n_dim) / n_common.clamp_min(1.0))
            dist2 = torch.where(n_common > 0, dist2, inf_const.expand_as(dist2))

            # 逐缺失列填补 (donors 按列定义, 与 sklearn 一致)
            for c in range(n_dim):
                donors = self._donor_idx_t[c]
                if len(donors) == 0:
                    # 拟合集该列完全缺失 (sklearn 会整列丢弃); 保持 NaN 交给 BaseImputer 兜底
                    continue
                rec_local = torch.where(oq[:, c] < 0.5)[0]
                if len(rec_local) == 0:
                    continue

                d_c = dist2[rec_local][:, donors]  # (R, |donors|)
                k_c = min(k, len(donors))
                d_top, idx_top = torch.topk(d_c, k_c, largest=False, sorted=True)
                d = d_top.clamp_min(0.0).sqrt()

                if self.weights == "distance":
                    zero = d == 0.0
                    w = torch.where(torch.isfinite(d), 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                    # 存在零距离邻居 -> 仅使用零距离邻居 (sklearn 的 inf 权重压制语义, 向量化实现)
                    has_zero = zero.any(dim=1, keepdim=True)
                    w = torch.where(has_zero, zero.to(w.dtype), w)
                else:
                    w = torch.where(torch.isfinite(d), torch.ones_like(d), torch.zeros_like(d))

                sum_w = w.sum(dim=1)
                no_valid = sum_w <= 0
                nb_vals = X_fit[donors[idx_top], c]  # (R, k_c)
                agg = (nb_vals * w).sum(dim=1) / sum_w.clamp_min(1e-12)
                # 全部 donor 距离不可用 -> 拟合列掩码均值兜底 (对齐 sklearn L343-346)
                out[rows[rec_local], c] = torch.where(no_valid, self._col_mean_t[c], agg)

        return out.cpu().numpy().astype("float64")

    # %%
    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        if self.backend in ("auto", "torch"):
            try:
                self._fit_torch(X_nan)
                return
            except Exception:
                pass  # torch 不可用时回退 sklearn
        self._fit_sklearn(X_nan)

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        if self._fit_X_t is not None:
            return self._transform_torch(X_nan)
        return self._transform_sklearn(X_nan)
