# %%
"""
多视图填补视图生成器 (ViewGenerator)
为 MICLImputer 构造 K 个"同一缺失矩阵的不同完整化假设" (先验视图), 并量化视图间分歧:

- view_type='mice': 同一 MICE_NB (贝叶斯岭后验采样) 换 K 个种子 -> K 个链式方程后验完整化 (Rubin 多重插补语义)
- view_type='hetero': 从 HETERO_METHODS = ['MICE_NB', 'MICE_RF', 'KNN', 'Median', 'GAIN', 'MIWAE'] 取前 K 个
  异构填补器 (K <= 6; K=4 起含无条件 Median 保险视图 —— 自掩蔽 MNAR 退化注入下,
  条件均值视图集体有偏时它是最稳的锚点), 深度方法默认用轻量 epoch
- view_type='bootstrap': K 个同型填补器分别在 K 个行级自助重采样上拟合, 再完整化原矩阵 (模型多样性)
- view_type='cutmix': 2 个基础完整化按行随机混合 -> K 个行级假设组合
- view_type='noise': 单一基础完整化对缺失数值格加状态相关高斯扰动 -> K 个噪声视图

分歧矩阵 (disagreement): 仅在缺失格上计算 —— 数值列 = 跨视图标准差 (编码空间),
类别列 = 跨视图经验分布的熵; 观测格恒为 0。所有视图的观测格与输入严格一致 (由 BaseImputer 保证)。
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .imputers import get_imputer

HETERO_METHODS: List[str] = ["MICE_NB", "MICE_RF", "KNN", "Median", "GAIN", "MIWAE"]
_DEEP_METHODS = {"GAIN", "MIWAE"}
VIEW_TYPES = ("mice", "hetero", "bootstrap", "cutmix", "noise")


# %%
class ViewGenerator:
    """缺失矩阵的多视图完整化与分歧度量"""

    def __init__(
        self,
        view_type: str = "mice",
        K: int = 3,
        seed: int = 42,
        deep_epochs: int = 50,
        noise_scale: float = 0.5,
        **kwargs,
    ) -> None:
        vt = view_type.strip().lower()
        if vt not in VIEW_TYPES:
            raise ValueError(f"未知 view_type: {view_type}，支持 {VIEW_TYPES}")
        if vt == "hetero" and K > len(HETERO_METHODS):
            raise ValueError(f"hetero 视图最多支持 K={len(HETERO_METHODS)}")
        self.view_type: str = vt
        self.K: int = max(1, int(K))
        self.seed: int = seed
        self.deep_epochs: int = deep_epochs
        self.noise_scale: float = noise_scale
        self.imputers_: List = []  # 拟合好的基础填补器 (供 transform_views 复用)

    # %%
    def _imputer_kwargs(self, method: str) -> dict:
        if method in _DEEP_METHODS and self.deep_epochs:
            return {"epochs": self.deep_epochs}
        return {}

    def _make_imputers(self) -> List:
        """按 view_type 构造未拟合的基础填补器"""
        if self.view_type == "hetero":
            return [
                get_imputer(m, seed=self.seed, **self._imputer_kwargs(m))
                for m in HETERO_METHODS[: self.K]
            ]
        if self.view_type == "cutmix":
            return [get_imputer("MICE_NB", seed=self.seed + v) for v in range(2)]
        # mice / bootstrap / noise: K 个 MICE_NB (后验采样种子不同)
        return [get_imputer("MICE_NB", seed=self.seed + v) for v in range(self.K)]

    def _complete(self, X_enc: pd.DataFrame, fit: bool) -> List[pd.DataFrame]:
        """拟合 (或复用) 基础填补器并完整化 X_enc, 返回 K 个视图"""
        rng = np.random.default_rng(self.seed)
        n = len(X_enc)
        base_views: List[pd.DataFrame] = []
        for imp in self.imputers_:
            if fit:
                if self.view_type == "bootstrap":
                    boot_idx = rng.choice(n, size=n, replace=True)
                    imp.fit(X_enc.iloc[boot_idx].reset_index(drop=True))
                else:
                    imp.fit(X_enc)
            base_views.append(imp.transform(X_enc))

        if self.view_type == "cutmix":
            a, b = base_views[0].to_numpy(), base_views[1].to_numpy()
            views = []
            for _ in range(self.K):
                pick = rng.random(n) < 0.5
                mix = a.copy()
                mix[pick] = b[pick]
                views.append(pd.DataFrame(mix, index=X_enc.index, columns=X_enc.columns))
            return views
        if self.view_type == "noise":
            base = base_views[0]
            views = []
            for v in range(self.K):
                views.append(base.copy())
            return self._add_noise(views, X_enc, rng)
        return base_views[: self.K] if self.view_type == "mice" else base_views

    def _add_noise(
        self, views: List[pd.DataFrame], X_enc: pd.DataFrame, rng
    ) -> List[pd.DataFrame]:
        """状态相关扰动: 仅对缺失数值格加噪 (观测格与类别编码不动)"""
        num_cols = [c for c in X_enc.columns if X_enc[c].dtype != object and str(X_enc[c].dtype) != "int64"]
        for v, view in enumerate(views):
            noise = rng.normal(0.0, self.noise_scale, size=(len(view), len(num_cols)))
            add = pd.DataFrame(noise, index=view.index, columns=num_cols)
            for col in num_cols:
                miss = X_enc[col].isna().to_numpy()
                view.loc[miss.nonzero()[0], col] = view.loc[miss.nonzero()[0], col] + add.loc[miss.nonzero()[0], col]
        return views

    # %%
    @staticmethod
    def _disagreement(
        views: List[pd.DataFrame],
        X_enc: pd.DataFrame,
        categorical_cols: Optional[List[str]],
        numerical_cols: Optional[List[str]],
    ) -> pd.DataFrame:
        """单元格级先验分歧: 数值列 = 跨视图 std, 类别列 = 跨视图经验分布熵, 观测格 = 0"""
        cats = set(categorical_cols or [])
        arr = np.stack([v.to_numpy(dtype=np.float64) for v in views])  # (K, n, D)
        n, n_cols = arr.shape[1], arr.shape[2]
        U = np.zeros((n, n_cols))

        for pos, col in enumerate(X_enc.columns):
            s = X_enc[col]
            if col in cats:
                miss = (s.to_numpy() < 1) if str(s.dtype) == "int64" else s.isna().to_numpy()
            else:
                miss = s.isna().to_numpy()
            if not miss.any():
                continue
            codes = arr[:, :, pos]
            if col in cats:
                uniq = np.unique(codes[:, miss])
                p = (codes[:, miss, None] == uniq[None, None, :]).astype(float).mean(axis=0)
                ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)
                U[miss, pos] = ent
            else:
                U[miss, pos] = codes[:, miss].std(axis=0, ddof=0)
        return pd.DataFrame(U, index=X_enc.index, columns=list(X_enc.columns))

    def generate(
        self,
        X_enc: pd.DataFrame,
        categorical_cols: Optional[List[str]] = None,
        numerical_cols: Optional[List[str]] = None,
    ) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """在编码空间缺失矩阵上拟合基础填补器, 返回 (K 个视图, 分歧矩阵)"""
        self.imputers_ = self._make_imputers()
        views = self._complete(X_enc, fit=True)
        return views, self._disagreement(views, X_enc, categorical_cols, numerical_cols)

    def transform_views(
        self,
        X_enc: pd.DataFrame,
        categorical_cols: Optional[List[str]] = None,
        numerical_cols: Optional[List[str]] = None,
    ) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """复用已拟合的基础填补器, 对新矩阵生成 (K 个视图, 分歧矩阵)"""
        if not self.imputers_:
            raise RuntimeError("ViewGenerator 尚未调用 generate() 拟合基础填补器。")
        views = self._complete(X_enc, fit=False)
        return views, self._disagreement(views, X_enc, categorical_cols, numerical_cols)
