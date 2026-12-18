# %%
"""
链式方程多重插补器 (MICEImputer: MICE_NB & MICE_RF / MissForest)
参考论文:
1. van Buuren & Groothuis-Oudshoorn, "mice: Multivariate Imputation by Chained Equations in R", JSS 2011.
2. Stekhoven & Bühlmann, "MissForest—non-parametric missing value imputation for mixed-type data", Bioinformatics 2012.

约定:
- estimator='NB' (或 get_imputer('MICE_NB')): 使用 BayesianRidge，默认开启 sample_posterior=True 支持多重后验采样生成不同视图
- estimator='ET' (或 get_imputer('MICE_RF')): 使用 GPU 版极端随机树 (src/imputers/gpu_trees.py 的
  TorchExtraTreesRegressor, 算法对齐 sklearn ExtraTreesRegressor), 在 GPU 上完成链式条件回归,
  无 CUDA 时自动回退 torch CPU
- estimator='RF': 使用标准 sklearn RandomForestRegressor (CPU, 即经典 MissForest)
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from .base import BaseImputer


# %%
class MICEImputer(BaseImputer):
    """基于 sklearn IterativeImputer 的链式方程插补器"""

    _NAME_MAP = {
        "NB": "MICE_NB",
        "BAYESIAN": "MICE_NB",
        "BAYESIANRIDGE": "MICE_NB",
        "ET": "MICE_RF",
        "EXTRATREES": "MICE_RF",
        "RF": "MissForest",
        "RANDOMFOREST": "MissForest",
        "FOREST": "MissForest",
    }

    def __init__(
        self,
        estimator: str = "NB",
        max_iter: int = 10,
        sample_posterior: Optional[bool] = None,
        n_estimators: int = 30,
        max_depth: Optional[int] = 10,
        imputation_order: str = "ascending",
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        est_key = estimator.upper()
        name = self._NAME_MAP.get(est_key, "MICE")
        super().__init__(name=name, seed=seed, **kwargs)
        self.estimator_type: str = est_key
        self.max_iter: int = max_iter
        self.sample_posterior: Optional[bool] = sample_posterior
        self.n_estimators: int = n_estimators
        self.max_depth: Optional[int] = max_depth
        self.imputation_order: str = imputation_order
        self.imputer_: Optional[IterativeImputer] = None

    def _build_estimator(self) -> tuple[Any, bool]:
        if self.estimator_type in ("NB", "BAYESIAN", "BAYESIANRIDGE"):
            use_post = True if self.sample_posterior is None else bool(self.sample_posterior)
            return BayesianRidge(), use_post
        elif self.estimator_type in ("ET", "EXTRATREES", "MICE_RF"):
            # GPU 版极端随机树 (算法对齐 sklearn ExtraTreesRegressor), 无 CUDA 时自动回退 torch CPU
            from .gpu_trees import TorchExtraTreesRegressor

            return (
                TorchExtraTreesRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    min_samples_leaf=2,
                    random_state=self.seed,
                ),
                False,
            )
        elif self.estimator_type in ("RF", "RANDOMFOREST", "FOREST", "MISSFOREST"):
            return (
                RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    min_samples_leaf=2,
                    random_state=self.seed,
                    n_jobs=-1,
                ),
                False,
            )
        else:
            raise ValueError(
                f"不支持的 MICE estimator 类型: {self.estimator_type}，可选 'NB', 'ET', 'RF'"
            )

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        arr = X_nan.to_numpy(dtype="float64")
        # 计算观测值上下界用于防止链式回归发散 (Squeeze / Post-clipping in MICE paper)
        col_min = np.nanmin(arr, axis=0)
        col_max = np.nanmax(arr, axis=0)
        col_min = np.where(np.isnan(col_min), -10.0, col_min)
        col_max = np.where(np.isnan(col_max), 10.0, col_max)
        # 放宽少许裕度避免数值边界截断过度，若某列为常数则留出 [-1, +1] 缓冲
        span = np.maximum(col_max - col_min, 1e-3)
        min_bound = col_min - 0.1 * span
        max_bound = col_max + 0.1 * span

        est, use_post = self._build_estimator()
        self.imputer_ = IterativeImputer(
            estimator=est,
            max_iter=self.max_iter,
            sample_posterior=use_post,
            imputation_order=self.imputation_order,
            min_value=min_bound,
            max_value=max_bound,
            random_state=self.seed,
            skip_complete=True,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            self.imputer_.fit(arr)

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        assert self.imputer_ is not None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            return self.imputer_.transform(X_nan.to_numpy(dtype="float64"))
