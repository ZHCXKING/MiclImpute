# %%
"""
单变量统计基线填补器 (Simple Imputers):
- MedianImputer: 数值列用中位数，类别列用众数（或全局中位数）
- ModeImputer: 按列使用最高频值（众数）填补
- ZeroImputer: 缺失值填 0（对于编码在 1..V 的类别列，填众数或最小合法编码 1 以保证 decode 后非空）
- MeanImputer: 按列均值填补
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .base import BaseImputer


# %%
class MedianImputer(BaseImputer):
    """中位数填补器"""

    def __init__(self, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(name="Median", seed=seed, **kwargs)
        self.fill_values_: Dict[str, float] = {}

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        self.fill_values_.clear()
        for col in X_nan.columns:
            valid = X_nan[col].dropna()
            if len(valid) == 0:
                self.fill_values_[col] = 1.0 if col in self.encoded_cat_cols_ else 0.0
            elif col in self.encoded_cat_cols_:
                # 对于类别编码列，中位数四舍五入或取众数更稳健
                self.fill_values_[col] = float(np.round(valid.median()))
            else:
                self.fill_values_[col] = float(valid.median())

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        out = X_nan.copy()
        for col in out.columns:
            out[col] = out[col].fillna(self.fill_values_.get(col, 0.0))
        return out.to_numpy(dtype="float64")


# %%
class ModeImputer(BaseImputer):
    """众数（最高频值）填补器"""

    def __init__(self, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(name="Mode", seed=seed, **kwargs)
        self.fill_values_: Dict[str, float] = {}

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        self.fill_values_.clear()
        for col in X_nan.columns:
            valid = X_nan[col].dropna()
            if len(valid) == 0:
                self.fill_values_[col] = 1.0 if col in self.encoded_cat_cols_ else 0.0
            else:
                modes = valid.mode()
                self.fill_values_[col] = float(modes.iloc[0]) if len(modes) > 0 else float(valid.median())

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        out = X_nan.copy()
        for col in out.columns:
            out[col] = out[col].fillna(self.fill_values_.get(col, 0.0))
        return out.to_numpy(dtype="float64")


# %%
class MeanImputer(BaseImputer):
    """均值填补器"""

    def __init__(self, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(name="Mean", seed=seed, **kwargs)
        self.fill_values_: Dict[str, float] = {}

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        self.fill_values_.clear()
        for col in X_nan.columns:
            valid = X_nan[col].dropna()
            if len(valid) == 0:
                self.fill_values_[col] = 1.0 if col in self.encoded_cat_cols_ else 0.0
            elif col in self.encoded_cat_cols_:
                self.fill_values_[col] = float(valid.mode().iloc[0])
            else:
                self.fill_values_[col] = float(valid.mean())

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        out = X_nan.copy()
        for col in out.columns:
            out[col] = out[col].fillna(self.fill_values_.get(col, 0.0))
        return out.to_numpy(dtype="float64")


# %%
class ZeroImputer(BaseImputer):
    """
    零值填补器：
    - 数值列填 0.0（在 Z-score 标准化空间中对应均值 0）
    - 编码后的类别列（1..V）填 1（第一个有效类别编码，确保 decode 后不退化为 NaN）
    """

    def __init__(self, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(name="Zero", seed=seed, **kwargs)
        self.fill_values_: Dict[str, float] = {}

    def _fit(self, X_nan: pd.DataFrame, **fit_kwargs: Any) -> None:
        self.fill_values_.clear()
        for col in X_nan.columns:
            self.fill_values_[col] = 1.0 if col in self.encoded_cat_cols_ else 0.0

    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        out = X_nan.copy()
        for col in out.columns:
            out[col] = out[col].fillna(self.fill_values_.get(col, 0.0))
        return out.to_numpy(dtype="float64")
