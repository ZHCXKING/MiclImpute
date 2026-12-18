# %%
"""
填补器统一基类 (BaseImputer)
- 自动感知 TabularCoder 编码后的缺失状态：
  * 数值列中的 np.nan 视为缺失
  * 编码后的整数类别列（dtype 为整数且取值 >= 0）中，值 == 0 或 np.nan 视为缺失（遵循 TabularCoder 0=NaN, 1..V=有效类别的约定）
- 在 transform 时确保原始观测值绝不被篡改，且对类别列的预测自动四舍五入并裁剪到合法区间 [1, V]
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


# %%
class BaseImputer(ABC):
    """所有填补模型的抽象基类"""

    def __init__(self, name: str = "BaseImputer", seed: int = 42, **kwargs: Any) -> None:
        self.name: str = name
        self.seed: int = seed
        self.kwargs: Dict[str, Any] = dict(kwargs)
        self.columns_: List[str] = []
        self.encoded_cat_cols_: List[str] = []
        self.cat_bounds_: Dict[str, Tuple[int, int]] = {}
        self.col_fallback_: Dict[str, float] = {}
        self.is_fitted_: bool = False

    def _detect_and_prepare(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        将输入的 DataFrame 转换为全部用 np.nan 标记缺失的 float64 DataFrame：
        - 若某列在 fit 时是整数 dtype（或传入了 categorical_cols），且包含 >=0 的编码值（0 代表 TabularCoder 的缺失 token），
          则将该列中的 0 统一替换为 np.nan，并记录其有效类别上下界 [1, max_code]。
        """
        df = X.copy()
        if fit:
            self.columns_ = list(df.columns)
            self.encoded_cat_cols_.clear()
            self.cat_bounds_.clear()
            self.col_fallback_.clear()

            explicit_cats = set(self.kwargs.get("categorical_cols") or [])
            for col in self.columns_:
                s = df[col]
                is_enc_cat = (
                    col in explicit_cats
                    or pd.api.types.is_integer_dtype(s.dtype)
                )
                s_num = pd.to_numeric(s, errors="coerce").astype("float64")
                if is_enc_cat:
                    self.encoded_cat_cols_.append(col)
                    s_num = s_num.where(s_num > 0, np.nan)
                    valid = s_num.dropna()
                    if len(valid) > 0:
                        min_c = max(1, int(np.min(valid)))
                        max_c = max(1, int(np.max(valid)))
                        mode_v = float(valid.mode().iloc[0])
                    else:
                        min_c, max_c, mode_v = 1, 1, 1.0
                    self.cat_bounds_[col] = (min_c, max_c)
                    self.col_fallback_[col] = mode_v
                else:
                    valid = s_num.dropna()
                    self.col_fallback_[col] = float(valid.median()) if len(valid) > 0 else 0.0
                df[col] = s_num
        else:
            for col in self.columns_:
                if col not in df.columns:
                    continue
                s_num = pd.to_numeric(df[col], errors="coerce").astype("float64")
                if col in self.encoded_cat_cols_:
                    s_num = s_num.where(s_num > 0, np.nan)
                df[col] = s_num
        return df

    def _finalize_output(self, X_orig: pd.DataFrame, X_nan: pd.DataFrame, imputed_arr: np.ndarray) -> pd.DataFrame:
        """
        将底层模型输出的 numpy 矩阵包装回 DataFrame：
        - 严格保留原本已观测到的值
        - 处理可能残留的 NaN/Inf
        - 对整数编码的类别列四舍五入并裁剪到 [1, max_code]
        """
        out = pd.DataFrame(imputed_arr, index=X_orig.index, columns=self.columns_, dtype="float64")
        for col in self.columns_:
            fallback = self.col_fallback_.get(col, 0.0)
            s_out = out[col].replace([np.inf, -np.inf], np.nan).fillna(fallback)
            obs_mask = X_nan[col].notna()
            s_out = s_out.where(~obs_mask, X_nan[col])

            if col in self.encoded_cat_cols_:
                min_c, max_c = self.cat_bounds_.get(col, (1, 1))
                s_out = np.clip(np.round(s_out), min_c, max_c)
                if pd.api.types.is_integer_dtype(X_orig[col].dtype):
                    out[col] = s_out.astype("int64")
                else:
                    out[col] = s_out.astype("float64")
            else:
                out[col] = s_out.astype("float64")
        return out

    @abstractmethod
    def _fit(self, X_nan: pd.DataFrame) -> None:
        """子类实现：在缺失统一为 np.nan 的 float64 DataFrame 上拟合"""

    @abstractmethod
    def _transform(self, X_nan: pd.DataFrame) -> np.ndarray:
        """子类实现：对缺失统一为 np.nan 的 float64 DataFrame 进行填补并返回二维 numpy 数组"""

    def fit(self, X: pd.DataFrame, y: Any = None, **fit_kwargs: Any) -> "BaseImputer":
        """拟合填补模型"""
        X_nan = self._detect_and_prepare(X, fit=True)
        self._fit(X_nan, **fit_kwargs)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """对输入 DataFrame 进行缺失值填补"""
        if not self.is_fitted_:
            raise RuntimeError(f"{self.name} 尚未调用 fit()。")
        X_nan = self._detect_and_prepare(X, fit=False)
        imputed_arr = self._transform(X_nan)
        return self._finalize_output(X, X_nan, imputed_arr)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_kwargs: Any) -> pd.DataFrame:
        """拟合并填补"""
        return self.fit(X, y=y, **fit_kwargs).transform(X)
