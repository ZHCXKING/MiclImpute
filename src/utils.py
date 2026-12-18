# %%
"""
工具模块：随机种子、设备管理以及表格特征编码器 (TabularCoder)
- 类别特征：NaN -> 0，观测类别 -> 1..V (vocab_size = len(unique) + 1)
- 数值特征：基于观测值的 Z-score 标准化 (保留 NaN)
"""
from __future__ import annotations

import os
import random
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch


# %%
def set_seed(seed: int = 42) -> None:
    """设置全局随机种子以保证可复现性"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> torch.device:
    """获取 PyTorch 计算设备"""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %%
class TabularCoder:
    """
    类型感知的表格数据编码器与解码器：
    - 类别列 (categorical_cols)：
        * fit 时收集所有非空唯一值并排序，映射为 1..V 的整数编码
        * 缺失值 (NaN) 在 encode 时映射为 0
        * vocab_sizes[col] = V + 1 (0 为缺失/未知 token，1..V 为有效类别)
        * decode 时将编码四舍五入并裁剪到 [1, V]，还原为原始类别值（若输入 <= 0 或为 NaN 则还原为 np.nan）
    - 数值列 (numerical_cols)：
        * fit 时仅在非空观测值上计算均值 mean 与标准差 std (std 为 0 时回退为 1.0)
        * encode 时执行 (x - mean) / std，保留 NaN
        * decode 时执行 x * std + mean
    """

    def __init__(
        self,
        categorical_cols: Optional[List[str]] = None,
        numerical_cols: Optional[List[str]] = None,
    ) -> None:
        self.categorical_cols: List[str] = list(categorical_cols) if categorical_cols is not None else []
        self.numerical_cols: List[str] = list(numerical_cols) if numerical_cols is not None else []

        self.cat_to_code: Dict[str, Dict[object, int]] = {}
        self.code_to_cat: Dict[str, Dict[int, object]] = {}
        self.cat_dtypes: Dict[str, object] = {}
        self.vocab_sizes: Dict[str, int] = {}

        self.num_means: Dict[str, float] = {}
        self.num_stds: Dict[str, float] = {}
        self.is_fitted: bool = False

    def _infer_columns(self, df: pd.DataFrame) -> None:
        """当未显式传入特征列表时，根据 DataFrame dtype 自动推断"""
        if not self.categorical_cols and not self.numerical_cols:
            for col in df.columns:
                s = df[col]
                if (
                    s.dtype == object
                    or isinstance(s.dtype, pd.CategoricalDtype)
                    or str(s.dtype) in ("string", "boolean", "bool")
                ):
                    self.categorical_cols.append(col)
                else:
                    self.numerical_cols.append(col)

    def fit(self, df: pd.DataFrame) -> "TabularCoder":
        """在训练集上拟合类别词表与数值列均值/标准差"""
        self._infer_columns(df)
        self.cat_to_code.clear()
        self.code_to_cat.clear()
        self.cat_dtypes.clear()
        self.vocab_sizes.clear()
        self.num_means.clear()
        self.num_stds.clear()

        for col in self.categorical_cols:
            if col not in df.columns:
                continue
            s = df[col]
            self.cat_dtypes[col] = s.dtype
            valid_vals = s.dropna().unique()
            try:
                sorted_vals = sorted(valid_vals.tolist())
            except TypeError:
                sorted_vals = sorted(valid_vals.tolist(), key=lambda x: str(x))

            c2i: Dict[object, int] = {}
            i2c: Dict[int, object] = {}
            for idx, val in enumerate(sorted_vals, start=1):
                c2i[val] = idx
                i2c[idx] = val

            self.cat_to_code[col] = c2i
            self.code_to_cat[col] = i2c
            self.vocab_sizes[col] = len(c2i) + 1  # 0 预留给 NaN / Missing

        for col in self.numerical_cols:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce")
            valid = s.dropna()
            if len(valid) == 0:
                mean_val, std_val = 0.0, 1.0
            else:
                mean_val = float(valid.mean())
                std_val = float(valid.std(ddof=0))
                if not np.isfinite(std_val) or std_val < 1e-8:
                    std_val = 1.0
            self.num_means[col] = mean_val
            self.num_stds[col] = std_val

        self.is_fitted = True
        return self

    def encode(
        self,
        df: pd.DataFrame,
        extend: bool = False,
    ) -> pd.DataFrame:
        """
        将原始 DataFrame 编码为数值化 DataFrame：
        - 类别列 NaN -> 0 (int64 编码, 0 为缺失/未知 token)
        - extend=True 时，验证/测试集中新出现的类别值会动态分配新编码 V+1..；
          extend=False 时，未见过类别按缺失处理（0）。
        """
        if not self.is_fitted:
            raise RuntimeError("TabularCoder 尚未调用 fit()。")

        out = df.copy()

        for col in self.categorical_cols:
            if col not in out.columns:
                continue
            s = out[col]
            c2i = self.cat_to_code[col]
            i2c = self.code_to_cat[col]

            if extend:
                valid_vals = s.dropna().unique()
                for val in valid_vals:
                    if val not in c2i:
                        new_code = len(c2i) + 1
                        c2i[val] = new_code
                        i2c[new_code] = val
                self.vocab_sizes[col] = len(c2i) + 1

            mapped = s.map(c2i)
            out[col] = mapped.fillna(0).astype("int64")

        for col in self.numerical_cols:
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce").astype("float64")
            mean_val = self.num_means[col]
            std_val = self.num_stds[col]
            out[col] = (s - mean_val) / std_val

        return out

    def decode(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        将编码后的 DataFrame 反标准化/反编码回原始特征空间：
        - 数值列：x * std + mean
        - 类别列：若观测存在连续浮点预测（如 MICE/KNN/GAIN 对 1..V 的回归值），
          先四舍五入并 clip 到 [1, V] 再映射回原始类别；但对于原本为 0 或 NaN 的位置还原为 np.nan。
        """
        if not self.is_fitted:
            raise RuntimeError("TabularCoder 尚未调用 fit()。")

        out = df.copy()

        for col in self.categorical_cols:
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce")
            i2c = self.code_to_cat[col]
            max_code = len(i2c)

            if max_code == 0:
                out[col] = np.nan
                continue

            # 0 或 NaN 视为缺失；其余浮点预测值四舍五入后裁剪到合法类别范围 [1, max_code]
            is_missing = s.isna() | (np.round(s) <= 0)
            rounded = np.clip(np.round(s.fillna(0)), 1, max_code).astype(int)
            decoded = pd.Series(rounded, index=out.index).map(i2c)
            decoded = decoded.where(~is_missing, np.nan)

            orig_dtype = self.cat_dtypes.get(col)
            if orig_dtype is not None and pd.api.types.is_float_dtype(orig_dtype):
                out[col] = decoded.astype("float64")
            else:
                out[col] = decoded

        for col in self.numerical_cols:
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce").astype("float64")
            out[col] = s * self.num_stds[col] + self.num_means[col]

        return out
