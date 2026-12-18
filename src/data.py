# %%
"""
数据集加载与缺失机制注入模块 (MCAR / MAR / MNAR)
支持 data/<NAME>/ 下的 10 个标准 UCI 基准数据集 (DropNaData.parquet / AllData.parquet + Metadata.json)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

# %%
UCI_DATASETS: List[str] = [
    "Adult",
    "Credit",
    "Bank",
    "Heart",
    "Australian",
    "Abalone",
    "Letter",
    "Breast",
    "Wine",
    "Spam",
]


# %%
def _resolve_dataset_paths(
    name: str,
    data_root: Optional[Union[str, Path]] = None,
    use_all: bool = False,
) -> Tuple[Path, Path]:
    """根据数据集名称解析 parquet 与 Metadata.json 路径"""
    if data_root is None:
        root = Path(__file__).resolve().parent.parent / "data"
    else:
        root = Path(data_root)

    target_dir = root / name
    parquet_name = "AllData.parquet" if use_all else "DropNaData.parquet"
    parquet_path = target_dir / parquet_name
    meta_path = target_dir / "Metadata.json"

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"未找到数据集文件: {parquet_path}，可用数据集: {UCI_DATASETS} (data_root={root})"
        )
    if not meta_path.exists():
        raise FileNotFoundError(f"未找到元数据文件: {meta_path}")

    return parquet_path, meta_path


def load_dataset(
    name: str,
    data_root: Optional[Union[str, Path]] = None,
    use_all: bool = False,
    return_target: bool = False,
    include_target_in_df: bool = False,
) -> Union[
    Tuple[pd.DataFrame, List[str], List[str], Dict[str, Any]],
    Tuple[pd.DataFrame, Optional[pd.Series], List[str], List[str], Dict[str, Any]],
]:
    """
    加载基准数据集与特征类型信息。

    参数:
        name: 数据集名称（如 'Adult', 'Credit', 'Bank', 'Heart', 'Wine' 等）
        data_root: 数据根目录，默认为 <repo_root>/data
        use_all: False 时读取 DropNaData.parquet（完整样本，用于可控缺失注入实验）；
                 True 时读取 AllData.parquet（包含原始天然缺失）
        return_target: 是否在返回值中单独返回目标列 y (pd.Series)
        include_target_in_df: 是否将目标列保留在特征 DataFrame X 中（默认 False，严格避免标签泄漏）

    返回:
        - 当 return_target=False (默认):
            (df, categorical_cols, numerical_cols, metadata)
        - 当 return_target=True:
            (df, y, categorical_cols, numerical_cols, metadata)
    """
    parquet_path, meta_path = _resolve_dataset_paths(name, data_root=data_root, use_all=use_all)
    df = pd.read_parquet(parquet_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta: Dict[str, Any] = json.load(f)

    target_info = meta.get("target")
    target_col = target_info.get("name") if isinstance(target_info, dict) else None

    y: Optional[pd.Series] = None
    if target_col and target_col in df.columns:
        y = df[target_col].copy()
        if not include_target_in_df:
            df = df.drop(columns=[target_col])

    # 解析类别列与数值列 (Metadata.json 由 fetch_datasets.py 生成, 必含 categorical/numerical 键)
    if "categorical" not in meta or "numerical" not in meta:
        raise ValueError(
            f"数据集 {name} 的 Metadata.json 缺少 categorical/numerical 键, "
            "请用 data/fetch_datasets.py 重新生成"
        )
    categorical_cols = [c for c in meta["categorical"] if c in df.columns]
    numerical_cols = [c for c in meta["numerical"] if c in df.columns]

    if return_target:
        return df, y, categorical_cols, numerical_cols, meta
    return df, categorical_cols, numerical_cols, meta


# %%
def _fit_intercept_for_ratio(logits: np.ndarray, target_ratio: float) -> float:
    """二分/标量优化求解截距 b，使得 mean(sigmoid(logits + b)) == target_ratio"""
    target_ratio = float(np.clip(target_ratio, 1e-4, 1.0 - 1e-4))

    def obj(b: float) -> float:
        return float((expit(logits + b).mean() - target_ratio) ** 2)

    res = minimize_scalar(obj, bounds=(-50.0, 50.0), method="bounded")
    return float(res.x)


def _standardize_matrix(arr: np.ndarray) -> np.ndarray:
    """对二维数组按列做标准化（自动用列均值填充 NaN），用于计算 MAR/MNAR 的 logistic 权重"""
    out = arr.astype("float64", copy=True)
    for j in range(out.shape[1]):
        col = out[:, j]
        mask = ~np.isnan(col)
        if mask.sum() == 0:
            out[:, j] = 0.0
            continue
        mean_v = col[mask].mean()
        std_v = col[mask].std()
        if std_v < 1e-8:
            std_v = 1.0
        col_filled = np.where(mask, col, mean_v)
        out[:, j] = (col_filled - mean_v) / std_v
    return out


def inject_missingness(
    df: pd.DataFrame,
    ratio: float = 0.2,
    mechanism: str = "MCAR",
    mode: str = "random",
    seed: int = 42,
    categorical_cols: Optional[List[str]] = None,
    numerical_cols: Optional[List[str]] = None,
    obs_fraction: float = 0.3,
    return_mask: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    在 DataFrame 上按指定的缺失机制 (MCAR / MAR / MNAR) 与缺失率注入缺失值 (NaN)。

    参数:
        df: 输入特征 DataFrame
        ratio: 目标缺失率 (0.0 ~ 1.0)
        mechanism: 缺失机制，支持 'MCAR', 'MAR', 'MNAR'（不区分大小写）
        mode: 当 mechanism='MCAR' 时的子模式：
              - 'random' / 'uniform': 全局或按列均匀随机缺失
              - 'row': 随机抽取 ratio 比例的行，将行内大部分特征置为缺失
              - 'col': 随机抽取部分列注入高缺失
        seed: 随机种子
        categorical_cols: 类别列名列表（可选）
        numerical_cols: 数值列名列表（可选）
        obs_fraction: 当 mechanism='MAR' 时，保持完全观测（用于驱动其余列缺失）的特征比例
        return_mask: 若为 True，同时返回 boolean mask_df（True 表示本次新注入的缺失位置）

    返回:
        masked_df 或 (masked_df, injected_mask_df)
    """
    data = df.copy()
    orig_na = data.isna()

    if ratio <= 0.0:
        empty_mask = pd.DataFrame(False, index=data.index, columns=data.columns)
        return (data, empty_mask) if return_mask else data

    rng = np.random.default_rng(seed)
    mech = mechanism.upper()

    if categorical_cols is not None or numerical_cols is not None:
        cats = [c for c in (categorical_cols or []) if c in data.columns]
        nums = [c for c in (numerical_cols or []) if c in data.columns]
        features = cats + [c for c in nums if c not in cats]
        if not features:
            features = list(data.columns)
    else:
        features = list(data.columns)

    n_rows = len(data)
    n_cols = len(features)

    if mech == "MCAR":
        m_mode = mode.lower()
        if m_mode in ("random", "uniform"):
            for col in features:
                valid_pos = np.where(~orig_na[col].to_numpy())[0]
                n_mask = int(round(len(valid_pos) * ratio))
                if n_mask > 0:
                    chosen = rng.choice(valid_pos, size=n_mask, replace=False)
                    data.iloc[chosen, data.columns.get_loc(col)] = np.nan
        elif m_mode == "row":
            # 行块缺失：随机选取行，使得总体缺失率约为 ratio（保留至少 1 列避免全空行无法编码）
            row_col_ratio = min(0.8, max(ratio, 0.5))
            n_mask_rows = min(n_rows, int(round(n_rows * ratio / row_col_ratio)))
            if n_mask_rows > 0:
                chosen_rows = rng.choice(n_rows, size=n_mask_rows, replace=False)
                n_drop_cols = max(1, min(n_cols - 1, int(round(n_cols * row_col_ratio))))
                for r in chosen_rows:
                    chosen_cols = rng.choice(features, size=n_drop_cols, replace=False)
                    for col in chosen_cols:
                        data.iloc[r, data.columns.get_loc(col)] = np.nan
        elif m_mode == "col":
            # 列偏置缺失：随机选取一半以上的列，在这些列中注入更高比例的缺失以达到目标总缺失率
            n_target_cols = max(1, int(round(n_cols * 0.5)))
            chosen_cols = rng.choice(features, size=n_target_cols, replace=False)
            col_ratio = min(0.95, ratio * (n_cols / n_target_cols))
            for col in chosen_cols:
                valid_pos = np.where(~orig_na[col].to_numpy())[0]
                n_mask = int(round(len(valid_pos) * col_ratio))
                if n_mask > 0:
                    chosen = rng.choice(valid_pos, size=n_mask, replace=False)
                    data.iloc[chosen, data.columns.get_loc(col)] = np.nan
        else:
            raise ValueError(f"未知的 MCAR mode: {mode}，支持 'random', 'row', 'col'")

    elif mech == "MAR":
        # Logistic MAR: 随机选取 obs_fraction 的列保持观测，用它们的线性组合通过 sigmoid 决定其余列的缺失概率
        arr = _standardize_matrix(data[features].apply(pd.to_numeric, errors="coerce").to_numpy())
        n_obs = max(1, min(n_cols - 1, int(round(n_cols * obs_fraction))))
        perm = rng.permutation(n_cols)
        obs_idx = perm[:n_obs]
        miss_idx = perm[n_obs:]

        # 为实现总体缺失率接近 ratio，在可缺失列上将目标缺失率放大为 ratio * (n_cols / len(miss_idx))
        effective_ratio = min(0.90, ratio * (n_cols / max(1, len(miss_idx))))
        X_obs = arr[:, obs_idx]

        for j in miss_idx:
            col = features[j]
            weights = rng.normal(0.0, 1.0, size=(n_obs,))
            logits = X_obs @ weights
            b = _fit_intercept_for_ratio(logits, effective_ratio)
            probs = expit(logits + b)
            bernoulli_mask = rng.random(n_rows) < probs
            valid_mask = ~orig_na[col].to_numpy()
            drop_pos = np.where(bernoulli_mask & valid_mask)[0]
            if len(drop_pos) > 0:
                data.iloc[drop_pos, data.columns.get_loc(col)] = np.nan

    elif mech == "MNAR":
        # Logistic Self-Masking MNAR: 每列的缺失概率直接取决于该列自身的取值（结合少量其它列扰动）
        arr = _standardize_matrix(data[features].apply(pd.to_numeric, errors="coerce").to_numpy())
        for j, col in enumerate(features):
            self_weight = rng.choice([-1.5, 1.5]) * rng.uniform(0.8, 1.2)
            logits = self_weight * arr[:, j]
            if n_cols > 1:
                other_w = rng.normal(0.0, 0.3 / np.sqrt(n_cols), size=(n_cols,))
                other_w[j] = 0.0
                logits = logits + arr @ other_w
            b = _fit_intercept_for_ratio(logits, ratio)
            probs = expit(logits + b)
            bernoulli_mask = rng.random(n_rows) < probs
            valid_mask = ~orig_na[col].to_numpy()
            drop_pos = np.where(bernoulli_mask & valid_mask)[0]
            if len(drop_pos) > 0:
                data.iloc[drop_pos, data.columns.get_loc(col)] = np.nan
    else:
        raise ValueError(f"未知的缺失机制: {mechanism}，支持 'MCAR', 'MAR', 'MNAR'")

    injected_mask = data.isna() & (~orig_na)
    if return_mask:
        return data, injected_mask
    return data
