# %%
"""
评估指标模块：
1. compute_metrics: 仅在 mask_df == True（被掩盖/待评估缺失位置）上计算数值列 NRMSE / MAE 与类别列 Accuracy / F1
2. evaluate_uncertainty: 评估预测不确定性与真实填补误差的相关性及选择性填补 (Risk-Coverage / Error-Retention)
3. evaluate_downstream: 评估填补后的数据在下游分类/回归任务上的预测效用 (Downstream Predictive Utility)
4. compute_distribution_metrics: 分布保真次级指标 —— 数值列归一化 Wasserstein-1 (WD) + 类别列
   Total Variation (TV), 仅在 mask_df == True 格上, 与 compute_metrics 同口径; 即 ReMasker
   (ICLR'24) / HyperImpute (ICML'22) 基准家族的 WD 指标; crps_gaussian / crps_from_samples
   为 CRPS 工具, 供带分布输出能力的填补器 (MICL 不确定性 / 扩散-流多采样基线) 单独调用
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wasserstein_distance
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score


# %%
def compute_metrics(
    true_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    categorical_cols: Optional[List[str]] = None,
    numerical_cols: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    在 mask_df == True 的缺失位置上计算填补精度指标。

    参数:
        true_df: 含有真实值的完整 DataFrame
        imputed_df: 填补后的 DataFrame
        mask_df: 布尔 DataFrame，True 表示需要评估的缺失位置 (与内部观测掩码 M=1 相反)
        categorical_cols: 类别列名列表
        numerical_cols: 数值列名列表

    返回:
        dict: 包含 'NRMSE', 'MAE', 'Accuracy', 'F1'（若某类型特征不存在或无缺失则为 np.nan）
    """
    cats = list(categorical_cols) if categorical_cols is not None else []
    nums = list(numerical_cols) if numerical_cols is not None else []
    if not cats and not nums:
        for col in true_df.columns:
            if true_df[col].dtype == object or isinstance(true_df[col].dtype, pd.CategoricalDtype):
                cats.append(col)
            else:
                nums.append(col)

    # 1. 数值特征指标: NRMSE (按列标准差归一化的 RMSE 均值) 与 MAE (按列标准差归一化或原始尺度均值)
    nrmse_list: List[float] = []
    mae_list: List[float] = []

    for col in nums:
        if col not in true_df.columns or col not in imputed_df.columns or col not in mask_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() == 0:
            continue

        y_true = pd.to_numeric(true_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        y_pred = pd.to_numeric(imputed_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]

        # 若填补结果仍残留极端 NaN，用该列预测均值或 0 兜底以便计算误差
        if np.isnan(y_pred).any():
            fill_v = float(np.nanmean(y_pred)) if not np.isnan(y_pred).all() else 0.0
            y_pred = np.nan_to_num(y_pred, nan=fill_v)

        diff = y_true - y_pred
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        std = float(np.std(y_true, ddof=0))
        if std < 1e-8:
            full_std = float(pd.to_numeric(true_df[col], errors="coerce").std(ddof=0))
            std = full_std if full_std >= 1e-8 else 1.0

        nrmse_list.append(rmse / std)
        mae_list.append(float(np.mean(np.abs(diff)) / std))

    # 2. 类别特征指标: Accuracy 与 Macro-F1
    acc_list: List[float] = []
    f1_list: List[float] = []

    for col in cats:
        if col not in true_df.columns or col not in imputed_df.columns or col not in mask_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() == 0:
            continue

        t_series = true_df[col].iloc[np.where(col_mask)[0]]
        p_series = imputed_df[col].iloc[np.where(col_mask)[0]]

        # 统一转为整数或干净的字符串标签进行比较，消除 1.0 vs 1 的浮点表示差异
        t_num = pd.to_numeric(t_series, errors="coerce")
        p_num = pd.to_numeric(p_series, errors="coerce")
        if t_num.notna().all() and p_num.notna().all():
            y_t = np.round(t_num.to_numpy(dtype="float64")).astype("int64")
            y_p = np.round(p_num.to_numpy(dtype="float64")).astype("int64")
        else:
            y_t = t_series.astype(str).str.strip().to_numpy()
            y_p = p_series.astype(str).str.strip().to_numpy()

        acc_list.append(float(accuracy_score(y_t, y_p)))
        f1_list.append(float(f1_score(y_t, y_p, average="macro", zero_division=0)))

    return {
        "NRMSE": float(np.mean(nrmse_list)) if nrmse_list else float("nan"),
        "MAE": float(np.mean(mae_list)) if mae_list else float("nan"),
        "Accuracy": float(np.mean(acc_list)) if acc_list else float("nan"),
        "F1": float(np.mean(f1_list)) if f1_list else float("nan"),
    }


# %%
def evaluate_uncertainty(
    true_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    uncertainty_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    categorical_cols: Optional[List[str]] = None,
    numerical_cols: Optional[List[str]] = None,
    retention_rates: Tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, float]:
    """
    评估不确定性校准质量 (Uncertainty Calibration & Selective Imputation)：
    - 计算缺失位置上预测不确定性与真实填补误差之间的 Spearman 秩相关系数
    - 计算不同保留率 (Retention Rate) 下剔除高不确定性单元格后的选择性填补指标
    """
    cats = list(categorical_cols) if categorical_cols is not None else []
    nums = list(numerical_cols) if numerical_cols is not None else []

    num_unc_all, num_err_all = [], []
    cat_unc_all, cat_err_all = [], []

    for col in nums:
        if col not in true_df.columns or col not in uncertainty_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() == 0:
            continue
        y_t = pd.to_numeric(true_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        y_p = pd.to_numeric(imputed_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        u = pd.to_numeric(uncertainty_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        std = float(np.std(y_t, ddof=0)) or 1.0
        err = np.abs(y_t - y_p) / std
        valid = ~np.isnan(u) & ~np.isnan(err)
        if valid.sum() > 0:
            num_unc_all.append(u[valid])
            num_err_all.append(err[valid])

    for col in cats:
        if col not in true_df.columns or col not in uncertainty_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() == 0:
            continue
        y_t = np.round(pd.to_numeric(true_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask])
        y_p = np.round(pd.to_numeric(imputed_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask])
        u = pd.to_numeric(uncertainty_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        err = (y_t != y_p).astype("float64")
        valid = ~np.isnan(u) & ~np.isnan(err)
        if valid.sum() > 0:
            cat_unc_all.append(u[valid])
            cat_err_all.append(err[valid])

    result: Dict[str, float] = {}

    if num_unc_all:
        u_arr = np.concatenate(num_unc_all)
        e_arr = np.concatenate(num_err_all)
        corr, _ = spearmanr(u_arr, e_arr)
        result["Num_Unc_Spearman"] = float(corr) if not np.isnan(corr) else 0.0
        order = np.argsort(u_arr)
        for r in retention_rates:
            k = max(1, int(round(len(u_arr) * r)))
            result[f"Num_MAE@{int(r*100)}"] = float(np.mean(e_arr[order[:k]]))

    if cat_unc_all:
        u_arr = np.concatenate(cat_unc_all)
        e_arr = np.concatenate(cat_err_all)
        corr, _ = spearmanr(u_arr, e_arr)
        result["Cat_Unc_Spearman"] = float(corr) if not np.isnan(corr) else 0.0
        order = np.argsort(u_arr)
        for r in retention_rates:
            k = max(1, int(round(len(u_arr) * r)))
            result[f"Cat_Acc@{int(r*100)}"] = float(1.0 - np.mean(e_arr[order[:k]]))

    return result


# %%
def evaluate_downstream(
    X_train_imp: pd.DataFrame,
    y_train: pd.Series,
    X_test_imp: pd.DataFrame,
    y_test: pd.Series,
    task: str = "binary",
    seed: int = 42,
    train_uncertainty: Optional[pd.DataFrame] = None,
    test_uncertainty: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """
    评估填补后的数据在下游预测任务（二分类 / 多分类 / 回归）上的表现。
    若同时传入 uncertainty_df，可验证不确定性特征对下游模型的增益。
    """
    X_tr = X_train_imp.apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    X_te = X_test_imp.apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()

    if train_uncertainty is not None and test_uncertainty is not None:
        u_tr = train_uncertainty.apply(pd.to_numeric, errors="coerce").fillna(0.0).add_suffix("_unc")
        u_te = test_uncertainty.apply(pd.to_numeric, errors="coerce").fillna(0.0).add_suffix("_unc")
        X_tr = pd.concat([X_tr, u_tr], axis=1)
        X_te = pd.concat([X_te, u_te], axis=1)

    task_lower = task.lower()
    if task_lower in ("binary", "multiclass"):
        y_tr = y_train.to_numpy(dtype="int64")
        y_te = y_test.to_numpy(dtype="int64")
        clf = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc = float(accuracy_score(y_te, preds))
        f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
        out = {"Downstream_Acc": acc, "Downstream_F1": f1}
        if task_lower == "binary" and len(np.unique(y_te)) == 2:
            proba = clf.predict_proba(X_te)[:, 1]
            out["Downstream_AUC"] = float(roc_auc_score(y_te, proba))
        return out
    else:
        y_tr = y_train.to_numpy(dtype="float64")
        y_te = y_test.to_numpy(dtype="float64")
        reg = ExtraTreesRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
        reg.fit(X_tr, y_tr)
        preds = reg.predict(X_te)
        std = float(np.std(y_te, ddof=0)) or 1.0
        nrmse = float(np.sqrt(np.mean((y_te - preds) ** 2)) / std)
        r2 = float(r2_score(y_te, preds))
        return {"Downstream_NRMSE": nrmse, "Downstream_R2": r2}


# %%
def compute_distribution_metrics(
    true_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    categorical_cols: Optional[List[str]] = None,
    numerical_cols: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    分布保真次级指标 (仅在 mask_df == True 的被掩盖格上, 与 compute_metrics 同口径):
    - WD: 每个数值列上, 填补值经验分布 vs 真值经验分布的 Wasserstein-1 距离,
      按真值列 std 归一 (与 NRMSE 同一归一化约定, 跨列可比), 对列取均值;
      即 ReMasker (ICLR'24) / HyperImpute (ICML'22) 基准中的 WD 指标;
    - TV: 每个类别列上, 填补值类别直方图 vs 真值类别直方图的 Total Variation
      (0~1, 越小越好), 对列取均值。

    返回: dict('WD', 'TV') (某类型特征不存在或无被掩盖格时为 np.nan)
    """
    cats = list(categorical_cols) if categorical_cols is not None else []
    nums = list(numerical_cols) if numerical_cols is not None else []
    if not cats and not nums:
        for col in true_df.columns:
            if true_df[col].dtype == object or isinstance(true_df[col].dtype, pd.CategoricalDtype):
                cats.append(col)
            else:
                nums.append(col)

    # 1. 数值列: 归一化 Wasserstein-1
    wd_list: List[float] = []
    for col in nums:
        if col not in true_df.columns or col not in imputed_df.columns or col not in mask_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() < 2:
            continue
        t = pd.to_numeric(true_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        p = pd.to_numeric(imputed_df[col], errors="coerce").to_numpy(dtype="float64")[col_mask]
        if np.isnan(p).any():
            fill_v = float(np.nanmean(p)) if not np.isnan(p).all() else 0.0
            p = np.nan_to_num(p, nan=fill_v)
        std = float(np.std(t, ddof=0))
        if std < 1e-8:
            full_std = float(pd.to_numeric(true_df[col], errors="coerce").std(ddof=0))
            std = full_std if full_std >= 1e-8 else 1.0
        wd_list.append(float(wasserstein_distance(t, p)) / std)

    # 2. 类别列: Total Variation
    tv_list: List[float] = []
    for col in cats:
        if col not in true_df.columns or col not in imputed_df.columns or col not in mask_df.columns:
            continue
        col_mask = mask_df[col].to_numpy(dtype=bool) & true_df[col].notna().to_numpy(dtype=bool)
        if col_mask.sum() == 0:
            continue
        t = true_df[col].iloc[np.where(col_mask)[0]].astype(str).value_counts(normalize=True)
        p = imputed_df[col].iloc[np.where(col_mask)[0]].astype(str).value_counts(normalize=True)
        idx = t.index.union(p.index)
        tv_list.append(float(
            0.5 * np.abs(t.reindex(idx, fill_value=0.0).to_numpy()
                         - p.reindex(idx, fill_value=0.0).to_numpy()).sum()))

    return {
        "WD": float(np.mean(wd_list)) if wd_list else float("nan"),
        "TV": float(np.mean(tv_list)) if tv_list else float("nan"),
    }


# %%
def crps_gaussian(y_true, mu, sigma) -> np.ndarray:
    """高斯预测分布 N(mu, sigma^2) 的 CRPS 闭式解 (逐格, vectorized):
    CRPS = sigma * [z(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)],  z = (y - mu) / sigma;
    sigma -> 0 时退化为 |y - mu| (即逐点预测的 CRPS)。"""
    y = np.asarray(y_true, dtype="float64")
    mu = np.asarray(mu, dtype="float64")
    sd = np.asarray(sigma, dtype="float64")
    sd = np.where(sd < 1e-12, 1e-12, sd)
    z = (y - mu) / sd
    return sd * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


# %%
def crps_from_samples(y_true, samples) -> np.ndarray:
    """经验 CRPS (逐格): samples 形状 (n_cells, S) 的多采样填补 (如扩散/流基线);
    CRPS = E|X - y| - 0.5 * E|X - X'|, 排序法向量化计算;
    S = 1 时退化为 |x - y| (逐点预测)。"""
    y = np.asarray(y_true, dtype="float64")
    s = np.asarray(samples, dtype="float64")
    n, S = s.shape
    term1 = np.mean(np.abs(s - y[:, None]), axis=1)
    ss = np.sort(s, axis=1)
    w = 2.0 * np.arange(1, S + 1) - S - 1.0  # (S,)
    pair = 2.0 * (ss * w).sum(axis=1) / float(S * S)  # E|X - X'|
    return term1 - 0.5 * pair
