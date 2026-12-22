# %%
"""
基线填补模型性能基准实验 (Baseline Benchmark)

实验设计:
- 对每个 UCI 数据集: 70/30 随机划分 train/test, 在两侧分别注入缺失 (MCAR / MAR / MNAR)
- 在 masked train 上拟合 TabularCoder 与各填补器, 对 masked test 填补,
  仅在被注入缺失的单元格 (eval_mask == True) 上评估
- 评估指标: 数值列 NRMSE / MAE, 类别列 Accuracy / Macro-F1 (src.metrics.compute_metrics)
- 结果逐条追加落盘 experiments/results/baselines_raw.csv, 支持断点续跑:
  重复执行时自动跳过已完成 (status == ok) 的 (dataset, mechanism, ratio, seed, method) 组合
- MICL (主模型) 走原始空间分支: 不经 TabularCoder, 直接 fit/transform 原始 masked DataFrame,
  额外记录跨视图不确定性校准列 (unc_spearman_num / unc_spearman_cat)

常用命令 (必须在仓库根目录执行):
    # 1. 冒烟验证 (Heart 单数据集, 极小 epoch, 约 1 分钟)
    uv run python experiments/run_baselines.py --smoke
    # 2. 快速基准 (全部 10 数据集; 大数据集自动子采样到 4000 行; 深度基线 40 epoch)
    uv run python experiments/run_baselines.py --quick --seeds 0
    # 3. 全量正式网格 (无参数直接运行即为正式配置: 14 方法 x 10 数据集 x MCAR/MAR/MNAR
    #    x 缺失率 0.1/0.2/0.3/0.4/0.5 x 种子 0-4, 共 10500 行; 深度基线使用各自默认 epoch;
    #    PyCharm 中对本文件直接 Run 等价于此)
    uv run python experiments/run_baselines.py
    # 4. 只跑部分方法 / 数据集 / 机制
    uv run python experiments/run_baselines.py --datasets Heart Credit Wine --methods KNN MICE_NB ReMasker
    uv run python experiments/run_baselines.py --mechanisms MCAR MNAR
    # 5. 只跑主模型 MICL (10 数据集 x 3 机制, 基线 300 条已完成自动跳过)
    uv run python experiments/run_baselines.py --methods MICL
    # 6. 查看汇总排名 (基于已有结果文件, 不跑新实验)
    uv run python experiments/run_baselines.py --summary-only
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# 保证无论从哪个 cwd 执行, src 包都可导入
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import (
    BASELINES,
    UCI_DATASETS,
    TabularCoder,
    compute_distribution_metrics,
    compute_metrics,
    evaluate_uncertainty,
    get_imputer,
    inject_missingness,
    load_dataset,
    set_seed,
)

# %%
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_CSV = RESULTS_DIR / "baselines_raw.csv"
QUICK_MAX_ROWS = 4000          # --quick 模式下数据集的最大行数
QUICK_EPOCHS = 40              # --quick 模式下深度基线的训练 epoch
SMOKE_EPOCHS = 15              # --smoke 模式下深度基线的训练 epoch
TRAIN_FRAC = 0.7               # 训练集比例
SEED_OFFSET_TEST = 9999        # test 侧缺失注入的种子偏移, 保证 train/test 掩码不同
DEEP_METHODS = {"GAIN", "MIWAE", "OTImpute", "ReMasker", "DiffPuter", "MissDDIM", "MICL"}
EXTRA_METHODS = {"Mean", "MissForest", "MICL"}  # BASELINES 之外可选的方法别名
# 无参数运行 (PyCharm 直接 Run) 的正式方法集: 12 BASELINES + Mean + MICL, 与 run_formal_benchmark.bat 一致
FORMAL_METHODS = ["Median", "Mode", "Zero", "Mean", "KNN", "MICE_NB", "MICE_RF",
                  "GAIN", "MIWAE", "OTImpute", "ReMasker", "DiffPuter", "MissDDIM", "MICL"]
# 正式网格的缺失率梯度 (MCAR/MAR/MNAR 共用; 与种子 0-4、3 种机制构成全因子设计)
DEFAULT_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5]
MICL_NAMES = {"MICL", "MICLIMPUTER"}
# 结果 CSV 的后补列 (MICL 不确定性校准 + 分布保真次级指标; 旧文件自动补齐以保证追加对齐)
_NEW_CSV_COLS = ("unc_spearman_num", "unc_spearman_cat", "wd", "tv")

# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基线填补模型性能基准实验")
    parser.add_argument("--datasets", nargs="+", default=None,
                        choices=UCI_DATASETS, help="要跑的数据集列表, 默认全部 10 个")
    parser.add_argument("--methods", nargs="+", default=None,
                        help=f"要跑的填补器列表, 默认正式 14 方法 {FORMAL_METHODS}; 另可选 {sorted(EXTRA_METHODS)}")
    parser.add_argument("--mechanisms", nargs="+", default=["MCAR", "MAR", "MNAR"],
                        choices=["MCAR", "MAR", "MNAR"], help="缺失机制列表")
    parser.add_argument("--mcar-ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS),
                        help=f"MCAR 缺失率列表, 默认 {DEFAULT_RATIOS}")
    parser.add_argument("--mar-ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS),
                        help=f"MAR 缺失率列表, 默认 {DEFAULT_RATIOS}")
    parser.add_argument("--mnar-ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS),
                        help=f"MNAR 缺失率列表, 默认 {DEFAULT_RATIOS}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                        help="随机种子列表, 默认正式网格 0-4 (快速验证请显式传 --seeds 0)")
    parser.add_argument("--quick", action="store_true",
                        help=f"快速模式: 大数据集子采样到 {QUICK_MAX_ROWS} 行, 深度基线 {QUICK_EPOCHS} epoch")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟模式: Heart / MCAR 0.2 / seed 0 / 深度基线 15 epoch")
    parser.add_argument("--summary-only", action="store_true",
                        help="只打印已有结果的汇总排名, 不跑新实验")
    return parser.parse_args()


# %%
def resolve_methods(names: list[str] | None) -> list[str]:
    """解析方法列表并校验名称合法性 (无参数时为正式 14 方法集)"""
    if not names:
        return list(FORMAL_METHODS)
    resolved = []
    for n in names:
        key = n.strip()
        try:
            get_imputer(key, seed=0)
        except ValueError as exc:
            raise SystemExit(f"未知方法 '{n}': {exc}")
        # 统一展示名 (如用户写 'ot' -> 'OTImpute')
        upper = key.upper()
        display = key if key in BASELINES else key
        if upper in ("OT", "SINKHORN"):
            display = "OTImpute"
        resolved.append(display)
    return resolved


def method_epochs(method: str, quick: bool, smoke: bool) -> dict:
    """深度基线的 epoch 覆盖; 非深度方法返回空 dict (用类默认超参)"""
    if method not in DEEP_METHODS:
        return {}
    if smoke:
        return {"epochs": SMOKE_EPOCHS}
    if quick:
        return {"epochs": QUICK_EPOCHS}
    return {}  # 全量模式使用各 imputer 的默认 epoch


# %%
def load_and_split(dataset: str, seed: int, quick: bool):
    """加载数据集并按 70/30 随机划分; quick 模式下先子采样"""
    df, cats, nums, meta = load_dataset(dataset)
    if quick and len(df) > QUICK_MAX_ROWS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(df), size=QUICK_MAX_ROWS, replace=False)
        df = df.iloc[np.sort(idx)].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_train = max(1, int(len(df) * TRAIN_FRAC))
    train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
    test_df = df.iloc[perm[n_train:]].reset_index(drop=True)
    return train_df, test_df, cats, nums, meta


def prepare_combo(train_df: pd.DataFrame, test_df: pd.DataFrame,
                  cats: list[str], nums: list[str],
                  mechanism: str, ratio: float, seed: int):
    """对一组 (train, test) 注入缺失并完成编码, 返回模型输入与评估掩码;
    MICL 走原始空间, 只消费前两个 (masked raw) 返回值"""
    train_masked, _ = inject_missingness(
        train_df, ratio=ratio, mechanism=mechanism, seed=seed,
        categorical_cols=cats, numerical_cols=nums, return_mask=True)
    test_masked, eval_mask = inject_missingness(
        test_df, ratio=ratio, mechanism=mechanism, seed=seed + SEED_OFFSET_TEST,
        categorical_cols=cats, numerical_cols=nums, return_mask=True)

    coder = TabularCoder(cats, nums).fit(train_masked)
    train_enc = coder.encode(train_masked)
    test_enc = coder.encode(test_masked, extend=True)
    return train_masked, test_masked, train_enc, test_enc, coder, eval_mask


def ensure_csv_schema() -> None:
    """为旧结果文件补齐后追加的不确定性列, 保证新追加行与表头严格对齐"""
    if not RESULTS_CSV.exists():
        return
    prev = pd.read_csv(RESULTS_CSV, low_memory=False)
    missing = [c for c in _NEW_CSV_COLS if c not in prev.columns]
    if missing:
        for c in missing:
            prev[c] = np.nan
        prev.to_csv(RESULTS_CSV, index=False)


def append_result(row: dict) -> None:
    """逐条追加结果到 CSV, 保证断点续跑安全"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    frame.to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)


def load_done_keys() -> set[tuple]:
    """读取已有结果, 返回已成功完成的组合键 (dataset, mechanism, ratio, seed, method)"""
    if not RESULTS_CSV.exists():
        return set()
    try:
        prev = pd.read_csv(RESULTS_CSV, low_memory=False)
    except Exception:
        return set()
    ok = prev[prev["status"] == "ok"]
    keys = set(
        zip(ok["dataset"], ok["mechanism"], ok["ratio"].astype(float), ok["seed"], ok["method"])
    )
    return keys


# %%
def run_experiments(args: argparse.Namespace) -> pd.DataFrame:
    datasets = args.datasets if args.datasets else list(UCI_DATASETS)
    methods = resolve_methods(args.methods)
    ratio_map = {
        "MCAR": args.mcar_ratios,
        "MAR": args.mar_ratios,
        "MNAR": args.mnar_ratios,
    }
    done_keys = load_done_keys()
    ensure_csv_schema()
    n_skipped = 0

    print(f"网格: {len(datasets)} 数据集 x {args.mechanisms} x seeds {args.seeds} x {len(methods)} 方法")
    print(f"结果文件: {RESULTS_CSV}")
    print("-" * 88)

    for dataset in datasets:
        for mechanism in args.mechanisms:
            for ratio in ratio_map[mechanism]:
                for seed in args.seeds:
                    # 若该组合的所有方法均已完成, 直接跳过数据准备
                    pending = [m for m in methods
                               if (dataset, mechanism, float(ratio), seed, m) not in done_keys]
                    if not pending:
                        n_skipped += len(methods)
                        continue

                    set_seed(seed)
                    train_df, test_df, cats, nums, meta = load_and_split(dataset, seed, args.quick)
                    train_masked, test_masked, train_enc, test_enc, coder, eval_mask = prepare_combo(
                        train_df, test_df, cats, nums, mechanism, ratio, seed)

                    for method in pending:
                        key = (dataset, mechanism, float(ratio), seed, method)
                        t0 = time.time()
                        base_row = {
                            "dataset": dataset, "mechanism": mechanism, "ratio": ratio,
                            "seed": seed, "method": method,
                            "n_train": len(train_df), "n_test": len(test_df),
                            "n_cat": len(cats), "n_num": len(nums),
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                        try:
                            kwargs = method_epochs(method, args.quick, args.smoke)
                            if method.upper() in MICL_NAMES:
                                # MICL: 原始空间流程 + 跨视图不确定性校准
                                imp = get_imputer(
                                    "MICL", seed=seed,
                                    sparse_features=cats, dense_features=nums, **kwargs)
                                imp.fit(train_masked)
                                imputed, unc = imp.transform(test_masked, return_uncertainty=True)
                                metrics = compute_metrics(test_df, imputed, eval_mask, cats, nums)
                                uq = evaluate_uncertainty(test_df, imputed, unc, eval_mask, cats, nums)
                                dm = compute_distribution_metrics(test_df, imputed, eval_mask, cats, nums)
                                row = {**base_row, "status": "ok",
                                       "nrmse": metrics["NRMSE"], "mae": metrics["MAE"],
                                       "accuracy": metrics["Accuracy"], "f1": metrics["F1"],
                                       "epochs": kwargs.get("epochs", ""),
                                       "runtime_s": round(time.time() - t0, 1),
                                       "unc_spearman_num": uq.get("Num_Unc_Spearman", np.nan),
                                       "unc_spearman_cat": uq.get("Cat_Unc_Spearman", np.nan),
                                       "wd": dm.get("WD", np.nan),
                                       "tv": dm.get("TV", np.nan)}
                            else:
                                imp = get_imputer(method, seed=seed, **kwargs)
                                imp.fit(train_enc)
                                pred_dec = coder.decode(imp.transform(test_enc))
                                metrics = compute_metrics(test_df, pred_dec, eval_mask, cats, nums)
                                dm = compute_distribution_metrics(test_df, pred_dec, eval_mask, cats, nums)
                                row = {**base_row, "status": "ok",
                                       "nrmse": metrics["NRMSE"], "mae": metrics["MAE"],
                                       "accuracy": metrics["Accuracy"], "f1": metrics["F1"],
                                       "epochs": kwargs.get("epochs", ""),
                                       "runtime_s": round(time.time() - t0, 1),
                                       "unc_spearman_num": np.nan,
                                       "unc_spearman_cat": np.nan,
                                       "wd": dm.get("WD", np.nan),
                                       "tv": dm.get("TV", np.nan)}
                            done_keys.add(key)
                        except Exception:
                            row = {**base_row, "status": "error",
                                   "nrmse": np.nan, "mae": np.nan,
                                   "accuracy": np.nan, "f1": np.nan,
                                   "epochs": "", "runtime_s": round(time.time() - t0, 1),
                                   "unc_spearman_num": np.nan,
                                   "unc_spearman_cat": np.nan,
                                   "wd": np.nan,
                                   "tv": np.nan}
                            traceback.print_exc()
                        append_result(row)
                        print(f"[{dataset:10s} | {mechanism} {ratio:.0%} | seed {seed}] "
                              f"{method:10s} -> NRMSE {row['nrmse'] if row['nrmse'] == row['nrmse'] else float('nan'):.3f} "
                              f"| F1 {row['f1'] if row['f1'] == row['f1'] else float('nan'):.3f} "
                              f"| {row['runtime_s']:>7.1f}s | {row['status']}")

    if n_skipped:
        print(f"已跳过 {n_skipped} 个先前完成的组合。")
    return pd.read_csv(RESULTS_CSV, low_memory=False) if RESULTS_CSV.exists() else pd.DataFrame()


# %%
def print_summary(res: pd.DataFrame) -> None:
    """打印各方法的全局汇总: 指标均值 ± 标准差与平均排名"""
    res = res[res["status"] == "ok"].copy()
    if len(res) == 0:
        print("没有可用结果。")
        return

    # 在每个 (dataset, mechanism, ratio, seed) 组合内对方法排名:
    # NRMSE 越小越好 (升序), F1 越大越好 (降序); 纯数值/纯类别数据集自动退化到单项排名
    res["rank_num"] = np.nan
    res["rank_cat"] = np.nan
    for _, grp in res.groupby(["dataset", "mechanism", "ratio", "seed"]):
        num_ok = grp[grp["nrmse"].notna()]
        if len(num_ok) > 0:
            res.loc[num_ok.index, "rank_num"] = num_ok["nrmse"].rank().values
        cat_ok = grp[grp["f1"].notna()]
        if len(cat_ok) > 0:
            res.loc[cat_ok.index, "rank_cat"] = cat_ok["f1"].rank(ascending=False).values
    res["rank_avg"] = res[["rank_num", "rank_cat"]].mean(axis=1)

    summary = res.groupby("method").agg(
        n_runs=("method", "size"),
        nrmse_mean=("nrmse", "mean"), nrmse_std=("nrmse", "std"),
        mae_mean=("mae", "mean"),
        acc_mean=("accuracy", "mean"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        rank_avg=("rank_avg", "mean"),
        runtime_mean=("runtime_s", "mean"),
    ).sort_values("rank_avg")

    print("\n" + "=" * 88)
    print(f"汇总 (共 {len(res)} 条成功运行, 按 (dataset, mechanism, ratio, seed) 内平均排名排序)")
    print("=" * 88)
    header = (f"{'method':12s} {'runs':>5s} {'NRMSE':>16s} {'F1':>16s} "
              f"{'Acc':>7s} {'rank':>6s} {'time(s)':>9s}")
    print(header)
    print("-" * len(header))
    for name, r in summary.iterrows():
        nrmse = f"{r['nrmse_mean']:.3f}±{r['nrmse_std']:.3f}" if np.isfinite(r["nrmse_mean"]) else " " * 11
        f1 = f"{r['f1_mean']:.3f}±{r['f1_std']:.3f}" if np.isfinite(r["f1_mean"]) else " " * 11
        acc = f"{r['acc_mean']:.3f}" if np.isfinite(r["acc_mean"]) else "  n/a"
        print(f"{name:12s} {int(r['n_runs']):>5d} {nrmse:>16s} {f1:>16s} "
              f"{acc:>7s} {r['rank_avg']:>6.2f} {r['runtime_mean']:>9.1f}")

    # MICL 不确定性校准 (仅 MICL 行有值)
    if "unc_spearman_num" in res.columns:
        micl = res[res["method"].str.upper().isin(MICL_NAMES)]
        if len(micl) and (micl["unc_spearman_num"].notna() | micl["unc_spearman_cat"].notna()).any():
            print(f"\nMICL 不确定性校准 (与真实填补误差的 Spearman): "
                  f"Num {micl['unc_spearman_num'].mean():.3f} | "
                  f"Cat {micl['unc_spearman_cat'].mean():.3f} "
                  f"(共 {len(micl)} 个组合)")


# %%
def main() -> None:
    args = parse_args()
    if args.smoke:
        args.datasets = ["Heart"]
        args.methods = list(BASELINES) + ["MICL"]
        args.mechanisms = ["MCAR"]
        args.mcar_ratios = [0.2]
        args.seeds = [0]
        args.quick = True
        print(">>> 冒烟模式 <<<")

    if args.summary_only:
        if RESULTS_CSV.exists():
            print_summary(pd.read_csv(RESULTS_CSV, low_memory=False))
        else:
            print(f"结果文件不存在: {RESULTS_CSV}")
        return

    res = run_experiments(args)
    print_summary(res)


# %%
if __name__ == "__main__":
    main()
