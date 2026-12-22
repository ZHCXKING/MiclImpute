# %%
"""
MICL v3.1 消融实验 (组件移除 + 设计选择)
协议与 run_baselines.py 完全一致 (70/30 划分, 双侧独立注入, MICL 原始空间分支 +
不确定性校准 + wd/tv), 每个消融配置与完整模型 v31_full 同注入同种子严格配对。
结果逐条追加 experiments/results/ablation_raw.csv (resumable: 重跑自动跳过
status == ok 的 (dataset, mechanism, ratio, seed, config) 组合)。

配置 (均为 v3.1 默认基础上的单因子改动):
- 组件移除: v31_full(对照) / no_catw(类别视图加权) / no_cons(共识对齐损失) /
  no_cl(对比损失) / denoise_only(仅重掩码去噪, 多视图目标下界)
- 设计选择: view_mice(同族 MICE 后验视图) / view_noise(噪声视图) /
  K1(单视图) / agg_mean(mean 共识聚合)
- 可选 (--configs 显式点名): view_bootstrap / view_cutmix / K2 / K4 / K5 / K6

用法 (仓库根目录):
    uv run python experiments/run_ablation.py                                  # 默认全网格: 9 配置 x 10 数据集 x 3 机制 x 5 缺失率 x 5 种子 = 6750 次运行 (数百小时量级, 可断点续跑/分批)
    uv run python experiments/run_ablation.py --configs no_cons no_cl --seeds 0 1 2   # 子集分批
    uv run python experiments/run_ablation.py --datasets Heart Breast --seeds 0    # 快速抽查
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import (
    MICLImputer,
    UCI_DATASETS,
    compute_distribution_metrics,
    compute_metrics,
    evaluate_uncertainty,
    inject_missingness,
    load_dataset,
    set_seed,
)

# %%
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_CSV = RESULTS_DIR / "ablation_raw.csv"
TRAIN_FRAC = 0.7
SEED_OFFSET_TEST = 9999        # 与 run_baselines.py 一致: test 侧注入种子偏移
DEFAULT_SEEDS = [0, 1, 2, 3, 4]  # 与正式网格一致的 5 种子 (同注入同种子严格配对)

ABLATIONS = {
    # ---- 组件移除 (论文核心消融表) ----
    "v31_full": dict(),                                     # 完整 v3.1 (配对对照)
    "no_catw": dict(cat_view_weighting=False),              # - 类别视图可靠度加权
    "no_cons": dict(lambda_cons=0.0, lambda_cons_end=0.0),  # - 视图共识对齐损失
    "no_cl": dict(lambda_cl=0.0),                           # - 跨视图对比损失
    "denoise_only": dict(lambda_cons=0.0, lambda_cons_end=0.0, lambda_cl=0.0),  # 仅重掩码去噪
    # ---- 设计选择 ----
    "view_mice": dict(view_type="mice"),                    # 同族 MICE_NB 后验视图
    "view_noise": dict(view_type="noise"),                  # 单一完整化 + 噪声扰动视图
    "K1": dict(K=1),                                        # 单视图 (无多样性)
    "agg_mean": dict(consensus_agg="mean"),                 # mean 共识聚合 (vs median)
}
EXTENDED = {  # 不进默认批次, --configs 显式点名
    "view_bootstrap": dict(view_type="bootstrap"),
    "view_cutmix": dict(view_type="cutmix"),
    "K2": dict(K=2),
    "K4": dict(K=4),
    "K5": dict(K=5),
    "K6": dict(K=6),
}
ALL_ABLATIONS = {**ABLATIONS, **EXTENDED}
CONTROL = "v31_full"


# %%
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MICL v3.1 消融实验")
    p.add_argument("--datasets", nargs="+", default=None, choices=UCI_DATASETS)
    p.add_argument("--mechanisms", nargs="+", default=["MCAR", "MAR", "MNAR"],
                   choices=["MCAR", "MAR", "MNAR"])
    p.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5],
                   help="缺失率列表 (三种机制共用), 默认 0.1 0.2 0.3 0.4 0.5")
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--configs", nargs="+", default=list(ABLATIONS),
                   help=f"消融配置列表, 可选 {sorted(ALL_ABLATIONS)}")
    return p.parse_args()


def load_done_keys() -> set:
    """已成功完成的 (dataset, mechanism, ratio, seed, config) 组合"""
    if not RESULTS_CSV.exists():
        return set()
    try:
        prev = pd.read_csv(RESULTS_CSV, low_memory=False)
    except Exception:
        return set()
    ok = prev[prev["status"] == "ok"]
    return set(zip(ok["dataset"], ok["mechanism"], ok["ratio"].astype(float),
                   ok["seed"], ok["config"]))


def append_result(row: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a",
                               header=not RESULTS_CSV.exists(), index=False)


# %%
def run_experiments(args: argparse.Namespace) -> pd.DataFrame:
    cfgs = {c: ALL_ABLATIONS[c] for c in args.configs}
    datasets = args.datasets if args.datasets else list(UCI_DATASETS)
    done = load_done_keys()
    n_total = len(datasets) * len(args.mechanisms) * len(args.ratios) * len(args.seeds) * len(cfgs)
    print(f"消融网格: {len(cfgs)} 配置 x {len(datasets)} 数据集 x {args.mechanisms} "
          f"x ratios {args.ratios} x seeds {args.seeds} (~{n_total} 次 MICL 运行)")
    print(f"结果文件: {RESULTS_CSV}")
    print("-" * 88)

    for dataset in datasets:
        df, cats, nums, meta = load_dataset(dataset)
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(df))
            n_train = max(1, int(len(df) * TRAIN_FRAC))
            train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
            test_df = df.iloc[perm[n_train:]].reset_index(drop=True)

            for mechanism, ratio in [(m, r) for m in args.mechanisms for r in args.ratios]:
                train_masked, _ = inject_missingness(
                    train_df, ratio=ratio, mechanism=mechanism, seed=seed,
                    categorical_cols=cats, numerical_cols=nums, return_mask=True)
                test_masked, eval_mask = inject_missingness(
                    test_df, ratio=ratio, mechanism=mechanism,
                    seed=seed + SEED_OFFSET_TEST, categorical_cols=cats,
                    numerical_cols=nums, return_mask=True)

                for cname, cfg in cfgs.items():
                    if (dataset, mechanism, float(ratio), seed, cname) in done:
                        continue
                    t0 = time.time()
                    base_row = {
                        "dataset": dataset, "mechanism": mechanism,
                        "ratio": ratio, "seed": seed, "config": cname,
                        "n_train": len(train_df), "n_test": len(test_df),
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                    }
                    try:
                        set_seed(seed)
                        imp = MICLImputer(sparse_features=cats, dense_features=nums,
                                          seed=seed, **cfg)
                        imp.fit(train_masked)
                        imputed, unc = imp.transform(test_masked, return_uncertainty=True)
                        m = compute_metrics(test_df, imputed, eval_mask, cats, nums)
                        uq = evaluate_uncertainty(test_df, imputed, unc, eval_mask, cats, nums)
                        dm = compute_distribution_metrics(test_df, imputed, eval_mask, cats, nums)
                        row = {**base_row, "status": "ok",
                               "nrmse": m["NRMSE"], "mae": m["MAE"],
                               "accuracy": m["Accuracy"], "f1": m["F1"],
                               "unc_spearman_num": uq.get("Num_Unc_Spearman", np.nan),
                               "unc_spearman_cat": uq.get("Cat_Unc_Spearman", np.nan),
                               "wd": dm.get("WD", np.nan), "tv": dm.get("TV", np.nan),
                               "runtime_s": round(time.time() - t0, 1)}
                    except Exception:
                        row = {**base_row, "status": "error",
                               "nrmse": np.nan, "mae": np.nan,
                               "accuracy": np.nan, "f1": np.nan,
                               "unc_spearman_num": np.nan, "unc_spearman_cat": np.nan,
                               "wd": np.nan, "tv": np.nan,
                               "runtime_s": round(time.time() - t0, 1)}
                        traceback.print_exc()
                    append_result(row)
                    print(f"[{dataset:10s} | {mechanism:4s} | seed {seed}] {cname:13s} -> "
                          f"NRMSE {row['nrmse'] if row['nrmse'] == row['nrmse'] else float('nan'):.3f} "
                          f"| F1 {row['f1'] if row['f1'] == row['f1'] else float('nan'):.3f} "
                          f"| {row['runtime_s']:>7.1f}s | {row['status']}", flush=True)

    return pd.read_csv(RESULTS_CSV, low_memory=False) if RESULTS_CSV.exists() else pd.DataFrame()


# %%
def print_summary(res: pd.DataFrame) -> None:
    ok = res[res["status"] == "ok"].copy()
    if not len(ok):
        print("没有可用结果。")
        return

    print("\n=== 消融配置级汇总 (配对组合均值) ===")
    agg = ok.groupby("config").agg(
        n=("config", "size"),
        nrmse=("nrmse", "mean"), mae=("mae", "mean"),
        f1=("f1", "mean"), acc=("accuracy", "mean"),
        wd=("wd", "mean"), tv=("tv", "mean"),
        time=("runtime_s", "mean"),
    ).round(4)
    print(agg.to_string())

    ctl = ok[ok["config"] == CONTROL]
    if not len(ctl):
        return
    print(f"\n=== 相对 {CONTROL} 的配对差 (同 dataset+mechanism+ratio+seed) ===")
    ctl = ctl.set_index(["dataset", "mechanism", "ratio", "seed"])
    order = [c for c in ALL_ABLATIONS if c in set(ok["config"]) and c != CONTROL]
    for cname in order:
        sub = ok[ok["config"] == cname].set_index(["dataset", "mechanism", "ratio", "seed"])
        common = ctl.index.intersection(sub.index)
        if not len(common):
            continue
        dn = (sub.loc[common, "nrmse"] - ctl.loc[common, "nrmse"]).dropna()
        df1 = (sub.loc[common, "f1"] - ctl.loc[common, "f1"]).dropna()
        if not len(dn):
            continue
        worst = dn.idxmax()
        print(f"{cname:13s}: dNRMSE {dn.mean():+.4f} (win {(dn < 0).sum()}/{len(dn)})"
              f" | dF1 {np.nanmean(df1) if len(df1) else float('nan'):+.4f}"
              f" | worst {worst[0]}-{worst[1]} {dn.max():+.3f}")


# %%
def main() -> None:
    args = parse_args()
    res = run_experiments(args)
    print_summary(res)


# %%
if __name__ == "__main__":
    main()
