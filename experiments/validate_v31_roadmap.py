# %%
"""
MICL 候选改进的 seed-99 配对门控验证 (探索性 harness, 不触碰正式的 baselines_raw.csv)。
协议与 run_baselines.py 全量模式一致: seed 99 探索性种子, 70/30 划分, 双侧独立注入 30%,
MICL 原始空间分支 + 不确定性校准; 结果 merge-append 到
experiments/results/v31_roadmap_validation.csv (按 dataset+mechanism+config 去重, 保留最新)。

配置:
- v31_control : 当前锁定默认 (v3.1, 含 CatW) —— 论文最终模型配置
历史批次 (v3_control / v31_* / v32_*) 均已定论, 结果行保留在同一 CSV 中,
配置项随之移除; 新的候选配置在此追加。

用法 (仓库根目录):
    uv run python experiments/validate_v31_roadmap.py --datasets Heart Breast Abalone Bank \
        --configs v31_control
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import (
    MICLImputer,
    compute_metrics,
    evaluate_uncertainty,
    inject_missingness,
    load_dataset,
    set_seed,
)

# %%
SEED = 99                 # 探索性种子 (AGENTS.md 约定: 与 formal seeds 0-4 区分)
RATIO = 0.3
TRAIN_FRAC = 0.7
OFFSET_TEST = 9999        # 与 run_baselines.py 一致: test 侧注入种子偏移
DATASETS = ["Heart", "Breast", "Abalone", "Bank"]
MECHANISMS = ["MCAR", "MAR", "MNAR"]

CONFIGS = {
    # v31_control = 当前锁定默认 (v3.1, 含 CatW) —— 论文最终模型配置
    "v31_control": dict(),
    # v3.2 五候选 (EMA / Mixup / CRPS 分位数头 / MiceForest 视图 / 数值侧 CatW)
    # 已全部 seed-99 否决, 参数与配置一并移除; 判定证据 = 本 CSV 的 12 组合配对差。
}


# %%
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v3.1 roadmap seed-99 paired validation")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    return p.parse_args()


# %%
def main() -> None:
    args = parse_args()
    cfgs = {k: CONFIGS[k] for k in args.configs}
    rows = []

    for ds in args.datasets:
        df, cats, nums, meta = load_dataset(ds)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(df))
        n_train = max(1, int(len(df) * TRAIN_FRAC))
        train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
        test_df = df.iloc[perm[n_train:]].reset_index(drop=True)

        for mech in MECHANISMS:
            train_masked, _ = inject_missingness(
                train_df, ratio=RATIO, mechanism=mech, seed=SEED,
                categorical_cols=cats, numerical_cols=nums, return_mask=True)
            test_masked, eval_mask = inject_missingness(
                test_df, ratio=RATIO, mechanism=mech, seed=SEED + OFFSET_TEST,
                categorical_cols=cats, numerical_cols=nums, return_mask=True)

            for cname, cfg in cfgs.items():
                t0 = time.time()
                set_seed(SEED)
                imp = MICLImputer(sparse_features=cats, dense_features=nums, seed=SEED, **cfg)
                imp.fit(train_masked)
                imputed, unc = imp.transform(test_masked, return_uncertainty=True)
                m = compute_metrics(test_df, imputed, eval_mask, cats, nums)
                uq = evaluate_uncertainty(test_df, imputed, unc, eval_mask, cats, nums)
                row = dict(
                    dataset=ds, mechanism=mech, config=cname,
                    nrmse=m["NRMSE"], mae=m["MAE"], f1=m["F1"], acc=m["Accuracy"],
                    unc_num=uq.get("Num_Unc_Spearman", np.nan),
                    unc_cat=uq.get("Cat_Unc_Spearman", np.nan),
                    runtime_s=round(time.time() - t0, 1),
                )
                rows.append(row)
                print(f"[{ds:8s} | {mech:4s}] {cname:14s} -> NRMSE {row['nrmse']:.3f} "
                      f"| F1 {row['f1']:.3f} | uncN {row['unc_num']:.3f} "
                      f"| uncC {row['unc_cat']:.3f} | {row['runtime_s']:.1f}s", flush=True)

    res = pd.DataFrame(rows)
    out = ROOT / "experiments" / "results" / "v31_roadmap_validation.csv"
    if out.exists():
        # 追加合并历史验证行 (按 dataset+mechanism+config 去重, 保留最新)
        prev = pd.read_csv(out)
        res = pd.concat([prev, res], ignore_index=True)
        res = res.drop_duplicates(subset=["dataset", "mechanism", "config"], keep="last")
    res.to_csv(out, index=False)
    print(f"\nSaved: {out} ({len(res)} rows)")

    # %%
    # 汇总 1: 配置级均值
    print("\n=== Config-level means (paired combos) ===")
    agg = res.groupby("config").agg(
        nrmse=("nrmse", "mean"), mae=("mae", "mean"), f1=("f1", "mean"),
        acc=("acc", "mean"), unc_num=("unc_num", "mean"),
        time=("runtime_s", "mean"),
    ).reindex([c for c in CONFIGS if c in set(res["config"])]).round(4)
    print(agg.to_string())

    # %%
    # 汇总 2: 相对 v31_control (当前锁定默认) 的逐组合配对差
    print("\n=== Paired deltas vs v31_control ===")
    if "v31_control" in set(res["config"]):
        ctl = res[res["config"] == "v31_control"].set_index(["dataset", "mechanism"])
        for cname in [c for c in CONFIGS if c in set(res["config"])]:
            if cname == "v31_control":
                continue
            sub = res[res["config"] == cname].set_index(["dataset", "mechanism"])
            common = ctl.index.intersection(sub.index)
            d_nrmse = sub.loc[common, "nrmse"] - ctl.loc[common, "nrmse"]
            d_f1 = sub.loc[common, "f1"] - ctl.loc[common, "f1"]
            worst = d_nrmse.idxmax()
            print(f"{cname:14s}: dNRMSE {d_nrmse.mean():+.4f} (win {(d_nrmse < 0).sum()}/{len(d_nrmse)})"
                  f" | worst combo {worst[0]}-{worst[1]} {d_nrmse.max():+.3f}"
                  f" | dF1 {np.nanmean(d_f1):+.4f}")

    # %%
    # 汇总 3: 数据集 x 配置明细
    print("\n=== dataset x config NRMSE ===")
    print(res.pivot_table(index="dataset", columns="config", values="nrmse")
          .reindex(columns=[c for c in CONFIGS if c in set(res["config"])]).round(3).to_string())
    print("\n=== dataset x config F1 ===")
    print(res.pivot_table(index="dataset", columns="config", values="f1")
          .reindex(columns=[c for c in CONFIGS if c in set(res["config"])]).round(3).to_string())


# %%
if __name__ == "__main__":
    main()
