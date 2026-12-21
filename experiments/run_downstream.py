# %%
"""
填补方法的下游预测效用基准 (Downstream Predictive Utility Benchmark)

实验设计 (与 run_baselines.py 同网格同协议, 结果可按 (dataset, mechanism, ratio, seed)
与 baselines_raw.csv 逐行连接, 用于 fidelity-utility 联合分析):
- 对每个 UCI 数据集: 70/30 随机划分 (与 run_baselines 完全同种子同划分),
  目标列 y 保持完整不注入缺失;
- 仅对特征注入缺失 (MCAR/MAR/MNAR, ratio=0.3; train 用 seed, test 用 seed+9999);
- 各填补方法在 masked train 上拟合, 对 masked train / test 分别填补;
- 统一下游学习器: ExtraTrees(n_estimators=100, 固定种子), 在填补特征上训练并评估:
    binary -> Downstream_AUC / Acc / macro-F1;  multiclass -> Acc / macro-F1;
    regression -> Downstream_R2 / NRMSE
- 方法集: 10 基线 + MICL + MICL_U (MICL 填补 + 不确定性附加特征, 独有能力实验)
  + Oracle (不注入缺失的完整特征, 上限参照);
- 结果逐条追加 experiments/results/downstream_raw.csv, 支持断点续跑。

常用命令 (仓库根目录):
    uv run python experiments/run_downstream.py --seeds 0 1 2 3 4          # 全网格
    uv run python experiments/run_downstream.py --datasets Heart Abalone Letter \
        --seeds 0 --methods Oracle Median KNN MICL_U                        # 快速冒烟
    uv run python experiments/run_downstream.py --summary-only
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
    BASELINES,
    UCI_DATASETS,
    MICLImputer,
    TabularCoder,
    evaluate_downstream,
    get_imputer,
    inject_missingness,
    load_dataset,
    set_seed,
)

# %%
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_CSV = RESULTS_DIR / "downstream_raw.csv"
TRAIN_FRAC = 0.7
SEED_OFFSET_TEST = 9999        # 与 run_baselines.py 一致
MICL_FAMILY = {"MICL", "MICL_U"}
SPECIAL_METHODS = {"Oracle", "MICL", "MICL_U"}
EXTRA_METHODS = SPECIAL_METHODS | {"Mean", "MissForest"}
PRIMARY = {"binary": "ds_auc", "multiclass": "ds_f1", "regression": "ds_r2"}


# %%
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="填补方法下游预测效用基准")
    p.add_argument("--datasets", nargs="+", default=None, choices=UCI_DATASETS)
    p.add_argument("--methods", nargs="+", default=None,
                   help=f"默认 BASELINES + MICL/MICL_U/Oracle; 另可选 {sorted(EXTRA_METHODS)}")
    p.add_argument("--mechanisms", nargs="+", default=["MCAR", "MAR", "MNAR"],
                   choices=["MCAR", "MAR", "MNAR"])
    p.add_argument("--ratios", nargs="+", type=float, default=[0.3])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--summary-only", action="store_true")
    return p.parse_args()


# %%
def resolve_methods(names: list[str] | None) -> list[str]:
    if not names:
        return list(BASELINES) + ["MICL", "MICL_U", "Oracle"]
    resolved = []
    for n in names:
        key = n.strip()
        canonical = {
            "oracle": "Oracle", "micl": "MICL", "micl_u": "MICL_U",
            "miclimputer": "MICL", "mean": "Mean",
        }.get(key.lower())
        if canonical:
            resolved.append(canonical)
            continue
        try:
            get_imputer(key, seed=0)
            resolved.append(key if key in BASELINES else key)
        except ValueError as exc:
            raise SystemExit(f"未知方法 '{n}': {exc}")
    return resolved


def append_result(row: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)


def load_done_keys() -> set[tuple]:
    if not RESULTS_CSV.exists():
        return set()
    try:
        prev = pd.read_csv(RESULTS_CSV, low_memory=False)
    except Exception:
        return set()
    ok = prev[prev["status"] == "ok"]
    return set(zip(ok["dataset"], ok["mechanism"], ok["ratio"].astype(float),
                   ok["seed"], ok["method"]))


# %%
def run_experiments(args: argparse.Namespace) -> pd.DataFrame:
    datasets = args.datasets if args.datasets else list(UCI_DATASETS)
    methods = resolve_methods(args.methods)
    done_keys = load_done_keys()

    print(f"网格: {len(datasets)} 数据集 x {args.mechanisms} x ratios {args.ratios} "
          f"x seeds {args.seeds} x {len(methods)} 方法")
    print(f"结果文件: {RESULTS_CSV}")
    print("-" * 88)

    for dataset in datasets:
        df, y, cats, nums, meta = load_dataset(dataset, return_target=True)
        task = meta["task"]

        for mechanism in args.mechanisms:
            for ratio in args.ratios:
                for seed in args.seeds:
                    pending = [m for m in methods
                               if (dataset, mechanism, float(ratio), seed, m) not in done_keys]
                    if not pending:
                        continue

                    set_seed(seed)
                    # 与 run_baselines.load_and_split 完全一致的划分 (含 y 对齐)
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(len(df))
                    n_train = max(1, int(len(df) * TRAIN_FRAC))
                    train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
                    test_df = df.iloc[perm[n_train:]].reset_index(drop=True)
                    y_train = y.iloc[perm[:n_train]].reset_index(drop=True)
                    y_test = y.iloc[perm[n_train:]].reset_index(drop=True)

                    train_masked, _ = inject_missingness(
                        train_df, ratio=ratio, mechanism=mechanism, seed=seed,
                        categorical_cols=cats, numerical_cols=nums, return_mask=True)
                    test_masked, _ = inject_missingness(
                        test_df, ratio=ratio, mechanism=mechanism, seed=seed + SEED_OFFSET_TEST,
                        categorical_cols=cats, numerical_cols=nums, return_mask=True)

                    micl_artifacts = None  # (X_tr, unc_tr, X_te, unc_te) —— MICL/MICL_U 共享一次拟合

                    for method in pending:
                        t0 = time.time()
                        base_row = {
                            "dataset": dataset, "mechanism": mechanism, "ratio": ratio,
                            "seed": seed, "method": method, "task": task,
                            "n_train": len(train_df), "n_test": len(test_df),
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                        try:
                            if method == "Oracle":
                                m = evaluate_downstream(
                                    train_df, y_train, test_df, y_test, task=task, seed=seed)
                            elif method in MICL_FAMILY:
                                if micl_artifacts is None:
                                    imp = MICLImputer(
                                        sparse_features=cats, dense_features=nums, seed=seed)
                                    imp.fit(train_masked)
                                    X_tr, u_tr = imp.transform(train_masked, return_uncertainty=True)
                                    X_te, u_te = imp.transform(test_masked, return_uncertainty=True)
                                    micl_artifacts = (X_tr, u_tr, X_te, u_te)
                                X_tr, u_tr, X_te, u_te = micl_artifacts
                                if method == "MICL_U":
                                    m = evaluate_downstream(
                                        X_tr, y_train, X_te, y_test, task=task, seed=seed,
                                        train_uncertainty=u_tr, test_uncertainty=u_te)
                                else:
                                    m = evaluate_downstream(
                                        X_tr, y_train, X_te, y_test, task=task, seed=seed)
                            else:
                                imp = get_imputer(method, seed=seed)
                                coder = TabularCoder(cats, nums).fit(train_masked)
                                train_enc = coder.encode(train_masked)
                                test_enc = coder.encode(test_masked, extend=True)
                                imp.fit(train_enc)
                                X_tr = coder.decode(imp.transform(train_enc))
                                X_te = coder.decode(imp.transform(test_enc))
                                m = evaluate_downstream(
                                    X_tr, y_train, X_te, y_test, task=task, seed=seed)
                            row = {**base_row, "status": "ok",
                                   "ds_acc": m.get("Downstream_Acc", np.nan),
                                   "ds_f1": m.get("Downstream_F1", np.nan),
                                   "ds_auc": m.get("Downstream_AUC", np.nan),
                                   "ds_nrmse": m.get("Downstream_NRMSE", np.nan),
                                   "ds_r2": m.get("Downstream_R2", np.nan),
                                   "runtime_s": round(time.time() - t0, 1)}
                            done_keys.add((dataset, mechanism, float(ratio), seed, method))
                        except Exception:
                            row = {**base_row, "status": "error",
                                   "ds_acc": np.nan, "ds_f1": np.nan, "ds_auc": np.nan,
                                   "ds_nrmse": np.nan, "ds_r2": np.nan,
                                   "runtime_s": round(time.time() - t0, 1)}
                            traceback.print_exc()
                        append_result(row)
                        pm = PRIMARY[task]
                        pv = row[pm] if row[pm] == row[pm] else float("nan")
                        print(f"[{dataset:10s} | {mechanism} {ratio:.0%} | seed {seed}] "
                              f"{method:10s} -> {pm[3:]:>4s} {pv:.3f} "
                              f"| {row['runtime_s']:>7.1f}s | {row['status']}", flush=True)

    return pd.read_csv(RESULTS_CSV, low_memory=False) if RESULTS_CSV.exists() else pd.DataFrame()


# %%
def print_summary(res: pd.DataFrame) -> None:
    ok = res[res["status"] == "ok"].copy()
    if not len(ok):
        print("没有可用结果。")
        return
    ok["_prim"] = ok["task"].map(PRIMARY)
    ok["_prim_val"] = ok.apply(lambda r: r[r["_prim"]], axis=1)
    ok["_rank"] = ok.groupby(["dataset", "mechanism", "seed"])["_prim_val"].rank(ascending=False)

    agg = ok.groupby("method").agg(
        runs=("method", "size"),
        auc=("ds_auc", "mean"), acc=("ds_acc", "mean"), f1=("ds_f1", "mean"),
        r2=("ds_r2", "mean"), dnrmse=("ds_nrmse", "mean"),
        rank=("_rank", "mean"), time=("runtime_s", "mean"),
    ).sort_values("rank")

    print("\n" + "=" * 100)
    print(f"下游效用汇总 (共 {len(ok)} 条; 组合内按主指标排名: binary=AUC, "
          f"multiclass=macro-F1, regression=R2, 均越高越好)")
    print("=" * 100)
    for name, r in agg.iterrows():
        def fmt(v):
            return f"{v:.3f}" if np.isfinite(v) else "  --"
        print(f"{name:10s} {int(r['runs']):>4d}  AUC {fmt(r['auc'])}  Acc {fmt(r['acc'])}  "
              f"F1 {fmt(r['f1'])}  R2 {fmt(r['r2'])}  "
              f"rank {r['rank']:.2f}  {r['time']:>7.1f}s")


# %%
def main() -> None:
    args = parse_args()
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
