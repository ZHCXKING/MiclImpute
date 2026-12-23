# %%
"""
下游效用最终分析: 主表 / 配对显著性 / 保真度-效用联合分析 / Oracle 保持率。

数据:
- experiments/results/downstream_raw.csv  (全网格目标 10500 行 = 14 条目 x 10 数据集 x 3 机制 x 5 缺失率 x 5 种子, 含 Oracle; 文件不存在时给出先跑实验的提示)
- experiments/results/baselines_raw.csv   (同网格保真度结果, 名义连接用于 fidelity-utility 联合分析)

用法 (仓库根目录): uv run python experiments/analysis/analyze_downstream.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

RESULTS = ROOT / "experiments" / "results"
_DOWN_PATH = RESULTS / "downstream_raw.csv"
if not _DOWN_PATH.exists():
    raise SystemExit(f"结果文件不存在: {_DOWN_PATH}\n先运行 experiments/run_downstream.py (或 run_all.py) 生成结果。")
down = pd.read_csv(_DOWN_PATH)
down = down[down["status"] == "ok"].copy()
_FID_PATH = RESULTS / "baselines_raw.csv"
if not _FID_PATH.exists():
    raise SystemExit(f"结果文件不存在: {_FID_PATH}\n先运行 experiments/run_baselines.py (或 run_all.py) 生成结果。")
fid = pd.read_csv(_FID_PATH)
fid = fid[fid["status"] == "ok"].copy()

DS_ORDER = ["Adult", "Credit", "Bank", "Heart", "Australian",
            "Abalone", "Letter", "Breast", "Wine", "Spam"]
PRIMARY = {"binary": "ds_auc", "multiclass": "ds_f1", "regression": "ds_r2"}

down["_prim"] = down["task"].map(PRIMARY)
down["_prim_val"] = down.apply(lambda r: r[r["_prim"]], axis=1)

imp = down[down["method"] != "Oracle"].copy()
imp["_rank"] = imp.groupby(["dataset", "mechanism", "ratio", "seed"])["_prim_val"].rank(ascending=False)
oracle = down[down["method"] == "Oracle"]

print(f"rows: {len(down)} (Oracle {len(oracle)}) | combos: {down.groupby(['dataset', 'mechanism', 'ratio', 'seed']).ngroups}")

# %%
# 1. 主表
print("\n=== 下游效用主表 (填补方法间名次; Oracle 为无缺失上限) ===")
print(f"Oracle: AUC {oracle['ds_auc'].mean():.3f} | macroF1 {oracle['ds_f1'].mean():.3f} "
      f"| R2 {oracle['ds_r2'].mean():.3f}")
agg = imp.groupby("method").agg(
    auc=("ds_auc", "mean"), acc=("ds_acc", "mean"), f1=("ds_f1", "mean"),
    r2=("ds_r2", "mean"), rank=("_rank", "mean"),
).sort_values("rank")
for name, r in agg.iterrows():
    def fmt(v):
        return f"{v:.3f}" if np.isfinite(v) else "  --"
    print(f"  {name:10s} AUC {fmt(r['auc'])}  Acc {fmt(r['acc'])}  F1 {fmt(r['f1'])}  "
          f"R2 {fmt(r['r2'])}  rank {r['rank']:.2f}")

# %%
# 2. 配对显著性 (组合内主指标; 全网格时每对 750 配对)
print("\n=== 配对 Wilcoxon (主指标: binary=AUC, multiclass=macroF1, regression=R2) ===")
piv = imp.pivot_table(index=["dataset", "mechanism", "ratio", "seed"], columns="method", values="_prim_val")
for a, b in [("MICL", "MIWAE"), ("MICL", "ReMasker"), ("MICL", "MICE_RF"),
             ("MICL", "KNN"), ("MIWAE", "ReMasker")]:
    both = piv[[a, b]].dropna()
    wins = int((both[a] > both[b]).sum())
    _, p = wilcoxon(both[a], both[b])
    print(f"  {a:>7s} vs {b:<8s}: win {wins:3d}/{len(both)} | p={p:.2e}")

# %%
# 3. 保真度-效用联合分析 (名义连接: 同数据集/机制/缺失率/种子/方法)
fid_k = fid[["dataset", "mechanism", "ratio", "seed", "method", "nrmse"]].copy()
merged = imp.merge(fid_k, on=["dataset", "mechanism", "ratio", "seed", "method"], how="left").dropna(subset=["nrmse"])

mmean = merged.groupby("method").agg(nrmse=("nrmse", "mean"), util=("_prim_val", "mean"))
rho_m, p_m = spearmanr(mmean["nrmse"], mmean["util"])
print("\n=== 保真度 <-> 效用 联合分析 ===")
print(f"  方法级 ({len(mmean)} 方法均值): Spearman(NRMSE, utility) = {rho_m:.3f} (p={p_m:.2f})  [负 = 保真度越好效用越好]")
corrs = []
for _, g in merged.groupby(["dataset", "mechanism", "ratio", "seed"]):
    if g["method"].nunique() >= 6:
        rho, _ = spearmanr(g["nrmse"], g["_prim_val"])
        corrs.append(rho)
corrs = np.array(corrs)
print(f"  组合级: {len(corrs)} 组合, 跨方法 Spearman 均值 {np.nanmean(corrs):.3f}, "
      f"其中负相关组合 {np.mean(corrs < 0):.0%}")

# %%
# 4. Oracle 保持率 (以 Zero 为地板, 分任务类)
print("\n=== Oracle 保持率 ((method - Zero) / (Oracle - Zero), 越高越好) ===")
for label, tasks in [("classification", ["binary", "multiclass"]), ("regression", ["regression"])]:
    sub = imp[imp["task"].isin(tasks)]
    orc = down[(down["method"] == "Oracle") & (down["task"].isin(tasks))]["_prim_val"].mean()
    zero = sub[sub["method"] == "Zero"]["_prim_val"].mean()
    pm = sub.groupby("method")["_prim_val"].mean().sort_values(ascending=False)
    print(f"  --- {label} (Oracle {orc:.3f} / Zero {zero:.3f}) ---")
    for m, v in pm.items():
        print(f"    {m:10s} {v:.4f} | retention {(v - zero) / (orc - zero):+.0%}")

# %%
# 5. MICL 逐数据集下游名次
print("\n=== MICL 下游逐数据集名次 (填补方法间, 主指标逐运行均值) ===")
for ds in DS_ORDER:
    sub = imp[imp["dataset"] == ds]
    means = sub.groupby("method")["_prim_val"].mean()
    mv = means.get("MICL", np.nan)
    if not np.isfinite(mv):
        continue
    rank = int((means.drop(index="MICL") > mv).sum()) + 1
    best = means.drop(index="MICL").idxmax()
    print(f"  {ds:11s} MICL {mv:.3f} rank {rank}/{len(means)} | best: {best} {means.max():.3f}")
