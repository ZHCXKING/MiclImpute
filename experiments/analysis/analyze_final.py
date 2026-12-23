# %%
"""
v3.1 正式结果最终分析: 全局头条 / 配对显著性 / v3->v3.1 逐数据集消融 / #1 盘点 / 不确定性校准 / MCAR 缺失率敏感性。

数据:
- experiments/results/baselines_raw.csv            (主表只取缺失率 0.3: 全量重跑后 2100 行 = 13 基线 x 150 + MICL v3.1 x 150, 全方法 wd/tv 覆盖; 第 6 节按机制 x 缺失率(0.1-0.5)另行汇总敏感性; 重跑完成前的旧 12 方法文件同样可运行, 缺失方法自动跳过)
- v3 对照 (CatW 消融): 优先 `baselines_raw_micl_v3_backup.csv` 历史备份档; 该档已删除时
  回退读取 `ablation_raw.csv` 的 `no_catw` 配置 (= v3, 当前实现的同代码配对, 取 0.3 切片);
  两者皆无时第 3 节与校准对照自动跳过, 不报错。

用法 (仓库根目录): uv run python experiments/analysis/analyze_final.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = ROOT / "experiments" / "results"
_FID_PATH = RESULTS / "baselines_raw.csv"
if not _FID_PATH.exists():
    raise SystemExit(f"结果文件不存在: {_FID_PATH}\n先运行 experiments/run_baselines.py (或 run_all.py) 生成结果。")
df = pd.read_csv(_FID_PATH)
df = df[df["status"] == "ok"].copy()
df_all = df.copy()
if "ratio" in df.columns:  # 主表 (第 1-5 节) 只使用正式缺失率 0.3; 其余缺失率仅供第 6 节敏感性
    df = df[np.isclose(df["ratio"].astype(float), 0.3)].copy()
# v3 对照 (CatW 消融) 的自适应来源: 历史备份档 -> 消融网格 no_catw (同代码配对) -> 跳过
V3_PATH = RESULTS / "baselines_raw_micl_v3_backup.csv"
if V3_PATH.exists():
    v3 = pd.read_csv(V3_PATH)
    v3 = v3[v3["status"] == "ok"].copy()
    v3_src = "backup csv"
else:
    _abl_path = RESULTS / "ablation_raw.csv"
    if _abl_path.exists():
        v3 = pd.read_csv(_abl_path)
        v3 = v3[(v3["status"] == "ok") & (v3["config"] == "no_catw")].copy()
        if "ratio" in v3.columns:
            v3 = v3[np.isclose(v3["ratio"].astype(float), 0.3)]
        v3_src = "ablation no_catw (ratio 0.3)"
    else:
        v3 = pd.DataFrame()
        v3_src = "none"

DS_ORDER = ["Adult", "Credit", "Bank", "Heart", "Australian",
            "Abalone", "Letter", "Breast", "Wine", "Spam"]
MECHS = ["MCAR", "MAR", "MNAR"]
METRICS = {"nrmse": "min", "mae": "min", "f1": "max", "accuracy": "max"}

print(f"rows: {len(df)} | MICL(v3.1): {int((df['method'] == 'MICL').sum())} | v3 backup: {len(v3)}")


# %%
def micl_rank(means: pd.Series, metric: str) -> int:
    """MICL 在给定 (method -> mean) 序列中的名次; 无值返回 -1。"""
    mv = means.get("MICL", np.nan)
    if not np.isfinite(mv):
        return -1
    others = means.drop(index="MICL", errors="ignore")
    if METRICS[metric] == "min":
        return int((others < mv).sum()) + 1
    return int((others > mv).sum()) + 1


# %% 1. 全局头条
N_METHODS = df["method"].nunique()
print(f"\n=== GLOBAL ({N_METHODS} methods) ===")
for metric in METRICS:
    means = df.groupby("method")[metric].mean()
    mv = means.get("MICL", np.nan)
    r = micl_rank(means, metric)
    others = means.drop(index="MICL")
    best_name = others.idxmin() if METRICS[metric] == "min" else others.idxmax()
    best_v = others.min() if METRICS[metric] == "min" else others.max()
    print(f"{metric:>9s}: MICL {mv:.3f}  rank {r}/{N_METHODS} | best baseline: {best_name} {best_v:.3f}")

# 平均名次 (与 run_baselines.print_summary 同口径)
df["_rank_num"] = df.groupby(["dataset", "mechanism", "seed"])["nrmse"].rank()
df["_rank_cat"] = df.groupby(["dataset", "mechanism", "seed"])["f1"].rank(ascending=False)
df["_rank_avg"] = df[["_rank_num", "_rank_cat"]].mean(axis=1)
rt = df.groupby("method")["_rank_avg"].mean().sort_values()
print("\n=== rank_avg (print_summary formula) ===")
for m, v in rt.items():
    print(f"  {m:10s} {v:.2f}")

# %%
# 2. 配对显著性
print("\n=== Paired Wilcoxon: MICL v3.1 vs baselines ===")
piv_n = df.pivot_table(index=["dataset", "mechanism", "seed"], columns="method", values="nrmse")
piv_f = df.pivot_table(index=["dataset", "mechanism", "seed"], columns="method", values="f1")
piv_r = df.pivot_table(index=["dataset", "mechanism", "seed"], columns="method", values="_rank_avg")
for opp in ["MIWAE", "MICE_RF", "ReMasker", "OTImpute", "KNN", "MICE_NB", "GAIN", "DiffPuter", "MissDDIM"]:
    if opp not in piv_n.columns or opp not in piv_f.columns or opp not in piv_r.columns:
        continue  # 该方法尚不在当前结果 CSV 中 (如全量重跑完成前的旧文件)
    bn = piv_n[["MICL", opp]].dropna()
    _, p_n = wilcoxon(bn["MICL"], bn[opp])
    bf = piv_f[["MICL", opp]].dropna()
    _, p_f = wilcoxon(bf["MICL"], bf[opp])
    br = piv_r[["MICL", opp]].dropna()
    _, p_r = wilcoxon(br["MICL"], br[opp])
    print(f"vs {opp:8s}: NRMSE win {int((bn['MICL'] < bn[opp]).sum()):3d}/150 (p={p_n:.1e}) | "
          f"F1 win {int((bf['MICL'] > bf[opp]).sum()):3d}/{len(bf)} (p={p_f:.1e}) | "
          f"rank win {int((br['MICL'] < br[opp]).sum()):3d}/150 (p={p_r:.1e})")

# %%
# 3. v3 -> v3.1 逐数据集消融
print(f"\n=== v3 -> v3.1 per-dataset (15-run means) [v3 source: {v3_src}] ===")
if len(v3):
    cols = ["nrmse", "f1", "accuracy", "unc_spearman_cat"]
    for ds in DS_ORDER:
        a = v3[v3["dataset"] == ds]
        b = df[(df["dataset"] == ds) & (df["method"] == "MICL")]
        if not len(b) or not len(a):
            continue
        line = f"{ds:11s}"
        for c in cols:
            va, vb = a[c].mean(), b[c].mean()
            line += f"  {c[:8]}:{va:.3f}->{vb:.3f}({vb - va:+.3f})"
        print(line)
else:
    print("  (v3 对照数据缺失: 备份档已删除且 ablation_raw.csv 尚未生成, 跳过)")

# %%
# 4. #1 盘点
print("\n=== MICL v3.1 per-dataset ranks ===")
firsts = {m: 0 for m in METRICS}
for ds in DS_ORDER:
    sub = df[df["dataset"] == ds]
    cells = []
    for metric in METRICS:
        means = sub.groupby("method")[metric].mean()
        r = micl_rank(means, metric)
        if r == 1:
            firsts[metric] += 1
        cells.append(f"{metric[:4]}:#{r:<2d}" if r > 0 else f"{metric[:4]}:-- ")
    print(f"{ds:11s} " + " ".join(cells))
print("dataset-level #1:", firsts)

combo_first = {m: 0 for m in METRICS}
combo_total = {m: 0 for m in METRICS}
for ds in DS_ORDER:
    for mech in MECHS:
        sub = df[(df["dataset"] == ds) & (df["mechanism"] == mech)]
        for metric in METRICS:
            means = sub.groupby("method")[metric].mean()
            r = micl_rank(means, metric)
            if r < 0:
                continue
            combo_total[metric] += 1
            if r == 1:
                combo_first[metric] += 1
print("combo-level #1 (count/evaluated):",
      {m: f"{combo_first[m]}/{combo_total[m]}" for m in METRICS})

# %%
# 5. 分机制全局名次 + 不确定性校准
print("\n=== per-mechanism MICL global rank ===")
for mech in MECHS:
    sub = df[df["mechanism"] == mech]
    cells = []
    for metric in METRICS:
        means = sub.groupby("method")[metric].mean()
        r = micl_rank(means, metric)
        mv = means.get("MICL", np.nan)
        cells.append(f"{metric[:4]}:#{r}({mv:.3f})" if r > 0 else f"{metric[:4]}:--")
    print(f"{mech:5s} " + "  ".join(cells))

micl_new = df[df["method"] == "MICL"]
print("\n=== uncertainty calibration v3 -> v3.1 ===")
if len(v3):
    for c in ["unc_spearman_num", "unc_spearman_cat"]:
        print(f"  {c}: {v3[c].mean():.3f} -> {micl_new[c].mean():.3f} ({micl_new[c].mean() - v3[c].mean():+.3f})")
else:
    print("  (v3 对照数据缺失, 跳过)")

# %%
# 6. 缺失率敏感性 (每种机制 x 每个缺失率单独成行; 主表 0.3 与此处 0.3 行同源可对照)
print("\n=== missing-ratio sensitivity by mechanism (MICL rank/value per ratio) ===")
for mech in MECHS:
    sens = df_all[df_all["mechanism"] == mech] if "mechanism" in df_all.columns else df_all
    for ratio in sorted(sens["ratio"].astype(float).unique()):
        sub = sens[np.isclose(sens["ratio"].astype(float), ratio)]
        line = f"{mech} ratio {ratio:.1f} (n={len(sub)}):"
        for metric in METRICS:
            means = sub.groupby("method")[metric].mean()
            r = micl_rank(means, metric)
            mv = means.get("MICL", np.nan)
            line += f"  {metric[:4]}:#{r}({mv:.3f})" if r > 0 else f"  {metric[:4]}:-- "
        print(line)
