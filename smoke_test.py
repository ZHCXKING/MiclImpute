# %%
"""
端到端冒烟测试 (smoke_test.py)
覆盖: 数据集加载 -> 缺失机制注入 -> TabularCoder 往返 -> 基线填补器 ->
ViewGenerator 五种视图模式 -> MICLImputer 完整训练/推断/不确定性 -> 指标计算

运行 (仓库根目录): uv run python smoke_test.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src import (
    ViewGenerator,
    compute_metrics,
    evaluate_uncertainty,
    get_imputer,
    inject_missingness,
    load_dataset,
    set_seed,
)
from src import TabularCoder

QUICK_DEEP_EPOCHS = 15


# %%
def main() -> None:
    set_seed(42)
    df, y, cats, nums, meta = load_dataset("Heart", return_target=True)
    tr, te = df.iloc[:200].reset_index(drop=True), df.iloc[200:].reset_index(drop=True)
    print(f"[1] Heart 加载: {df.shape}, cat={len(cats)}, num={len(nums)}")

    clean = df.copy()
    coder0 = TabularCoder(cats, nums).fit(clean)
    back = coder0.decode(coder0.encode(clean))
    num_ok = np.allclose(back[nums].to_numpy(), clean[nums].to_numpy())
    cat_ok = (back[cats].fillna(-1).to_numpy() == clean[cats].fillna(-1).to_numpy()).all()
    assert num_ok and cat_ok, "TabularCoder 编解码往返失败"
    print("[2] TabularCoder 往返: OK")

    tr_m, _ = inject_missingness(tr, 0.2, "MCAR", seed=1, return_mask=True)
    te_m, ev = inject_missingness(te, 0.2, "MCAR", seed=2, return_mask=True)
    print(f"[3] 缺失注入: MCAR 实际缺失率 {ev.values.mean():.3f}")

    coder = TabularCoder(cats, nums).fit(tr_m)
    tr_e, te_e = coder.encode(tr_m), coder.encode(te_m, extend=True)

    for name, kw in [
        ("Median", {}),
        ("KNN", {}),
        ("MICE_NB", {}),
        ("MICE_RF", {}),
        ("ReMasker", {"epochs": QUICK_DEEP_EPOCHS}),
    ]:
        t0 = time.time()
        imp = get_imputer(name, seed=1, **kw)
        m = compute_metrics(te, coder.decode(imp.fit(tr_e).transform(te_e)), ev, cats, nums)
        print(f"[4] 基线 {name:8s}: NRMSE {m['NRMSE']:.3f} | F1 {m['F1']:.3f} | {time.time()-t0:.1f}s")

    # %%
    enc = tr_e
    obs = np.ones(enc.shape, dtype=bool)
    for pos, col in enumerate(enc.columns):
        obs[:, pos] = enc[col].to_numpy() >= 1 if col in cats else enc[col].notna().to_numpy()
    for vt in ["mice", "hetero", "bootstrap", "cutmix", "noise"]:
        vg = ViewGenerator(view_type=vt, K=3, seed=42)
        views, U = vg.generate(enc, cats, nums)
        views_t, U_t = vg.transform_views(te_e, cats, nums)
        assert all(not v.isna().any().any() for v in views)
        assert (U.values[obs] == 0).all(), "观测格分歧应为 0"
        assert all(not v.isna().any().any() for v in views_t)
        print(f"[5] ViewGenerator {vt:10s}: {len(views)} 视图 | 缺失格分歧均值 {U.values[~obs].mean():.3f}")

    # %%
    from src import MICLImputer

    t0 = time.time()
    micl = MICLImputer(
        sparse_features=cats, dense_features=nums,
        view_type="mice", K=3, epochs=30, verbose=False, seed=42,
    )
    micl.fit(tr_m)
    imputed, unc = micl.transform(te_m, return_uncertainty=True)
    m = compute_metrics(te, imputed, ev, cats, nums)
    print(f"[6] MICLImputer: NRMSE {m['NRMSE']:.3f} | F1 {m['F1']:.3f} | {time.time()-t0:.1f}s")

    miss_mask = ev.copy()
    unc_vals = unc.to_numpy()[miss_mask.to_numpy()]
    assert not np.isnan(unc_vals).any(), "缺失格不确定性不应为 NaN"

    # 观测格不确定性应为 NaN (按 MICL 编码语义: 未见类别值 -> 0 即视为未观测)
    enc_te = micl.coder_.encode(te_m)
    obs_te = np.ones(enc_te.shape, dtype=bool)
    for pos, col in enumerate(enc_te.columns):
        s = enc_te[col]
        obs_te[:, pos] = s.to_numpy() >= 1 if col in cats else s.notna().to_numpy()
    assert np.isnan(unc.to_numpy()[obs_te]).all(), "观测格不确定性应为 NaN"

    uq = evaluate_uncertainty(te, imputed, unc, miss_mask, cats, nums)
    print(f"[7] 不确定性: 缺失格均值 {np.nanmean(unc_vals):.3f} | "
          f"Num Spearman {uq.get('Num_Unc_Spearman', float('nan')):.3f} | "
          f"Cat Spearman {uq.get('Cat_Unc_Spearman', float('nan')):.3f}")
    print("\n冒烟测试全部通过。")


# %%
if __name__ == "__main__":
    main()
