# %%
r"""
GPU (PyTorch) 极端随机树回归器 (TorchExtraTreesRegressor)
算法对齐 sklearn.ensemble.ExtraTreesRegressor (splitter='random', bootstrap=False):
- 每棵树使用全部样本; 每个节点为每个特征在该节点 [min, max] 区间内均匀抽取一个随机切分阈值
- 切分准则: 方差削减 SSE_parent - SSE_left - SSE_right 最大化 (左右 SSE 均从数据独立聚合,
  右侧不可用恒等式 SSE_node - SSE_left 推出, 否则增益恒为 0)
- 约束: min_samples_leaf / min_samples_split / max_depth; 无有效切分的节点成为叶 (叶值=节点均值)
- 预测: 逐层游走 (X <= t -> 左子, 否则右子), 森林输出为各树平均

实现要点 (性能):
- 全森林单次逐层构建: B 棵树在同一批 scatter 中并行, 无逐树 Python 循环
- 冻结样本路由到每层的 trash 槽位, 全程无 boolean-mask 索引与 .any() 同步, 避免 CPU-GPU 往返
- 按 (chunk_trees x n x d) 元素预算分块, 控制 (B,n,d) 中间张量峰值显存约 0.5 GB
- 兼容 sklearn 的 clone() 与 IterativeImputer 的 fit/predict 调用约定 (继承 BaseEstimator/RegressorMixin)
- 数值: 聚合全程 float64 (切分增益判定精度优先)

已知与 sklearn 的无规范差异: 并列最优切分的选取顺序可能不同 (随机阈值的浮点实现差异)
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin

from ..utils import get_device

# 每层树结构 (按 chunk 批量堆叠): (best_f, best_t, leaf, leaf_val) — 形状 (C, 2^depth + 1)
_LevelT = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# (chunk 树数 x n x d) 的元素预算 (~128MB/张 float64, 层内峰值约 0.5GB)
_MAX_LEVEL_ELEMENTS = 16 * 1024 * 1024


# %%
class TorchExtraTreesRegressor(BaseEstimator, RegressorMixin):
    """在 GPU 上全森林并行、逐层向量化构建的极端随机树回归器"""

    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: Optional[int] = 10,
        min_samples_leaf: int = 2,
        min_samples_split: int = 2,
        random_state: Any = None,
        device: Optional[str] = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.device = device

    # %%
    def fit(self, X, y):
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64).reshape(-1)
        dev = get_device(self.device)
        if Xa.shape[0] == 0:
            self._chunks: List[List[_LevelT]] = []
            self._chunk_sizes: List[int] = []
            self.n_features_in_ = Xa.shape[1]
            return self

        Xg = torch.as_tensor(Xa, device=dev)
        yg = torch.as_tensor(ya, device=dev)
        n, d = Xg.shape

        # max_depth=None 时按 min_samples_leaf 约束下的最大可分裂深度封顶
        depth = self.max_depth
        if depth is None:
            depth = int(np.ceil(np.log2(max(n, 4)))) + 1
        depth = max(1, min(int(depth), 30))

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(self.random_state) if self.random_state is not None else 0)

        B = max(1, int(self.n_estimators))
        chunk = max(1, min(B, _MAX_LEVEL_ELEMENTS // max(1, n * d)))

        self._chunks = []
        self._chunk_sizes = []
        b_left = B
        while b_left > 0:
            c = min(chunk, b_left)
            self._chunks.append(self._fit_forest_chunk(Xg, yg, gen, depth, c))
            self._chunk_sizes.append(c)
            b_left -= c
        self.n_features_in_ = d
        return self

    # %%
    def _fit_forest_chunk(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        gen: torch.Generator,
        depth: int,
        C: int,
    ) -> List[_LevelT]:
        """一次构建 C 棵树: node 状态形状 (C, n), trash 槽位吸收已冻结样本"""
        n, d = X.shape
        dev = X.device
        msl = max(1, int(self.min_samples_leaf))
        msp = max(2, int(self.min_samples_split))

        feat_ar = torch.arange(d, device=dev)
        tree_ar = torch.arange(C, device=dev)
        X3 = X.unsqueeze(0).expand(C, n, d)  # 树维广播视图 (按需物化)
        y_sq = y * y
        node = torch.zeros(C, n, dtype=torch.long, device=dev)
        levels: List[_LevelT] = []

        for dep in range(depth):
            n_slots = 1 << dep
            slots = n_slots + 1
            sn = tree_ar[:, None] * slots + node  # (C, n) 树 x 槽 的平铺索引

            # 节点级聚合
            ones_src = torch.ones(C * n, dtype=torch.float64, device=dev)
            y_src = y.unsqueeze(0).expand(C, n).reshape(-1)
            ysq_src = y_sq.unsqueeze(0).expand(C, n).reshape(-1)
            cnt = torch.zeros(C * slots, dtype=torch.float64, device=dev).scatter_add_(0, sn.reshape(-1), ones_src)
            ssum = torch.zeros(C * slots, dtype=torch.float64, device=dev).scatter_add_(0, sn.reshape(-1), y_src)
            qsum = torch.zeros(C * slots, dtype=torch.float64, device=dev).scatter_add_(0, sn.reshape(-1), ysq_src)
            sse = qsum - ssum * ssum / cnt.clamp_min(1.0)

            # (树, 节点, 特征) 平铺索引与每特征随机阈值
            flat_idx = (sn.unsqueeze(2) * d + feat_ar.view(1, 1, d)).reshape(-1)  # (C*n*d)
            X_src = X3.reshape(-1)
            mn = torch.full((C * slots * d,), float("inf"), dtype=torch.float64, device=dev)
            mn.scatter_reduce_(0, flat_idx, X_src, reduce="amin", include_self=False)
            mx = torch.full((C * slots * d,), float("-inf"), dtype=torch.float64, device=dev)
            mx.scatter_reduce_(0, flat_idx, X_src, reduce="amax", include_self=False)
            pos_range = mx > mn
            thr = mn + torch.rand(C * slots * d, generator=gen, device=dev, dtype=torch.float64) * (mx - mn)
            thr = torch.where(pos_range, thr, torch.zeros_like(thr))

            # 左侧 (X <= thr) 独立聚合
            t_g = thr[flat_idx].view(C, n, d)
            go_left = (X3 <= t_g).to(torch.float64).reshape(-1)
            y_rep = y.unsqueeze(0).unsqueeze(2).expand(C, n, d).reshape(-1)
            ysq_rep = y_sq.unsqueeze(0).unsqueeze(2).expand(C, n, d).reshape(-1)
            cnt_l = torch.zeros(C * slots * d, dtype=torch.float64, device=dev).scatter_add_(0, flat_idx, go_left)
            ssum_l = torch.zeros(C * slots * d, dtype=torch.float64, device=dev).scatter_add_(0, flat_idx, go_left * y_rep)
            qsum_l = torch.zeros(C * slots * d, dtype=torch.float64, device=dev).scatter_add_(0, flat_idx, go_left * ysq_rep)
            sse_l = qsum_l - ssum_l * ssum_l / cnt_l.clamp_min(1.0)

            # 右侧从 (节点总量 - 左侧) 独立聚合 (勿用 SSE_node - SSE_left 恒等式)
            cnt_l2 = cnt_l.view(C, slots, d)
            sse_l2 = sse_l.view(C, slots, d)
            cnt_r2 = cnt.view(C, slots, 1) - cnt_l2
            ssum_r2 = ssum.view(C, slots, 1) - ssum_l.view(C, slots, d)
            qsum_r2 = qsum.view(C, slots, 1) - qsum_l.view(C, slots, d)
            sse_r2 = qsum_r2 - ssum_r2 * ssum_r2 / cnt_r2.clamp_min(1.0)

            gain = sse.view(C, slots, 1) - sse_l2 - sse_r2
            valid = (
                (cnt_l2 >= msl)
                & (cnt_r2 >= msl)
                & (cnt.view(C, slots, 1) >= msp)
                & pos_range.view(C, slots, d)
            )
            valid.view(C * slots, d)[tree_ar * slots + n_slots, :] = False  # trash 槽永不分裂
            gain = torch.where(valid, gain, torch.full_like(gain, float("-inf")))

            best_gain, best_f = gain.view(C * slots, d).max(dim=1)
            has_split = best_gain > float("-inf")
            best_t = thr.view(C * slots, d).gather(1, best_f.unsqueeze(1)).squeeze(1)
            leaf_val = ssum / cnt.clamp_min(1.0)
            levels.append(
                (
                    best_f.view(C, slots),
                    best_t.view(C, slots),
                    (~has_split).view(C, slots),
                    leaf_val.view(C, slots),
                )
            )

            # 下沉: 可切分节点中的样本进入子层, 其余路由到下一层 trash 槽
            f_sel = best_f[sn.reshape(-1)].view(C, n)
            t_sel = best_t[sn.reshape(-1)].view(C, n)
            x_sel = X3.gather(2, f_sel.unsqueeze(2)).squeeze(2)
            go_right = (x_sel > t_sel).to(torch.long)
            child = node * 2 + go_right
            trash_next = torch.full_like(node, 1 << (dep + 1))
            node = torch.where(has_split[sn.reshape(-1)].view(C, n), child, trash_next)

        # 深度用尽: 剩余活跃样本所在节点全部成叶 (含 trash 槽, 预测游走不会访问)
        n_slots_f = 1 << depth
        slots_f = n_slots_f + 1
        sn = tree_ar[:, None] * slots_f + node
        ones_src = torch.ones(C * n, dtype=torch.float64, device=dev)
        y_src = y.unsqueeze(0).expand(C, n).reshape(-1)
        cnt = torch.zeros(C * slots_f, dtype=torch.float64, device=dev).scatter_add_(0, sn.reshape(-1), ones_src)
        ssum = torch.zeros(C * slots_f, dtype=torch.float64, device=dev).scatter_add_(0, sn.reshape(-1), y_src)
        leaf_val = ssum / cnt.clamp_min(1.0)
        levels.append(
            (
                torch.zeros(C, slots_f, dtype=torch.long, device=dev),
                torch.zeros(C, slots_f, dtype=torch.float64, device=dev),
                torch.ones(C, slots_f, dtype=torch.bool, device=dev),
                leaf_val.view(C, slots_f),
            )
        )
        return levels

    # %%
    def _predict_chunk(self, X: torch.Tensor, levels: List[_LevelT]) -> torch.Tensor:
        """批量游走 C 棵树, 返回 (C, n) 各树预测"""
        C = levels[0][0].shape[0]
        n = X.shape[0]
        dev = X.device
        X3 = X.unsqueeze(0).expand(C, n, d := X.shape[1])
        node = torch.zeros(C, n, dtype=torch.long, device=dev)
        done = torch.zeros(C, n, dtype=torch.bool, device=dev)
        val = torch.zeros(C, n, dtype=torch.float64, device=dev)

        for best_f, best_t, leaf, leaf_val in levels:
            lf = torch.gather(leaf, 1, node)
            newly = lf & ~done
            val = torch.where(newly, torch.gather(leaf_val, 1, node), val)
            done = done | lf

            f_sel = torch.gather(best_f, 1, node)
            t_sel = torch.gather(best_t, 1, node)
            x_sel = X3.gather(2, f_sel.unsqueeze(2)).squeeze(2)
            go_right = (x_sel > t_sel).to(torch.long)
            node = torch.where(done, node, node * 2 + go_right)

        return val

    def predict(self, X):
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.shape[0] == 0 or not getattr(self, "_chunks", None):
            return np.zeros(Xa.shape[0], dtype=np.float64)
        dev = get_device(self.device)
        Xg = torch.as_tensor(Xa, device=dev)
        n = Xg.shape[0]
        total = torch.zeros(n, dtype=torch.float64, device=dev)
        n_trees = 0
        for chunk_levels in self._chunks:
            total += self._predict_chunk(Xg, chunk_levels).sum(dim=0)
            n_trees += chunk_levels[0][0].shape[0]
        return (total / max(1, n_trees)).cpu().numpy().astype(np.float64)
