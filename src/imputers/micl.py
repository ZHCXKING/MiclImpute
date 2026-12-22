# %%
r"""
多视图插补对比学习填补器 (MICLImputer) —— 论文主模型
流程:
1. 内部 TabularCoder 在原始 (未编码) masked DataFrame 上拟合与编码;
2. ViewGenerator 生成 K 个先验完整化视图 + 单元格级分歧矩阵 U;
3. 骨干网络逐特征 token 化: 数值列 = 逐特征向量编码 (w_j * x + b_j + 门控 MLP(m, u),
   对齐 ReMasker 的逐特征线性编码, 消除共享标量 MLP 的容量瓶颈);
   类别列 = 单表偏移 Embedding + 共享融合层; Transformer 编码器聚合特征间上下文;
4. 训练目标:
   - lambda_rec: 观测格二次掩码的重构损失 (数值 MSE + 类别 CE) —— 去噪自监督;
      (固定概率 mask_ratio 的均匀重掩码);
   - lambda_cons: 原缺失格向视图共识分布的对齐损失, 逐格按 exp(-U) 加权
     (数值列 = 视图聚合锚点, consensus_agg='median' 默认 —— 中位数聚合天然剔除离群视图,
     消融验证: Spam-MNAR 1.95->1.65 且好场景 F1 反升; 类别列 = 视图经验分布的软目标 CE,
     默认按双掩码留出法测得的逐列视图可靠度加权 (cat_view_weighting, seed-99 配对
     验证 dF1 +0.017 / dNRMSE -0.012 且零数据集回退; False 回退均匀 1/K 投票);
     λ_cons 随 epoch 线性退火 lambda_cons -> lambda_cons_end: 先学共识锚点,
     后松开约束让去噪信号精修超越先验 (消融验证: 大小数据集均受益);
     valid_frac 默认 0 —— 小数据上的内切验证早停信号过噪会过早终止退火,
     需要早停时显式传入 valid_X;
   - lambda_cl:   跨视图方差加权的实例级 InfoNCE (同一行跨 K 个视图为正样本对),
     行权重 w = exp(-Var_v(z)) 归一化 —— 压低高分歧样本对的梯度干扰;
   默认视图 view_type='hetero', K=3 (MICE_NB + MICE_RF + KNN): 消融显示轻量 epoch 的
   深度视图 (GAIN/MIWAE@50ep) 会污染数值锚点与类别投票, 异构强视图则在纯数值数据集
   (Letter -0.11 NRMSE) 与混合数据集上稳定收益;
5. 推理: 每视图单次前向、不重掩码; 显式屏蔽类别 logit 0 (缺失 token 永不输出);
6. 不确定性: 缺失数值格 = 跨视图集成预测 std (乘回原始量纲), 缺失类别格
   = 平均预测分布的熵, 观测格 = NaN。
7. 工程 (seed-99 门控统计等价): 训练损失把 K 个视图拼接为单批 (K*B) 一次前向
   (Transformer 逐行独立, 损失代数不变), 训练循环内启用 TF32 (进出恢复全局标志,
   不影响同进程其他基线; 视图池/推理精度不变) —— RTX 3080 实测训练段 ~2.1x;
   bf16 autocast 经门控否决 (小 kernel 场景派发开销反而拖慢且漂移更大)。
"""
from __future__ import annotations

import copy
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import TabularCoder, get_device, set_seed
from ..views import ViewGenerator


# %%
class _MICLNet(nn.Module):
    """逐特征 token 化 + Transformer 编码 + 数值/类别双头 + 对比投影头

    GPU 纯净度设计: 位置索引/类别偏移/有效 logit 掩码全部 register_buffer (随 .to(device) 迁移,
    前向零次 CPU-GPU 往返); 类别侧共用单张 Embedding 表 (按列偏移索引) 与单个 padding 大头
    (按列切片取 logits), 避免逐类别列的 Python 小算子循环。
    """

    def __init__(
        self,
        cat_vocabs: List[int],   # 每个类别列的 vocab_size (含 0 号缺失 token)
        cat_pos: List[int],      # 类别列在 token 序列中的位置
        num_pos: List[int],      # 数值列位置
        n_cols: int,
        embed_dim: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.1,
        hidden_dim: int = 64,
        proj_dim: int = 32,
    ) -> None:
        super().__init__()
        self.n_cat = len(cat_vocabs)
        self.n_num = len(num_pos)
        self.V_max = max(cat_vocabs) if cat_vocabs else 0
        self.embed_dim = embed_dim

        self.register_buffer("pos_num_b", torch.tensor(num_pos, dtype=torch.long))
        self.register_buffer("pos_cat_b", torch.tensor(cat_pos, dtype=torch.long))
        offsets = np.concatenate([[0], np.cumsum(cat_vocabs)[:-1]]) if cat_vocabs else np.zeros(1)
        self.register_buffer("cat_offsets_b", torch.as_tensor(offsets, dtype=torch.long))
        if cat_vocabs:
            ar = torch.arange(self.V_max).unsqueeze(0)  # (1, V_max)
            vmask = torch.tensor(cat_vocabs).unsqueeze(1)  # (n_cat, 1)
            valid = (ar >= 1) & (ar < vmask)  # 排除 0 号缺失 token 与 padding 位
        else:
            valid = torch.zeros(0, 0, dtype=torch.bool)
        self.register_buffer("cat_valid_b", valid)

        self.cat_emb = nn.Embedding(max(1, int(sum(cat_vocabs))), embed_dim)
        self.cat_fuse = nn.Linear(embed_dim + 1, embed_dim)  # 类别列共享融合层
        if num_pos:
            # 数值列: 逐特征向量编码 (对齐 ReMasker 的 w_j*x+b_j) + 共享门控 MLP(m, u)
            self.num_w = nn.Parameter(torch.randn(1, len(num_pos), embed_dim) * 0.02)
            self.num_b = nn.Parameter(torch.zeros(1, len(num_pos), embed_dim))
            self.gate_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))
        else:
            self.num_w = None
        enc_layer = nn.TransformerEncoderLayer(
            embed_dim, n_heads, embed_dim * 2, dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.num_head = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        if self.n_cat:
            # 逐列独立权重 (block-diagonal), einsum 一次算全部类别列
            self.cat_head_w = nn.Parameter(torch.randn(self.n_cat, embed_dim, self.V_max) * 0.02)
            self.cat_head_b = nn.Parameter(torch.zeros(1, self.n_cat, self.V_max))
        else:
            self.cat_head_w = None
        self.proj_head = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, proj_dim))

    def forward(
        self, x: torch.Tensor, m: torch.Tensor, u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x/m/u: (B, D) 数值化特征值 (类别列为编码), 观测掩码, 先验分歧"""
        B, D = x.shape
        tokens = torch.zeros(B, D, self.embed_dim, device=x.device, dtype=x.dtype)

        if self.n_num:
            x_num = x[:, self.pos_num_b]  # (B, n_num)
            mu_u = torch.stack([m[:, self.pos_num_b], u[:, self.pos_num_b]], dim=2)  # (B, n_num, 2)
            tokens[:, self.pos_num_b] = (
                self.num_w * x_num.unsqueeze(-1) + self.num_b + self.gate_mlp(mu_u)
            ).to(tokens.dtype)  # autocast 下 Linear 出 bf16, 组装边界统一回 tokens 精度
        if self.n_cat:
            codes = x[:, self.pos_cat_b].long() + self.cat_offsets_b
            emb = self.cat_emb(codes)  # (B, n_cat, dim)
            uc = u[:, self.pos_cat_b].unsqueeze(2)
            tokens[:, self.pos_cat_b] = self.cat_fuse(torch.cat([emb, uc], dim=2)).to(tokens.dtype)

        h = self.norm(self.encoder(tokens))
        num_pred = self.num_head(h[:, self.pos_num_b]).squeeze(-1) if self.n_num else h.new_zeros(B, 0)
        if self.n_cat:
            hc = h[:, self.pos_cat_b]  # (B, n_cat, dim)
            cat_logits = torch.einsum("bkd,kde->bke", hc, self.cat_head_w) + self.cat_head_b
        else:
            cat_logits = h.new_zeros(B, 0, 0)
        z = self.proj_head(h.mean(dim=1))
        return num_pred, cat_logits, z


# %%
class MICLImputer:
    """
    多视图插补对比学习填补器 (独立于 BaseImputer 的编码空间流程)。
    注意: 与基线不同, 本类接收 **原始未编码** DataFrame —— 内部自建 TabularCoder,
    fit(train_mask) / transform(X) 均在原始特征空间上进行 (编码不对称约定见 AGENTS.md)。
    """

    def __init__(
        self,
        sparse_features: Optional[List[str]] = None,
        dense_features: Optional[List[str]] = None,
        view_type: str = "hetero",
        K: int = 3,
        mask_ratio: float = 0.4,
        embed_dim: int = 64,
        n_layers: int = 3,
        n_heads: int = 2,
        dropout: float = 0.1,
        proj_dim: int = 32,
        lambda_rec: float = 1.0,
        lambda_cons: float = 0.5,
        lambda_cons_end: float = 0.1,
        lambda_cl: float = 0.1,
        consensus_agg: str = "median",
        cat_view_weighting: bool = True,
        holdout_frac: float = 0.25,
        cat_weight_temp: float = 0.10,
        temperature: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 150,
        valid_frac: float = 0.0,
        verbose: bool = False,
        seed: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.name = "MICL"
        self.seed = seed
        self.is_fitted_ = False
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.view_type = view_type
        self.K = K
        self.mask_ratio = mask_ratio
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.proj_dim = proj_dim
        self.lambda_rec = lambda_rec
        self.lambda_cons = lambda_cons
        self.lambda_cons_end = lambda_cons_end
        self.lambda_cl = lambda_cl
        if consensus_agg not in ("mean", "median"):
            raise ValueError(f"未知 consensus_agg: {consensus_agg}，可选 'mean' 或 'median'")
        self.consensus_agg = consensus_agg
        self.cat_view_weighting = cat_view_weighting
        self.holdout_frac = holdout_frac
        self.cat_weight_temp = cat_weight_temp
        self.cat_view_w_: Optional[torch.Tensor] = None
        self.temperature = temperature
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.valid_frac = valid_frac
        self.verbose = verbose
        self.device = get_device(device)

    # %%
    def _encode_fit(self, train_mask: pd.DataFrame):
        self.coder_ = TabularCoder(self.sparse_features, self.dense_features)
        self.coder_.fit(train_mask)
        enc = self.coder_.encode(train_mask)
        self.cols_ = list(enc.columns)
        self.cat_cols_ = [c for c in self.coder_.categorical_cols if c in self.cols_]
        self.num_cols_ = [c for c in self.coder_.numerical_cols if c in self.cols_]
        self.cat_pos_ = [self.cols_.index(c) for c in self.cat_cols_]
        self.num_pos_ = [self.cols_.index(c) for c in self.num_cols_]
        self.cat_vocabs_ = [self.coder_.vocab_sizes[c] for c in self.cat_cols_]
        return enc

    @staticmethod
    def _obs_mask(enc: pd.DataFrame, cat_cols: List[str]) -> np.ndarray:
        M = np.ones((len(enc), enc.shape[1]), dtype=bool)
        for pos, col in enumerate(enc.columns):
            s = enc[col]
            if col in cat_cols:
                M[:, pos] = s.to_numpy() >= 1
            else:
                M[:, pos] = s.notna().to_numpy()
        return M

    def _tensors(self, enc: pd.DataFrame, U: Optional[pd.DataFrame]):
        dev = self.device
        M = torch.as_tensor(self._obs_mask(enc, self.cat_cols_), dtype=torch.float32, device=dev)
        X = torch.nan_to_num(
            torch.as_tensor(np.ascontiguousarray(enc.to_numpy(dtype=np.float32)), device=dev), nan=0.0
        )
        U_arr = (
            np.ascontiguousarray(U.to_numpy(dtype=np.float32))
            if U is not None
            else np.zeros((len(enc), enc.shape[1]), dtype=np.float32)
        )
        Ut = torch.as_tensor(U_arr, device=dev)
        return X, M, Ut

    # %%
    def _measure_cat_view_weights(self, enc: pd.DataFrame) -> Optional[torch.Tensor]:
        """双掩码留出法测量各视图在类别列上的逐列可靠度 (仅 cat_view_weighting=True):
        1. 隐藏每个类别列 holdout_frac 比例的观测格 (置 0 = 缺失 token);
        2. 临时 ViewGenerator 在双掩码矩阵上重新拟合 (视图未见过留出格真值, 无泄漏);
        3. 各视图对留出格的预测准确率 a[j, v] -> softmax(a / cat_weight_temp) 成逐列权重;
        4. 主视图仍拟合于原掩码矩阵, 权重只进入类别共识损失与类别推理聚合。
        留出准确率含视图拟合的采样噪声, 温度不宜过小 (默认 0.10)。"""
        rng = np.random.default_rng(self.seed)
        enc_hold = enc.copy()
        truth = []
        for col in self.cat_cols_:
            pos = self.cols_.index(col)
            s = enc[col]
            obs_pos = np.where(s.to_numpy() >= 1)[0]
            if len(obs_pos) == 0:
                truth.append((np.array([], dtype=int), np.array([])))
                continue
            n_hold = max(1, int(round(len(obs_pos) * self.holdout_frac)))
            chosen = rng.choice(obs_pos, size=n_hold, replace=False)
            enc_hold.iloc[chosen, pos] = 0
            truth.append((chosen, s.to_numpy()[chosen]))
        vg = ViewGenerator(view_type=self.view_type, K=self.K, seed=self.seed)
        views_hold, _ = vg.generate(enc_hold, self.cat_cols_, self.num_cols_)

        n_cat = len(self.cat_cols_)
        acc = np.full((n_cat, self.K), np.nan)
        for k, col in enumerate(self.cat_cols_):
            chosen, y_true = truth[k]
            if len(chosen) == 0:
                continue
            col_pos = self.cols_.index(col)
            for v, view in enumerate(views_hold):
                y_pred = np.round(view.iloc[chosen, col_pos].to_numpy(dtype=np.float64))
                acc[k, v] = float(np.mean(y_pred == y_true))
        w = np.full((n_cat, self.K), 1.0 / self.K, dtype=np.float64)
        for k in range(n_cat):
            if np.isnan(acc[k, 0]):
                continue  # 无留出格的列保持均匀
            e = np.exp((acc[k] - acc[k].max()) / self.cat_weight_temp)
            w[k] = e / e.sum()
        return torch.as_tensor(w, dtype=torch.float32, device=self.device)

    # %%
    def _draw_remask(self, m: torch.Tensor, gen) -> torch.Tensor:
        """在观测格上采样固定概率 mask_ratio 的均匀重掩码 (True = 被掩盖), GPU 无同步点"""
        obs = m.bool()
        return (torch.rand(m.shape, generator=gen, device=m.device) < self.mask_ratio) & obs

    # %%
    def _weighted_infonce(self, z: torch.Tensor) -> torch.Tensor:
        """跨视图方差加权的实例级 InfoNCE: 同一行跨 K 视图为正对, 其余为负对。
        z: (K, B, d) —— 各视图批前向的投影嵌入。"""
        K, B, _ = z.shape
        var = z.var(dim=0).mean(dim=1)  # 行级跨视图方差
        w = torch.exp(-var)
        w = w / w.mean().clamp_min(1e-8)  # 归一化为均值 1

        zf = F.normalize(z.reshape(K * B, -1), dim=1)
        sim = zf @ zf.T / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        row_id = torch.arange(B, device=z.device).repeat(K)
        view_id = torch.arange(K, device=z.device).repeat_interleave(B)
        pos = (row_id[:, None] == row_id[None, :]) & (view_id[:, None] != view_id[None, :])
        self_eye = torch.eye(K * B, dtype=torch.bool, device=z.device)

        log_denom = torch.logsumexp(sim.masked_fill(~self_eye, float("-inf")), dim=1)
        log_pos = torch.logsumexp(sim.masked_fill(~pos, float("-inf")), dim=1)
        loss = log_denom - log_pos  # = -log(正对 / 全体负对)
        w_rep = w.repeat(K)
        return (w_rep * loss).sum() / w_rep.sum()

    def _losses(self, net, x, m, u, views, gen, lam_cons: float) -> torch.Tensor:
        """一个 batch 的三部分损失: 重构 / 共识 / 对比 (全程无 CPU-GPU 同步点)。
        T2 批前向: K 个视图拼接为单批 (K*B) 一次前向 —— Transformer 逐行独立,
        损失代数与逐视图前向完全一致, kernel 启动次数 ÷K; 配合 fit 内的 TF32,
        RTX 3080 实测训练段 ~2.1x (seed-99 门控: 数据集级零回退)。"""
        B, D = x.shape
        K = self.K
        one = torch.ones_like(m)
        pos_num, pos_cat = net.pos_num_b, net.pos_cat_b
        # 视图无关量只算一次 (原逐视图循环内重复计算 K 次)
        miss_num = one[:, pos_num] - m[:, pos_num]
        miss_cat = one[:, pos_cat] - m[:, pos_cat]

        # K 个视图的重掩码一次采样 (行主序生成器流 == 逐视图顺序采样)
        rem = (torch.rand((K,) + m.shape, generator=gen, device=m.device)
               < self.mask_ratio) & m.bool()                      # (K, B, D)
        m_rep = m.unsqueeze(0).expand(K, B, D)
        m_in = torch.where(rem, torch.zeros_like(m_rep), m_rep)
        x_in = torch.where(rem, torch.zeros_like(views), views)    # (K, B, D)
        u_rep = u.unsqueeze(0).expand(K, B, D)

        num_pred, cat_logits, z = net(
            x_in.reshape(K * B, D), m_in.reshape(K * B, D), u_rep.reshape(K * B, D))
        num_pred = num_pred.view(K, B, -1)                         # (K, B, J)
        z = z.view(K, B, -1)                                       # (K, B, dz)
        rec_sum = rec_cnt = cons_sum = cons_cnt = x.new_zeros(())

        if net.n_num:
            # 重构: 观测格重掩码 (数值 MSE)
            sel = rem[:, :, pos_num].to(x.dtype)                   # (K, B, J)
            diff = (num_pred - views[:, :, pos_num]) ** 2
            rec_sum = rec_sum + (diff * sel).sum()
            rec_cnt = rec_cnt + sel.sum()
            # 共识: 原缺失格向视图共识对齐, 按 exp(-U) 加权
            # 聚合方式: median (默认, 对离群视图稳健) / mean
            agg_v = views[:, :, pos_num]                           # (K, B, J)
            target = (
                agg_v.median(dim=0).values if self.consensus_agg == "median"
                else agg_v.mean(dim=0)
            )                                                      # (B, J)
            wc = torch.exp(-u[:, pos_num]) * miss_num              # (B, J)
            cons_sum = cons_sum + (wc * (num_pred - target.unsqueeze(0)) ** 2).sum()
            cons_cnt = cons_cnt + wc.sum() * K
        if net.n_cat:
            # 类别重构: 各视图 logits 对自身视图编码的 CE (padding 大头展平)
            lg = cat_logits.view(K, B, net.n_cat, net.V_max)
            selc = rem[:, :, pos_cat].to(x.dtype)                  # (K, B, C)
            codes_v = views[:, :, pos_cat].long()                  # (K, B, C)
            ce_rec = F.cross_entropy(
                lg.reshape(K * B * net.n_cat, net.V_max),
                codes_v.reshape(-1), reduction="none",
            ).view(K, B, net.n_cat)
            rec_sum = rec_sum + (ce_rec * selc).sum()
            rec_cnt = rec_cnt + selc.sum()
            # 类别共识: 视图经验分布的软目标 CE (保留投票份额的校准信息);
            # cat_view_weighting=True 时按留出可靠度逐列加权 (softmax 行和为 1)。
            # ce_pairs[vb, k] = CE(logits_k, codes_vb) —— (K_vb, K_k, B, C)
            lg_exp = lg.unsqueeze(0).expand(K, *lg.shape).reshape(-1, net.V_max)
            cd_exp = codes_v.reshape(K, 1, B, net.n_cat).expand(K, K, B, net.n_cat).reshape(-1)
            ce_pairs = F.cross_entropy(lg_exp, cd_exp, reduction="none").view(K, K, B, net.n_cat)
            if self.cat_view_w_ is not None:
                w_tv = self.cat_view_w_.t().view(K, 1, 1, net.n_cat)
                ce_soft = (ce_pairs * w_tv).sum(dim=0)            # (K, B, C) 逐前向 k
            else:
                ce_soft = ce_pairs.mean(dim=0)
            wcc = torch.exp(-u[:, pos_cat]) * miss_cat             # (B, C)
            cons_sum = cons_sum + (wcc.unsqueeze(0) * ce_soft).sum()
            cons_cnt = cons_cnt + wcc.sum() * K

        loss = self.lambda_rec * rec_sum / rec_cnt.clamp_min(1.0)
        loss = loss + lam_cons * cons_sum / cons_cnt.clamp_min(1.0)
        if K > 1 and self.lambda_cl > 0:
            loss = loss + self.lambda_cl * self._weighted_infonce(z)
        return loss

    # %%
    def fit(self, train_mask: pd.DataFrame, valid_X: Optional[pd.DataFrame] = None, patience: int = 10):
        set_seed(self.seed)
        enc = self._encode_fit(train_mask)
        self.viewgen_ = ViewGenerator(view_type=self.view_type, K=self.K, seed=self.seed)
        views_df, U_df = self.viewgen_.generate(enc, self.cat_cols_, self.num_cols_)
        # 方案 3 (可选): 双掩码留出法测量类别列逐列视图可靠度 —— 仅类别侧加权,
        # 数值侧 median 共识保持 v3 已验证的退化鲁棒性不动
        self.cat_view_w_ = (
            self._measure_cat_view_weights(enc)
            if (self.cat_view_weighting and self.cat_cols_)
            else None
        )

        X, M, U = self._tensors(enc, U_df)
        views = torch.stack(
            [torch.as_tensor(v.to_numpy(dtype=np.float32), device=self.device) for v in views_df]
        )  # (K, n, D)
        n = X.shape[0]

        self.net_ = _MICLNet(
            self.cat_vocabs_, self.cat_pos_, self.num_pos_, len(self.cols_),
            self.embed_dim, self.n_layers, self.n_heads, self.dropout, self.proj_dim,
        ).to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)
        # 未显式传入 valid_X 时, 从训练行内切 valid_frac 作早停依据
        if valid_X is not None:
            enc_v = self.coder_.encode(valid_X)
            Xv, Mv, _ = self._tensors(enc_v, None)
            valid_t = (Xv, Mv)
            train_idx = torch.arange(n, device=self.device)
        elif self.valid_frac > 0 and n >= 10:
            perm_np = np.random.default_rng(self.seed).permutation(n)
            n_val = max(1, int(n * self.valid_frac))
            val_idx = torch.as_tensor(perm_np[:n_val], dtype=torch.long, device=self.device)
            train_idx = torch.as_tensor(perm_np[n_val:], dtype=torch.long, device=self.device)
            valid_t = (X[val_idx], M[val_idx])
        else:
            valid_t = None
            train_idx = torch.arange(n, device=self.device)
        n_train = len(train_idx)

        best_val, best_state, wait = float("inf"), None, 0
        # T1: 训练循环启用 TF32 矩阵乘 (Ampere+); 作用域仅限本网络, 进出恢复全局
        # 标志, 不影响同进程内其他基线 (视图池/KNN/推理仍为原精度)
        _tf32_prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        self.net_.train()
        try:
            for epoch in range(self.epochs):
                # lambda_cons 线性退火: 先锚定共识, 后松开让去噪信号精修
                lam_cons = self.lambda_cons_end + (self.lambda_cons - self.lambda_cons_end) * (
                    1.0 - epoch / max(1, self.epochs - 1)
                )
                perm = torch.randperm(n_train, generator=gen, device=self.device)
                for i in range(0, n_train, self.batch_size):
                    rows = train_idx[perm[i : i + self.batch_size]]
                    opt.zero_grad()
                    loss = self._losses(self.net_, X[rows], M[rows], U[rows], views[:, rows], gen, lam_cons)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 5.0)
                    opt.step()

                if valid_t is not None:
                    val_loss = self._valid_loss(valid_t, gen)
                    if self.verbose:
                        print(f"epoch {epoch + 1}: train {loss.item():.4f} | valid {val_loss:.4f}")
                    if val_loss < best_val - 1e-5:
                        best_val, wait = val_loss, 0
                        best_state = copy.deepcopy(self.net_.state_dict())
                    else:
                        wait += 1
                        if wait >= patience:
                            self.net_.load_state_dict(best_state)
                            break
                elif self.verbose:
                    print(f"epoch {epoch + 1}: train {loss.item():.4f}")
            else:
                if best_state is not None:
                    self.net_.load_state_dict(best_state)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = _tf32_prev

        self.is_fitted_ = True
        return self

    def _valid_loss(self, valid_t, gen) -> float:
        """验证集上的重掩码去噪损失 (数值 + 类别, 无逐批次同步)"""
        self.net_.eval()
        Xv, Mv = valid_t
        net = self.net_
        n = Xv.shape[0]
        total, count = Xv.new_zeros(()), 0
        with torch.no_grad():
            for i in range(0, n, self.batch_size):
                x, m = Xv[i : i + self.batch_size], Mv[i : i + self.batch_size]
                B, D = x.shape
                rem = self._draw_remask(m, gen)
                x_in = torch.where(rem, torch.zeros_like(x), x)
                m_in = torch.where(rem, torch.zeros_like(m), m)
                num_pred, cat_logits, _ = net(x_in, m_in, torch.zeros_like(x))
                rec_sum, rec_cnt = x.new_zeros(()), x.new_zeros(())
                if net.n_num:
                    sel = rem[:, net.pos_num_b].to(x.dtype)
                    rec_sum = rec_sum + ((num_pred - x[:, net.pos_num_b]) ** 2 * sel).sum()
                    rec_cnt = rec_cnt + sel.sum()
                if net.n_cat:
                    selc = rem[:, net.pos_cat_b].to(x.dtype)
                    ce = F.cross_entropy(
                        cat_logits.reshape(B * net.n_cat, net.V_max),
                        x[:, net.pos_cat_b].long().reshape(-1), reduction="none",
                    ).view(B, net.n_cat)
                    rec_sum = rec_sum + (ce * selc).sum()
                    rec_cnt = rec_cnt + selc.sum()
                total = total + rec_sum / rec_cnt.clamp_min(1.0)
                count += 1
        self.net_.train()
        return float(total / max(1, count))

    # %%
    def transform(self, X: pd.DataFrame, return_uncertainty: bool = False):
        if not self.is_fitted_:
            raise RuntimeError("MICLImputer 尚未调用 fit()。")
        self.net_.eval()
        net = self.net_
        enc = self.coder_.encode(X)  # 未见类别 -> 0 (缺失 token), 词表固定
        views_df, U_df = self.viewgen_.transform_views(enc, self.cat_cols_, self.num_cols_)
        X_t, M_t, U_t = self._tensors(enc, U_df)
        views = torch.stack(
            [torch.as_tensor(v.to_numpy(dtype=np.float32), device=self.device) for v in views_df]
        )
        n, D = X_t.shape
        miss = M_t < 0.5

        # 每视图单次前向、不重掩码; 累加一/二阶矩得跨视图均值与逐点 std;
        # logit 0 与 padding 位由 cat_valid_b 统一屏蔽
        total = self.K
        num_sum = num_sq = prob_sum = None
        with torch.no_grad():
            for v in range(self.K):
                x_in, m_in = views[v], M_t
                num_pred, cat_logits, _ = net(x_in, m_in, U_t)
                if net.n_num:
                    if num_sum is None:
                        num_sum = torch.zeros_like(num_pred)
                        num_sq = torch.zeros_like(num_pred)
                    num_sum = num_sum + num_pred
                    num_sq = num_sq + num_pred * num_pred
                if net.n_cat:
                    probs = F.softmax(cat_logits.masked_fill(~net.cat_valid_b, float("-inf")), dim=2)
                    if self.cat_view_w_ is not None:
                        probs = probs * self.cat_view_w_[:, v].view(1, -1, 1)
                    if prob_sum is None:
                        prob_sum = torch.zeros_like(probs)
                    prob_sum = prob_sum + probs
        fill = std = mean_probs = None
        if num_sum is not None:
            fill = num_sum / total
            std = (num_sq / total - fill * fill).clamp_min(0.0).sqrt()
        if prob_sum is not None:
            mean_probs = prob_sum / total  # (n, n_cat, V_max)

        # 组装编码空间填补结果 (GPU 聚合, 少量批量 D2H)
        out = enc.copy()
        unc = pd.DataFrame(np.nan, index=enc.index, columns=self.cols_)
        if net.n_num:
            pos_num = net.pos_num_b
            miss_num_np = miss[:, pos_num].cpu().numpy()
            fill_np = fill.cpu().numpy()
            std_np = std.cpu().numpy()
            for j, col in enumerate(self.num_cols_):
                idx = np.where(miss_num_np[:, j])[0]
                pos = self.cols_.index(col)
                out.iloc[idx, pos] = fill_np[idx, j]
                unc.iloc[idx, pos] = std_np[idx, j] * self.coder_.num_stds[col]  # 乘回原始量纲
        if net.n_cat:
            pos_cat = net.pos_cat_b
            codes_np = mean_probs.argmax(dim=2).cpu().numpy()
            entropy_np = (
                -(mean_probs * torch.log(mean_probs.clamp_min(1e-12))).sum(dim=2)
            ).cpu().numpy()
            miss_cat_np = miss[:, pos_cat].cpu().numpy()
            for k, col in enumerate(self.cat_cols_):
                idx = np.where(miss_cat_np[:, k])[0]
                pos = self.cols_.index(col)
                out.iloc[idx, pos] = codes_np[idx, k].astype(np.int64)
                unc.iloc[idx, pos] = entropy_np[idx, k]

        imputed = self.coder_.decode(out)
        return (imputed, unc) if return_uncertainty else imputed

    def fit_transform(self, train_mask: pd.DataFrame, **fit_kwargs) -> pd.DataFrame:
        return self.fit(train_mask, **fit_kwargs).transform(train_mask)
