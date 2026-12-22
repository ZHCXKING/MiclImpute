# MiclImpute

表格缺失数据填补研究仓库：主模型 **MICL**（Multi-view Imputation Contrastive Learning，多视图填补对比学习，当前定版 **v3.1**）与一整套基线，覆盖数据加载、缺失机制注入、填补评估、下游效用与消融实验的完整管线。

## 方法概览（MICL v3.1）

1. **多视图先验**：`ViewGenerator` 用异构填补器为同一缺失矩阵生成 K 个完整化视图，默认 `hetero, K=3`（MICE_NB + MICE_RF + KNN），并量化逐格分歧 U（数值列跨视图标准差、类别列经验熵，观测格为 0）。
2. **骨干网络**：逐特征 token 化 —— 数值列 `w_j·x + b_j + 门控 MLP(掩码, U)`、类别单表偏移 Embedding 融合，Transformer 编码器（64 维，3 层）聚合上下文，数值/类别双头输出。
3. **三路训练目标**：观测格重掩码去噪重构；原缺失格向视图共识对齐（`exp(-U)` 加权，数值 median 聚合、类别软分布 CE 并按双掩码留出可靠度逐列加权 CatW，λ_cons 随训练由 0.5 退火至 0.1）；跨视图方差加权 InfoNCE。
4. **推理与不确定性**：每视图单次前向平均填补；缺失格不确定性 = 数值跨视图预测标准差（换算回原始量纲）/ 类别平均预测熵。

> MICL 是论文最终模型；13 条候选改进路线经种子门控后仅 CatW 存活并入，其余路线代码已清理。

## 仓库结构

```
src/
  data.py            数据集加载、目标列剥离、MCAR/MAR/MNAR 缺失注入
  utils.py           TabularCoder（类别整数编码 + 数值标准化）、种子/设备工具
  metrics.py         填补指标、分布指标 (WD/TV)、不确定性校准、下游效用
  views.py           多视图生成与分歧度量
  imputers/          基线实现 + 工厂 get_imputer()，及主模型 micl.py
data/                10 个 UCI 数据集（parquet + Metadata.json，由 fetch_datasets.py 生成）
experiments/         基准 / 下游 / 消融实验脚本，analysis/ 为论文表生成脚本
experiments/results/ 逐条追加的可续跑结果 CSV
figures/             MICL v3.1 架构图（html/pdf）
Baseline_Model_Paper/ 基线与相关工作参考论文
smoke_test.py        全管线快速自检
run_formal_benchmark.bat  14 方法正式网格一键启动（可重复点击续跑）
```

基线共 12 个 `BASELINES`：Median、Mode、Zero、KNN、MICE_NB、MICE_RF、GAIN、MIWAE、OTImpute、ReMasker、DiffPuter、MissDDIM；另有 `Mean`、`MissForest` 作为工厂别名。正式网格 14 方法 = 12 基线 + Mean + MICL。实现细节：KNN 与 MICE_RF 链内回归器为 GPU 版 PyTorch 复刻（与 sklearn 对齐），DiffPuter/MissDDIM 为扩散类基线（采用基准可行的轻量默认超参）。

## 快速开始

环境：Python ≥ 3.12，依赖由 `uv` 管理，PyTorch 来自显式 CUDA 12.6 索引（CPU-only 机器需先调整 `pyproject.toml` 的索引配置）。所有脚本须在仓库根目录运行，`src` 不作为包安装。

```bash
uv sync
uv run python data/fetch_datasets.py   # 首次使用：下载并生成 10 个 UCI 数据集
uv run python smoke_test.py            # 约 1 分钟全管线自检（改动 src/ 后必跑）
```

## 数据与评测协议

- **数据集**：10 个 UCI 基准（Adult、Credit、Bank、Heart、Australian、Abalone、Letter、Breast、Wine、Spam；固定二分类/多分类/回归任务，混合类型与纯数值并存），默认读 DropNaData 完整样本并剥离目标列防泄漏。
- **划分与注入**：70/30 随机划分，训练/测试两侧独立注入（测试侧种子偏移），机制 MCAR（默认比率 0.3）/MAR/MNAR。
- **指标**：仅在注入缺失格上计算 —— 数值 NRMSE/MAE、类别 Accuracy/Macro-F1（主指标）；列归一化 Wasserstein-1（WD）与类别 Total Variation（TV，次级分布指标）；MICL 额外记录不确定性-误差 Spearman 校准。
- **下游效用**：目标列不注入、统一 ExtraTrees 学习器（Oracle 为无缺失上限）。

## 实验入口

```bash
# 一键全量（PyCharm 中直接 Run 本文件亦可）：保真度 -> 下游 -> 消融；三者均为 3 机制 x 5 缺失率(0.1-0.5) x 5 种子全因子网格
uv run python experiments/run_all.py            # 加 --dry-run 只打印命令不执行；各步均可断点续跑
# 保真度基准（三个脚本无参数运行即各自的正式全网格，MICL 已含在默认方法集内）
uv run python experiments/run_baselines.py --smoke            # Heart 单点冒烟
uv run python experiments/run_baselines.py --quick            # 子采样 4000 行 + 40 epoch 趋势快查
uv run python experiments/run_baselines.py --methods MICL     # 只跑主模型全网格（约 1.2–1.4 h）
uv run python experiments/run_baselines.py --summary-only     # 基于已有 CSV 输出排名
run_formal_benchmark.bat                                      # 14 方法 × 5 种子正式网格（2100 行，约 31 h，可续跑）

# 下游效用与消融（同协议、结果可按数据集/机制/比率/种子 joined 分析）
uv run python experiments/run_downstream.py --seeds 0 1 2 3 4
uv run python experiments/run_ablation.py                     # 9 配置 × 3 种子，与 v31_full 配对

# 论文表格（全局头条、配对 Wilcoxon、#1 盘点、校准 / 下游主表、Oracle 保持率）
uv run python experiments/analysis/analyze_final.py
uv run python experiments/analysis/analyze_downstream.py
```

注意：探索性运行必须用一次性种子（如 `--seeds 99`）以免污染正式网格，事后按种子过滤删除；`--quick` 行与全量行共享组合键，正式跑之前须删除，否则续跑逻辑会跳过错误设置的组合。

## 结果与当前状态

`experiments/results/` 中的 CSV 为逐条追加、断点续跑的工作档案，引用数字前请以文件现状为准：

| 文件 | 内容 |
|---|---|
| `baselines_raw_v31_formal.csv` | 锁定的 v3.1 正式档（12 方法 × 150 组合） |
| `baselines_raw_micl_v3_backup.csv` | v3 阶段 MICL 对照（供 v3→v3.1 消融） |
| `baselines_raw.csv` | 14 方法全因子网格（含 WD/TV 与扩散基线），目标 10500 行；已有行主要为缺失率 0.3 子集，续跑自动补齐其余缺失率 |
| `downstream_raw.csv` | 下游效用档（现有 1800 行 = 缺失率 0.3 子集；全因子目标 10500 行，续跑补齐扩散基线与各缺失率） |
| `ablation_raw.csv` | 正式消融档，尚未生成 |

## 约定摘要

- **编码不对称**：基线在 `TabularCoder.encode()` 的编码空间工作（预测后需 `decode` 再评估）；MICL 自带编码器，直接接收原始 DataFrame 并须显式声明类别/数值列。
- **掩码极性**：评估掩码 `True`=注入缺失格；内部观测掩码 `1`=已观测。
- 深度模型热循环保持 GPU 纯净（避免逐批 CPU↔GPU 同步）；所有 `.py` 文件保留 `# %%` 单元标记。
- 更细的模块说明、超参默认值与踩坑清单见 `AGENTS.md`（本地忽略文件，不随仓库分发）。
