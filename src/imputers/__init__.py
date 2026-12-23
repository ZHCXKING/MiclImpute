# %%
"""
填补器工厂与基线注册表 (src/imputers/)
包含:
- 传统统计/机器学习基线: Median, Mode, Zero, Mean, KNN (GPU), MICE_NB, MICE_RF (GPU ExtraTrees), MissForest (CPU RF)
- 深度学习与前沿基线: GAIN (ICML 2018), MIWAE (ICML 2019), OTImpute/Sinkhorn (ICML 2020), ReMasker (ICLR 2024),
  DiffPuter (EDM 扩散 + EM, ICLR 2025), MissDDIM (条件 DDPM + 确定性 DDIM, CIKM 2025)
"""
from __future__ import annotations

from typing import Any, List

from .base import BaseImputer
from .diffputer import DiffPuterImputer
from .gain import GAINImputer
from .knn import KNNImputer
from .mice import MICEImputer
from .miwae import MIWAEImputer
from .missddim import MissDDIMImputer
from .ot import OTImputer
from .remasker import ReMaskerImputer
from .simple import MeanImputer, MedianImputer, ModeImputer, ZeroImputer

# %%
BASELINES: List[str] = [
    "Median",
    "Mode",
    "Zero",
    "KNN",
    "MICE_NB",
    "MICE_RF",
    "GAIN",
    "MIWAE",
    "OTImpute",
    "ReMasker",
    "DiffPuter",
    "MissDDIM",
]


def get_imputer(name: str, seed: int = 42, **params: Any):
    """
    根据名称实例化填补模型。
    注意:
      - get_imputer('MICE_RF') 默认实例化 MICEImputer(estimator='ET')，链内使用 GPU 版
        极端随机树 (TorchExtraTreesRegressor, src/imputers/gpu_trees.py，算法对齐 sklearn
        ExtraTreesRegressor)；无 CUDA 时自动回退 torch CPU。
        若需标准 sklearn RandomForestRegressor (CPU)，可传 get_imputer('MissForest')。
      - get_imputer('MICL') 返回主模型 MICLImputer —— 它接收原始未编码 DataFrame
        (必须传 sparse_features/dense_features)，与基线的编码空间流程不同。
    """
    key = name.strip().upper()
    if key == "MEDIAN":
        return MedianImputer(seed=seed, **params)
    elif key in ("MODE", "FREQUENT"):
        return ModeImputer(seed=seed, **params)
    elif key == "ZERO":
        return ZeroImputer(seed=seed, **params)
    elif key == "MEAN":
        return MeanImputer(seed=seed, **params)
    elif key == "KNN":
        return KNNImputer(seed=seed, **params)
    elif key in ("MICE_NB", "MICE", "BAYESIANRIDGE"):
        est = params.pop("estimator", "NB")
        return MICEImputer(estimator=est, seed=seed, **params)
    elif key == "MICE_RF":
        est = params.pop("estimator", "ET")
        return MICEImputer(estimator=est, seed=seed, **params)
    elif key == "MISSFOREST":
        est = params.pop("estimator", "RF")
        return MICEImputer(estimator=est, seed=seed, **params)
    elif key == "GAIN":
        return GAINImputer(seed=seed, **params)
    elif key == "MIWAE":
        return MIWAEImputer(seed=seed, **params)
    elif key in ("OT", "OTIMPUTE", "SINKHORN"):
        return OTImputer(seed=seed, **params)
    elif key == "REMASKER":
        return ReMaskerImputer(seed=seed, **params)
    elif key == "DIFFPUTER":
        return DiffPuterImputer(seed=seed, **params)
    elif key == "MISSDDIM":
        return MissDDIMImputer(seed=seed, **params)
    elif key in ("MICL", "MICLIMPUTER"):
        from .micl import MICLImputer  # 延迟导入主模型

        return MICLImputer(seed=seed, **params)
    else:
        raise ValueError(f"未知的填补器名称: '{name}'，支持的基线列表: {BASELINES}")


__all__ = [
    "BaseImputer",
    "MedianImputer",
    "ModeImputer",
    "ZeroImputer",
    "MeanImputer",
    "KNNImputer",
    "MICEImputer",
    "GAINImputer",
    "MIWAEImputer",
    "OTImputer",
    "ReMaskerImputer",
    "DiffPuterImputer",
    "MissDDIMImputer",
    "BASELINES",
    "get_imputer",
]
