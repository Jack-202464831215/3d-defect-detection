"""公共接口契约（由 D 维护）。

严格对应《分工范围.md》第三节的字段约定。任何模块之间的数据传递都必须经过
这里定义的数据类；字段名、形状、dtype、含义不得随意更改。

约定速览
--------
A → B   Sample           rgb / points / pixel_index / image_shape / input_valid_mask / preprocess_id
B → C   FeatureBundle    features / feature_valid_mask / feature_id
C → D/E Prediction       point_scores / score_map / image_score / prediction_valid_mask /
                         model_id / sample_id / timing / status

三条硬规则：
1. points[i] 与 pixel_index[i] 一一对应，下游不得删点或重排；
2. 所有分数统一为“越大越异常”；
3. C 负责把点级分数映射回原图，D 不得重新计算。

关于 NaN：`point_scores` 与 `score_map` 允许用 NaN 表示「该点没有预测」，
其余字段必须是有限值。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Tuple

import numpy as np

# 版本号：任何字段语义或预处理规则变化时必须递增
CONTRACT_VERSION = "1.0"
SCORE_DIRECTION = "higher_is_more_anomalous"


class ContractError(ValueError):
    """接口字段不符合契约时抛出，附带可读的定位信息。"""


def _check_array(name: str, arr, ndim: int, dtype=None, allow_nan: bool = False) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ContractError(f"{name} 必须是 numpy 数组，实际是 {type(arr).__name__}")
    if arr.ndim != ndim:
        raise ContractError(f"{name} 必须是 {ndim} 维，实际 {arr.ndim} 维，形状 {arr.shape}")
    if dtype is not None and arr.dtype != dtype:
        raise ContractError(f"{name} 的 dtype 必须是 {np.dtype(dtype)}，实际 {arr.dtype}")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise ContractError(f"{name} 含有 NaN/Inf")
    return arr


# --------------------------------------------------------------------------- #
# A → B
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    sample_id: str
    category: str
    rgb: np.ndarray            # (H,W,3) uint8, RGB 顺序
    points: np.ndarray         # (N,3) float32, 单位：米
    pixel_index: np.ndarray    # (N,)   int64, 原图展平索引
    image_shape: Tuple[int, int]   # (H,W)
    input_valid_mask: np.ndarray   # (H,W) bool
    preprocess_id: str = "default"

    def validate(self) -> "Sample":
        _check_array("rgb", self.rgb, 3)
        if self.rgb.shape[2] != 3:
            raise ContractError(f"rgb 必须是 H×W×3，实际 {self.rgb.shape}")
        _check_array("points", self.points, 2, np.float32)
        if self.points.shape[1] != 3:
            raise ContractError(f"points 必须是 N×3，实际 {self.points.shape}")
        _check_array("pixel_index", self.pixel_index, 1)
        if self.pixel_index.shape[0] != self.points.shape[0]:
            raise ContractError(
                f"pixel_index 长度 ({self.pixel_index.shape[0]}) 与点数 "
                f"({self.points.shape[0]}) 不一致")
        if self.rgb.shape[:2] != tuple(self.image_shape):
            raise ContractError(f"rgb 尺寸 {self.rgb.shape[:2]} 与 image_shape {self.image_shape} 不一致")
        if self.input_valid_mask.shape != tuple(self.image_shape):
            raise ContractError("input_valid_mask 尺寸必须等于 image_shape")
        n_pix = self.image_shape[0] * self.image_shape[1]
        if self.pixel_index.min() < 0 or self.pixel_index.max() >= n_pix:
            raise ContractError("pixel_index 越界")
        if np.unique(self.pixel_index).size != self.pixel_index.size:
            raise ContractError("pixel_index 存在重复，点与像素不是一一对应")
        return self

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    def meta(self) -> dict:
        return {"sample_id": self.sample_id, "category": self.category,
                "n_points": self.n_points, "image_shape": list(self.image_shape),
                "preprocess_id": self.preprocess_id}


# --------------------------------------------------------------------------- #
# B → C
# --------------------------------------------------------------------------- #
@dataclass
class FeatureBundle:
    sample_id: str
    preprocess_id: str
    features: np.ndarray         # (N,D) float32
    feature_valid_mask: np.ndarray   # (N,) bool
    feature_id: str                  # 特征类型+参数+版本

    def validate(self, sample: Optional[Sample] = None) -> "FeatureBundle":
        _check_array("features", self.features, 2, np.float32)
        _check_array("feature_valid_mask", self.feature_valid_mask, 1)
        if self.feature_valid_mask.dtype != np.bool_:
            raise ContractError("feature_valid_mask 必须是 bool 数组")
        if self.features.shape[0] != self.feature_valid_mask.shape[0]:
            raise ContractError("features 行数与 feature_valid_mask 长度不一致")
        if sample is not None:
            if self.features.shape[0] != sample.n_points:
                raise ContractError(
                    f"特征行数 {self.features.shape[0]} 与点数 {sample.n_points} 不一致，"
                    "B 不得删点或重排")
            if self.sample_id != sample.sample_id:
                raise ContractError("sample_id 不匹配")
            if self.preprocess_id != sample.preprocess_id:
                raise ContractError(
                    f"preprocess_id 不匹配：特征来自 {self.preprocess_id}，"
                    f"样本是 {sample.preprocess_id}")
        return self

    @property
    def dim(self) -> int:
        return int(self.features.shape[1])


# --------------------------------------------------------------------------- #
# C → D/E
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    sample_id: str
    model_id: str
    point_scores: np.ndarray        # (N,) 越大越异常
    score_map: np.ndarray           # (H,W) 越大越异常
    image_score: float
    prediction_valid_mask: np.ndarray   # (H,W) bool
    timing: Dict[str, float] = field(default_factory=dict)
    status: str = "ok"

    def validate(self, sample: Optional[Sample] = None) -> "Prediction":
        # 约定：无预测的位置用 NaN 表示（与 C 的实现一致），故允许 NaN
        _check_array("point_scores", self.point_scores, 1, allow_nan=True)
        _check_array("score_map", self.score_map, 2, allow_nan=True)
        _check_array("prediction_valid_mask", self.prediction_valid_mask, 2)
        if self.prediction_valid_mask.dtype != np.bool_:
            raise ContractError("prediction_valid_mask 必须是 bool 数组")
        if sample is not None:
            if self.point_scores.shape[0] != sample.n_points:
                raise ContractError(
                    f"point_scores 长度 {self.point_scores.shape[0]} 与点数 "
                    f"{sample.n_points} 不一致")
            if self.score_map.shape != tuple(sample.image_shape):
                raise ContractError(
                    f"score_map 形状 {self.score_map.shape} 与 image_shape "
                    f"{sample.image_shape} 不一致")
            if self.prediction_valid_mask.shape != tuple(sample.image_shape):
                raise ContractError("prediction_valid_mask 形状必须等于 image_shape")
            if self.sample_id != sample.sample_id:
                raise ContractError("sample_id 不匹配")
        if self.status == "ok" and not np.isfinite(self.image_score):
            raise ContractError("status=='ok' 时 image_score 必须是有限数值")
        if self.status == "no_valid_features" and self.prediction_valid_mask.any():
            raise ContractError("status=='no_valid_features' 时 prediction_valid_mask 应全为 False")
        return self

    def summary(self) -> dict:
        return {"sample_id": self.sample_id, "model_id": self.model_id,
                "image_score": float(self.image_score), "status": self.status,
                "timing": {k: round(float(v), 3) for k, v in self.timing.items()}}


# --------------------------------------------------------------------------- #
# 标签（独立接口，仅 E 与 D 的“真实标注对照”使用）
# --------------------------------------------------------------------------- #
@dataclass
class Label:
    sample_id: str
    is_anomalous: Optional[bool] = None
    gt_mask: Optional[np.ndarray] = None    # (H,W) bool，缺陷区域

    def validate(self, image_shape=None) -> "Label":
        if self.gt_mask is not None:
            _check_array("gt_mask", self.gt_mask, 2)
            if image_shape is not None and self.gt_mask.shape != tuple(image_shape):
                raise ContractError("gt_mask 形状与 image_shape 不一致")
        return self


def to_jsonable(obj) -> dict:
    """把数据类转成可写 JSON 的字典（数组只保留元信息）。"""
    d = asdict(obj)
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out
