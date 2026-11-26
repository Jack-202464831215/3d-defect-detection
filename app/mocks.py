"""A / B / C 三个模块的模拟实现（MOCK）。

用途：让 D 在真实模块交付之前就能开发界面、联调接口、跑通全流程。
界面与导出中凡是使用模拟数据的地方都必须明确标注 —— 正式演示前必须全部替换为真实模块。

替换方式见 app/registry.py：只要真实模块提供了同名函数且满足 contracts 校验，
无需修改 pipeline 与界面代码。
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np

from app.contracts import FeatureBundle, Prediction, Sample

MOCK_TAG = "MOCK"


# --------------------------------------------------------------------------- #
# 模拟 A：数据与预处理
# --------------------------------------------------------------------------- #
def _height_field(h: int, w: int, defect: Optional[str], rng: np.random.Generator):
    """生成一个“杯状”高度场，defect 为 None 时无缺陷。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (min(h, w) * 0.42)

    z = 1.0 + 0.18 * np.exp(-(r ** 2) * 1.2)          # 中心凸起
    z += 0.02 * np.sin(xx / 9.0) * np.cos(yy / 11.0)   # 细微纹理
    z += rng.normal(0, 0.004, (h, w))                 # 传感器噪声

    if defect == "dent":
        z -= 0.09 * np.exp(-(((xx - cx - 26) ** 2 + (yy - cy + 18) ** 2) / (2 * 11.0 ** 2)))
    elif defect == "hole":
        hole = ((xx - cx + 30) ** 2 + (yy - cy - 22) ** 2) < 9.0 ** 2
        z = np.where(hole, 1.0 - 0.16, z)
    elif defect == "scratch":
        band = np.abs((yy - cy + 30) + 0.35 * (xx - cx)) < 2.0
        z = np.where(band, z - 0.05, z)
    return z.astype(np.float32), r


def make_sample(sample_id: str, category: str = "mock_mug",
                defect: Optional[str] = None, seed: int = 0,
                size: int = 200, f: float = 260.0) -> Sample:
    rng = np.random.default_rng(seed)
    h = w = size
    z, r = _height_field(h, w, defect, rng)

    valid = (r < 1.0).astype(np.uint8)                       # 圆形前景
    z = np.where(valid > 0, z, 0.0)

    # 法线（用于着色与模拟特征）
    gy, gx = np.gradient(z)
    gy, gx = gy * 40.0, gx * 40.0          # 像素间距换算成斜率，使着色有明显明暗
    n = np.stack([-gx, -gy, np.ones_like(z)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    shade = np.clip((n * light).sum(-1), 0, 1)
    rgb = (40 + 200 * shade)[..., None] * np.array([0.95, 0.93, 0.88])
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb[valid == 0] = 0

    # 反投影成点云（米）
    fx = fy = f
    cx, cy = w / 2.0, h / 2.0
    idx = np.flatnonzero(valid.ravel())
    vs, us = np.divmod(idx, w)
    zs = z.ravel()[idx].astype(np.float32) * 0.1          # 缩放到 ~0.1 m
    xs = (us - cx) / fx * zs
    ys = (vs - cy) / fy * zs
    points = np.stack([xs, ys, zs], -1).astype(np.float32)

    return Sample(
        sample_id=sample_id, category=category, rgb=rgb, points=points,
        pixel_index=idx.astype(np.int64), image_shape=(h, w),
        input_valid_mask=(valid > 0), preprocess_id="mock-v1",
    )


def build_mock_dataset(n_normal: int = 12, n_anomalous: int = 8,
                       defect_types: Iterable[str] = ("dent", "hole", "scratch")):
    """返回 (训练集正常样本, 测试集样本+标签)。"""
    train = [make_sample(f"train_{i:03d}", seed=i) for i in range(n_normal)]
    tests, labels = [], []
    defects = list(defect_types)
    for i in range(n_anomalous):
        d = defects[i % len(defects)]
        tests.append(make_sample(f"test_{i:03d}", defect=d, seed=1000 + i))
        labels.append(f"{MOCK_TAG}:{d}")
    for i in range(4):
        tests.append(make_sample(f"test_good_{i:03d}", seed=2000 + i))
        labels.append(None)
    return train, list(zip(tests, labels))


# --------------------------------------------------------------------------- #
# 模拟 B：三维特征
# --------------------------------------------------------------------------- #
def extract_features(sample: Sample, feature_id: str = "mock-geom-v1") -> FeatureBundle:
    """输出几何统计特征（高度、法线、局部起伏），维度可配置。"""
    p = sample.points
    xy = p[:, :2]
    z = p[:, 2]

    # 简单的局部邻域统计
    centre = xy.mean(0)
    d2c = np.linalg.norm(xy - centre, axis=1)
    k = 24
    order = np.argsort(d2c)
    feats = [z, p[:, 0], p[:, 1], d2c,
             np.gradient(z) if len(z) > 1 else np.zeros_like(z)]
    # 归一化到可比较的尺度
    feats = np.stack([f / (np.std(f) + 1e-8) for f in feats], 1)

    # 用邻域均值/方差扩充维度，模拟 FPFH 的多维直方图
    extra = []
    for w in (8, 16, 32):
        idx = np.clip(np.searchsorted(np.sort(d2c), d2c) % len(z), 0, len(z) - 1)
        roll = np.roll(z, w)[idx]
        extra.append((z - roll))
        extra.append(np.abs(z - roll))
    F = np.concatenate([feats, np.stack(extra, 1)], 1).astype(np.float32)
    F = np.nan_to_num(F)

    mask = np.ones(len(F), dtype=bool)
    return FeatureBundle(sample_id=sample.sample_id,
                         preprocess_id=sample.preprocess_id,
                         features=F, feature_valid_mask=mask,
                         feature_id=feature_id)


# --------------------------------------------------------------------------- #
# 模拟 C：异常检测
# --------------------------------------------------------------------------- #
class MockDetector:
    """最近邻特征库（模拟 C 的对外行为）。"""

    def __init__(self, max_bank: int = 20000, seed: int = 0):
        self.max_bank = max_bank
        self.model_id = "mock-knn-v1"
        self._bank: Optional[np.ndarray] = None
        self._tree = None
        self._thr: float = 1.0
        self._rng = np.random.default_rng(seed)

    def fit(self, pairs) -> None:
        bundles = [p[1] if isinstance(p, (tuple, list)) else p for p in pairs]
        feats = np.concatenate([b.features[b.feature_valid_mask] for b in bundles], 0)
        if len(feats) > self.max_bank:
            sel = self._rng.choice(len(feats), self.max_bank, replace=False)
            feats = feats[sel]
        self._bank = feats.astype(np.float32)
        self._tree = None
        # 用正常样本自身的距离分布定阈值（不接触测试标签）
        d = self._knn(self._bank[::7])
        self._thr = float(np.percentile(d, 99))

    def _knn(self, F: np.ndarray, k: int = 1) -> np.ndarray:
        """KD 树最近邻距离（模拟实现，真实 C 会用 coreset + 近似最近邻）。"""
        from scipy.spatial import cKDTree
        if not hasattr(self, "_tree") or self._tree is None:
            self._tree = cKDTree(self._bank)
        d, _ = self._tree.query(F, k=k, workers=-1)
        return np.asarray(d if k > 1 else d, dtype=np.float32).reshape(len(F), -1)[:, -1]

    def predict(self, sample: Sample, bundle: FeatureBundle) -> Prediction:
        F = bundle.features
        mask = bundle.feature_valid_mask
        scores = np.zeros(len(F), dtype=np.float32)
        scores[mask] = self._knn(F[mask])

        score_map = np.zeros(sample.image_shape, dtype=np.float32)
        valid = np.zeros(sample.image_shape, dtype=bool)
        vs, us = np.divmod(sample.pixel_index, sample.image_shape[1])
        score_map[vs, us] = scores
        valid[vs, us] = True

        topk = np.sort(scores)[-max(1, len(scores) // 100):]
        image_score = float(topk.mean())
        return Prediction(
            sample_id=sample.sample_id, model_id=self.model_id,
            point_scores=scores, score_map=score_map, image_score=image_score,
            prediction_valid_mask=valid, status="ok",
        )
