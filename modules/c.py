"""C 模块适配器：把 detector/model.py 接入 D 的契约。

C 的 `Detector.predict` 已直接返回与 `app/contracts.Prediction` 同名的字典。
两个接口差异：
1. C 的 `fit` 需要 (Sample, FeatureResult) 配对；
2. C 用 NaN 表示「该点无预测」，契约已允许。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from detector.model import Detector as _HandoffDetector  # noqa: E402

MODELS = _ROOT / "models"
DEFAULT_MODELS = {
    "xyz": MODELS / "xyz_model.npz",
    "fpfh": MODELS / "fpfh_model.npz",
    # 换机器后必须用 scripts/rebuild_fpfh.py 重建，产物默认写到这里
    "fpfh_local": MODELS / "fpfh_model_local.npz",
}


def load_detector(model_path=None, method: str = "xyz") -> "Detector":
    if model_path:
        path = Path(model_path)
    elif method == "fpfh" and DEFAULT_MODELS["fpfh_local"].exists():
        path = DEFAULT_MODELS["fpfh_local"]          # 优先用本机重建的库
    else:
        path = DEFAULT_MODELS.get(method)
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"找不到模型文件: {path}")
    return Detector(model_path=path)


class Detector:
    def __init__(self, model_path=None):
        self._impl = _HandoffDetector.load(Path(model_path)) if model_path else None

    @property
    def model_id(self) -> str:
        return getattr(self._impl, "model_id", "unfitted")

    def fit(self, pairs, capacity: int = 20000, seed: int = 42) -> None:
        stream = ((x[0], x[1]) if isinstance(x, (tuple, list)) else x for x in pairs)
        self._impl = _HandoffDetector.fit(stream, capacity=capacity, seed=seed)

    def predict(self, sample, bundle):
        if self._impl is None:
            raise RuntimeError("检测器尚未加载模型，请先 load_detector 或 fit")
        return self._impl.predict(sample, bundle)

    def save(self, path) -> None:
        self._impl.save(Path(path))

    def load(self, path) -> None:
        self._impl = _HandoffDetector.load(Path(path))
