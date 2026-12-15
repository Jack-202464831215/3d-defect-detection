"""C 模块适配器：把 detector/model.py 接入 D 的契约。"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from detector.model import Detector as _HandoffDetector  # noqa: E402

MODELS = _ROOT / "models"
DEFAULT_MODELS = {
    "xyz_v2": MODELS / "xyz_v2_model.npz",
    "fpfh_v2": MODELS / "fpfh_v2_model.npz",
    "xyz_v1": MODELS / "xyz_model.npz",
    "fpfh_v1_local": MODELS / "fpfh_model_local.npz",
    "fpfh_v1": MODELS / "fpfh_model.npz",
}


def load_detector(model_path=None, method: str = "xyz", version: str = "auto") -> "Detector":
    if method == "rgbd":
        from detector.multimodal import MultimodalDetector
        return MultimodalDetector.load(model_path or MODELS / "rgbd_v2_model.npz")
    if method == "rgb" and not model_path:
        model_path = MODELS / "rgb_v2_model.npz"
    if model_path:
        path = Path(model_path)
    elif method == "xyz":
        if version == "v1":
            path = DEFAULT_MODELS["xyz_v1"]
        elif version == "v2":
            path = DEFAULT_MODELS["xyz_v2"]
        else:
            path = DEFAULT_MODELS["xyz_v2"] if DEFAULT_MODELS["xyz_v2"].exists() else DEFAULT_MODELS["xyz_v1"]
    elif method == "fpfh":
        if version == "v1":
            path = DEFAULT_MODELS["fpfh_v1_local"] if DEFAULT_MODELS["fpfh_v1_local"].exists() else DEFAULT_MODELS["fpfh_v1"]
        elif version == "v2":
            path = DEFAULT_MODELS["fpfh_v2"]
        else:
            if DEFAULT_MODELS["fpfh_v2"].exists():
                path = DEFAULT_MODELS["fpfh_v2"]
            elif DEFAULT_MODELS["fpfh_v1_local"].exists():
                path = DEFAULT_MODELS["fpfh_v1_local"]
            else:
                path = DEFAULT_MODELS["fpfh_v1"]
    else:
        raise ValueError(f"未知特征方法: {method}")

    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"找不到模型文件: {path}")
    return Detector(model_path=path)


class Detector:
    def __init__(self, model_path=None):
        self._impl = _HandoffDetector.load(Path(model_path)) if model_path else None

    @property
    def model_id(self) -> str:
        return getattr(self._impl, "model_id", "unfitted")

    @property
    def metadata(self) -> dict:
        return getattr(self._impl, "metadata", {})

    def fit(
        self,
        pairs,
        capacity: int = 25000,
        seed: int = 42,
        sampling: str = "greedy-coreset-v1",
        k_neighbors: int = 5,
        score_smooth_px: int = 3,
        aggregation: str = "top64-mean",
        local_scale_norm: bool = True,
        inpaint_holes: bool = True,
        pool_per_frame: int = 600,
        agg_margin_px: int = 2,
    ) -> None:
        stream = ((x[0], x[1]) if isinstance(x, (tuple, list)) else x for x in pairs)
        self._impl = _HandoffDetector.fit(
            stream,
            capacity=capacity,
            seed=seed,
            sampling=sampling,
            k_neighbors=k_neighbors,
            score_smooth_px=score_smooth_px,
            aggregation=aggregation,
            local_scale_norm=local_scale_norm,
            inpaint_holes=inpaint_holes,
            agg_margin_px=agg_margin_px,
            pool_per_frame=pool_per_frame,
        )

    def predict(self, sample, bundle):
        if self._impl is None:
            raise RuntimeError("检测器尚未加载模型，请先 load_detector 或 fit")
        return self._impl.predict(sample, bundle)

    def save(self, path) -> None:
        self._impl.save(Path(path))

    def load(self, path) -> None:
        self._impl = _HandoffDetector.load(Path(path))
