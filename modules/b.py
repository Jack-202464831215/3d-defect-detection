"""B 模块适配器：把 features/descriptors.py 接入 D 的契约。

B 的 `FeatureResult` 字段与 `app/contracts.FeatureBundle` 完全一致。
FPFH 需要 open3d；XYZ 基线不需要。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from features.descriptors import FeatureConfig, extract_features as _extract  # noqa: E402

DEFAULT_METHOD = "xyz"
PILOT = _ROOT / "models" / "fpfh_pilot.json"


def make_config(**cfg) -> FeatureConfig:
    cfg = dict(cfg or {})
    cfg.setdefault("method", DEFAULT_METHOD)
    return FeatureConfig(**cfg)


def pilot_config(method: str = "fpfh") -> dict:
    """读取 A/B 交付的 FPFH 半径配置。"""
    report = json.loads(PILOT.read_text(encoding="utf-8"))
    trials = report["trials"] if "trials" in report else report
    for trial in trials:
        if trial["config"]["method"] == method:
            return dict(trial["config"])
    raise KeyError(f"pilot 报告里没有 {method} 的配置")


def extract_features(sample, **cfg):
    return _extract(sample, make_config(**cfg))


def feature_id(**cfg) -> str:
    return make_config(**cfg).feature_id
