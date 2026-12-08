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
PILOT_V2 = _ROOT / "models" / "fpfh_v2_pilot.json"
PILOT_V1 = _ROOT / "models" / "fpfh_pilot.json"
PILOT = PILOT_V2 if PILOT_V2.exists() else PILOT_V1


def make_config(**cfg) -> FeatureConfig:
    cfg = dict(cfg or {})
    cfg.setdefault("method", DEFAULT_METHOD)
    if "viewpoint_m" in cfg and isinstance(cfg["viewpoint_m"], list):
        cfg["viewpoint_m"] = tuple(cfg["viewpoint_m"])
    return FeatureConfig(**cfg)


def pilot_config(method: str = "fpfh", trial_index: int = 1, version: str = "auto") -> dict:
    """读取特征配置（默认优先读取 v2 前景多尺度配置的中档 trials[1]）。"""
    if method == "xyz":
        return {"method": "xyz", "canonical_xyz": version != "v1"}
    if version == "v1":
        p = PILOT_V1
    elif version == "v2":
        p = PILOT_V2
    else:
        p = PILOT_V2 if PILOT_V2.exists() else PILOT_V1
    report = json.loads(p.read_text(encoding="utf-8"))
    trials = report["trials"] if "trials" in report else report
    matched = [dict(t["config"]) for t in trials if t["config"]["method"] == method]
    if not matched:
        raise KeyError(f"pilot 报告里没有 {method} 的配置")
    if not (-len(matched) <= trial_index < len(matched)):
        raise IndexError(f"trial_index={trial_index} 越界（共 {len(matched)} 组 {method} 配置）")
    return matched[trial_index]


def extract_features(sample, **cfg):
    return _extract(sample, make_config(**cfg))


def feature_id(**cfg) -> str:
    return make_config(**cfg).feature_id
