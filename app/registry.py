"""模块注册表：决定 A / B / C 用真实实现还是模拟实现。

真实模块的对接约定（A/B/C 只需提供下列入口，签名与返回类型固定）
------------------------------------------------------------------
modules/a.py
    def load_sample(path: str | Path, **cfg) -> contracts.Sample
    def list_samples(root: str | Path, split: str) -> list[dict]
        # 每条至少含 {"sample_id", "path", "category", "label"(仅 E/D 对照用)}

modules/b.py
    def extract_features(sample: contracts.Sample, **cfg) -> contracts.FeatureBundle

modules/c.py
    class Detector:
        model_id: str
        def fit(self, bundles: list[contracts.FeatureBundle]) -> None
        def predict(self, sample: contracts.Sample,
                    bundle: contracts.FeatureBundle) -> contracts.Prediction
        def save(self, path: str) -> None
        def load(self, path: str) -> None

只要放到 `modules/` 下并被 import 成功，本项目的界面、导出、评测代码都不需要改动。
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Optional

from app import mocks


@dataclass
class ModuleSet:
    name: str
    is_mock: bool
    load_sample: object
    extract_features: object
    Detector: object
    note: str = ""
    load_detector: object = None
    list_samples: object = None


def _try_import(modname: str):
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError:
        return None
    except Exception as exc:                      # 模块存在但导入失败，写清原因
        raise RuntimeError(f"导入 {modname} 失败：{exc}") from exc


def load_modules(mode: str = "auto") -> ModuleSet:
    """mode: auto | mock | real。auto 时优先真实模块，缺失则回退模拟。"""
    if mode == "mock":
        return ModuleSet("mock", True, mocks.make_sample, mocks.extract_features,
                         mocks.MockDetector, "全部为模拟实现")

    a = _try_import("modules.a")
    b = _try_import("modules.b")
    c = _try_import("modules.c")

    if a is None or b is None or c is None:
        if mode == "real":
            missing = [n for n, m in (("modules.a", a), ("modules.b", b),
                                       ("modules.c", c)) if m is None]
            raise RuntimeError(f"真实模块缺失：{', '.join(missing)}")
        return ModuleSet("mock", True, mocks.make_sample, mocks.extract_features,
                         mocks.MockDetector, "未找到 modules/，已回退到模拟实现")

    return ModuleSet("real", False, a.load_sample, b.extract_features, c.Detector,
                     "使用 modules/ 下的真实实现", getattr(c, "load_detector", None),
                     getattr(a, "list_samples", None))
