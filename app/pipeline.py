"""流水线：串联 A → B → C，负责接口校验、耗时统计与错误隔离。

D 的职责边界：
* 只做“连接”和“校验”，不实现任何特征或评分逻辑；
* 每个阶段结束立刻按 contracts 校验，接口不符就立即报错并给出定位信息；
* 任何阶段的异常都被捕获成 status="error" 的结果，批量运行不会因单样本失败而中断。
"""
from __future__ import annotations

import time
import traceback
from typing import Dict, List, Optional, Tuple

from app.contracts import ContractError, FeatureBundle, Prediction, Sample
from app.registry import ModuleSet


def as_sample(obj) -> Sample:
    """把 A 返回的对象归一化成契约 Sample（字段同名即可，不拷贝数组）。"""
    if isinstance(obj, Sample):
        return obj
    return Sample(sample_id=obj.sample_id, category=obj.category, rgb=obj.rgb,
                  points=obj.points, pixel_index=obj.pixel_index,
                  image_shape=tuple(obj.image_shape),
                  input_valid_mask=obj.input_valid_mask,
                  preprocess_id=getattr(obj, "preprocess_id", "unknown"))


def as_bundle(obj) -> FeatureBundle:
    """把 B 返回的对象归一化成契约 FeatureBundle（C 只读取这些属性）。"""
    if isinstance(obj, FeatureBundle):
        return obj
    if isinstance(obj, dict):
        return FeatureBundle(**obj)
    return FeatureBundle(sample_id=obj.sample_id, preprocess_id=obj.preprocess_id,
                         features=obj.features,
                         feature_valid_mask=obj.feature_valid_mask,
                         feature_id=obj.feature_id)


class Pipeline:
    def __init__(self, modules: ModuleSet, detector=None, config: Optional[dict] = None):
        self.modules = modules
        self.cfg = config or {}
        self.detector = detector
        self.stage_timing: Dict[str, float] = {}

    # ---------------- 单阶段封装 ---------------- #
    def _timed(self, key: str, fn, *args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.stage_timing[key] = self.stage_timing.get(key, 0.0) + (time.perf_counter() - t0)
        return out

    # ---------------- A + B + C 单样本 ---------------- #
    def run_single(self, sample: Sample, with_features: bool = True
                   ) -> Tuple[Optional[Prediction], Optional[FeatureBundle], Dict]:
        """返回 (预测结果, 特征包, 诊断信息)。出错时 prediction.status == "error"。"""
        diag: Dict = {"stage": None, "error": None, "traceback": None}
        self.stage_timing = {}
        try:
            sample = as_sample(sample)
        except Exception as exc:                             # noqa: BLE001
            return None, None, {"stage": "A.normalize", "error": f"A 输出缺字段：{exc}",
                                "traceback": None}

        # --- A 的输出校验 ---
        diag["stage"] = "A.validate"
        try:
            t0 = time.perf_counter()
            sample.validate()
            self.stage_timing["A.validate"] = time.perf_counter() - t0
        except ContractError as exc:
            return self._fail(sample, diag, f"A 输出不符合契约：{exc}", self.stage_timing), None, diag

        # --- B ---
        diag["stage"] = "B.features"
        try:
            bundle = self._timed("B.features", self.modules.extract_features, sample, **self.cfg)
            bundle = as_bundle(bundle)
            bundle.validate(sample)
        except ContractError as exc:
            return self._fail(sample, diag, f"B 输出不符合契约：{exc}", self.stage_timing), None, diag
        except Exception as exc:                              # noqa: BLE001
            diag["traceback"] = traceback.format_exc(limit=3)
            return self._fail(sample, diag, f"B 计算异常：{exc}", self.stage_timing), None, diag

        # --- C ---
        diag["stage"] = "C.predict"
        try:
            if self.detector is None:
                raise RuntimeError("检测器未初始化（请先 build_bank）")
            pred = self._timed("C.predict", self.detector.predict, sample, bundle)
            if isinstance(pred, dict):
                pred = Prediction(**pred)
            pred.timing = dict(self.stage_timing)
            pred.validate(sample)
        except ContractError as exc:
            return self._fail(sample, diag, f"C 输出不符合契约：{exc}", self.stage_timing), bundle, diag
        except Exception as exc:                             # noqa: BLE001
            diag["traceback"] = traceback.format_exc(limit=3)
            return self._fail(sample, diag, f"C 计算异常：{exc}", self.stage_timing), bundle, diag

        diag["stage"] = "done"
        return pred, bundle, diag

    def _fail(self, sample: Sample, diag: Dict, msg: str, timing: Dict) -> Prediction:
        import numpy as np
        diag["error"] = msg
        shape = tuple(sample.image_shape)
        return Prediction(
            sample_id=sample.sample_id, model_id="error",
            point_scores=np.zeros(sample.n_points, dtype=np.float32),
            score_map=np.zeros(shape, dtype=np.float32),
            image_score=float("nan"),
            prediction_valid_mask=np.zeros(shape, dtype=bool),
            timing=dict(timing), status=f"error: {msg}",
        )

    # ---------------- 建库 ---------------- #
    def build_bank(self, samples: List[Sample]) -> dict:
        bundles: List[FeatureBundle] = []
        pairs: List = []
        failures = 0
        t0 = time.perf_counter()
        for s in samples:
            try:
                s = as_sample(s)
                s.validate()
                b = as_bundle(self.modules.extract_features(s, **self.cfg))
                b.validate(s)
                bundles.append(b)
                pairs.append((s, b))
            except Exception:                                # noqa: BLE001
                failures += 1
        if not bundles:
            raise RuntimeError("没有任何样本成功提取特征，无法建立特征库")
        self.detector = self.modules.Detector()
        t1 = time.perf_counter()
        try:
            self.detector.fit(pairs)          # C 需要 (Sample, FeatureBundle) 配对
        except TypeError:
            self.detector.fit(bundles)        # 兼容只接收 bundles 的检测器
        fit_time = time.perf_counter() - t1
        return {"n_samples": len(samples), "n_ok": len(bundles), "n_failed": failures,
                "feature_time_sec": round(t1 - t0, 2), "fit_time_sec": round(fit_time, 2),
                "model_id": getattr(self.detector, "model_id", "unknown"),
                "feature_dim": int(bundles[0].dim)}
