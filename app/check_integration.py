"""集成检查（对应《分工范围.md》的“节点 1：接口可替换”）。

检查内容
--------
1. 模块来源：当前用的是真实模块还是模拟模块；
2. 正向检查：A/B/C 三段输出是否全部通过契约校验；
3. 负向检查：故意构造违约数据，确认校验器**真的会报错**（避免“检查永远通过”）；
4. 计时：各阶段耗时是否可获取。

返回 True/False，可直接作为验收脚本。
"""
from __future__ import annotations

import os
import sys
import time
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.contracts import CONTRACT_VERSION, ContractError, Sample  # noqa: E402
from app.mocks import build_mock_dataset, make_sample              # noqa: E402
from app.pipeline import Pipeline                                  # noqa: E402
from app.registry import load_modules                             # noqa: E402

OK = "PASS"
BAD = "FAIL"


def _line(name: str, ok: bool, detail: str = "") -> Tuple[str, bool, str]:
    return (name, ok, detail)


def run_checks(mode: str = "auto", verbose: bool = True) -> bool:
    results: List[Tuple[str, bool, str]] = []
    results.append(_line("契约版本", True, CONTRACT_VERSION))

    modules = load_modules(mode)
    results.append(_line("模块来源", True,
                         f"{modules.name}（{'模拟' if modules.is_mock else '真实'}）"
                         + (f" — {modules.note}" if modules.note else "")))

    # ---------- 正向：模拟/真实数据走完整链路 ----------
    train, tests = build_mock_dataset(n_normal=4, n_anomalous=2)
    pipe = Pipeline(modules)
    t0 = time.perf_counter()
    try:
        info = pipe.build_bank(train)
        results.append(_line("建库", True,
                             f"{info['n_ok']}/{info['n_samples']} 样本，"
                             f"特征维度 {info['feature_dim']}，"
                             f"耗时 {info['fit_time_sec']}s"))
    except Exception as exc:                              # noqa: BLE001
        results.append(_line("建库", False, str(exc)))
        pipe = None

    if pipe is not None:
        for name, s in zip(("正常样本", "缺陷样本"), [tests[0][0], tests[1][0]]):
            pred, bundle, diag = pipe.run_single(s)
            ok = pred is not None and pred.status == "ok"
            detail = (f"{pred.status}" if pred is not None else "无输出")
            if ok:
                detail = (f"点数 {s.n_points}, 物体分数 {pred.image_score:.4f}, "
                          f"耗时 {sum(pred.timing.values())*1000:.0f} ms")
            results.append(_line(f"链路 · {name}", ok, detail))

        # 耗时字段
        p = pipe.run_single(tests[0][0])[0]
        has_timing = bool(p.timing) and all(k in p.timing for k in
                                            ("B.features", "C.predict"))
        results.append(_line("耗时统计", has_timing, str({k: round(v, 4) for k, v in p.timing.items()})))

    # ---------- 负向：校验器必须能抓出违约 ----------
    base = make_sample("neg", seed=3)
    broken = [
        ("points 维度错误", Sample(base.sample_id, base.category, base.rgb,
                                   base.points[:, :2], base.pixel_index,
                                   base.image_shape, base.input_valid_mask,
                                   base.preprocess_id)),
        ("pixel_index 长度不符", Sample(base.sample_id, base.category, base.rgb,
                                        base.points, base.pixel_index[:-5],
                                        base.image_shape, base.input_valid_mask,
                                        base.preprocess_id)),
        ("image_shape 与 rgb 不一致", Sample(base.sample_id, base.category, base.rgb,
                                             base.points, base.pixel_index,
                                             (10, 10), base.input_valid_mask,
                                             base.preprocess_id)),
    ]
    for name, s in broken:
        try:
            s.validate()
            results.append(_line(f"负向 · {name}", False, "未报错（校验器失效！）"))
        except ContractError as exc:
            results.append(_line(f"负向 · {name}", True, f"已捕获：{str(exc)[:46]}"))

    # pixel_index 重复
    dup = base.pixel_index.copy()
    if len(dup) > 1:
        dup[1] = dup[0]
    try:
        Sample(base.sample_id, base.category, base.rgb, base.points, dup,
               base.image_shape, base.input_valid_mask,
               base.preprocess_id).validate()
        results.append(_line("负向 · pixel_index 重复", False, "未报错（校验器失效！）"))
    except ContractError as exc:
        results.append(_line("负向 · pixel_index 重复", True, f"已捕获：{str(exc)[:46]}"))

    if verbose:
        print(f"\n集成检查（契约 {CONTRACT_VERSION}，模式 {mode}）")
        print("-" * 78)
        for name, ok, detail in results:
            print(f"  [{OK if ok else BAD}] {name:<26} {detail}")
        print("-" * 78)
        n_ok = sum(1 for _, ok, _ in results if ok)
        print(f"  结果：{n_ok}/{len(results)} 通过")
        if modules.is_mock:
            print("  提示：当前为模拟模块，真实 A/B/C 交付后请重新运行本检查。")
    return all(ok for _, ok, _ in results)


if __name__ == "__main__":
    raise SystemExit(0 if run_checks(sys.argv[1] if len(sys.argv) > 1 else "auto") else 1)
