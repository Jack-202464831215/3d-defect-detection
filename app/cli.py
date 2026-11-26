"""统一对外入口（D 维护）。

四个运行能力，对应《分工范围.md》第三节：
    check        集成检查：接口是否可替换、字段是否合规
    build-bank   建立正常特征库
    predict      单样本预测与展示
    batch        批量预测并评测

示例
----
    python -m app.cli check
    python -m app.cli demo --n-normal 10 --n-test 8 --out outputs/demo
    python -m app.cli predict --mock --defect dent --out outputs/one
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from typing import List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import export, render                      # noqa: E402
from app.contracts import CONTRACT_VERSION, Prediction, Sample   # noqa: E402
from app.mocks import build_mock_dataset, make_sample            # noqa: E402
from app.pipeline import Pipeline, as_sample         # noqa: E402
from app.registry import load_modules                # noqa: E402


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _run_and_export(samples: List[Sample], labels: Optional[List], pipeline: Pipeline,
                    out_dir: str, tag: str = "") -> dict:
    samples = [as_sample(s) for s in samples]      # A 返回的对象字段同名但方法不同
    preds, rows, items = [], [], []
    t0 = time.perf_counter()
    for i, s in enumerate(samples):
        pred, _, diag = pipeline.run_single(s)
        preds.append(pred)
        gt = labels[i] if labels else None
        rows.append(export.collect_row(s, pred, gt=gt))
        if pred.status != "ok":
            print(f"  [{s.sample_id}] 失败：{diag.get('error')}", flush=True)

    vmax = export.compute_vmax(preds)
    os.makedirs(out_dir, exist_ok=True)
    for s, p, lab in zip(samples, preds, labels or [None] * len(samples)):
        fig = render.make_figure(s, p, vmax=vmax, is_mock=pipeline.modules.is_mock,
                                 title_suffix=tag)
        png = render.figure_to_bytes(fig)
        items.append({"sample_id": s.sample_id, "category": s.category,
                      "image_score": float(p.image_score) if np.isfinite(p.image_score) else -1.0,
                      "status": p.status, "png_b64": export._b64(png), "gt": lab})

    meta = {"contract_version": CONTRACT_VERSION, "model_id": rows[0]["model_id"] if rows else "-",
            "is_mock": pipeline.modules.is_mock, "time": _now(),
            "vmax": round(vmax, 6), "n_samples": len(samples),
            "modules": pipeline.modules.name,
            "elapsed_sec": round(time.perf_counter() - t0, 2)}
    export.write_html(os.path.join(out_dir, "index.html"), items, meta)
    export.write_csv(os.path.join(out_dir, "results.csv"), rows)
    export.write_meta(os.path.join(out_dir, "run_meta.json"), meta)
    return {"meta": meta, "rows": rows, "preds": preds}


# --------------------------------------------------------------------------- #
def cmd_check(args) -> int:
    from app.check_integration import run_checks
    return 0 if run_checks(args.mode) else 1


def cmd_demo(args) -> int:
    modules = load_modules("mock")
    train, tests = build_mock_dataset(n_normal=args.n_normal, n_anomalous=args.n_test)
    pipeline = Pipeline(modules)
    info = pipeline.build_bank(train)
    print(f"[建库] {json.dumps(info, ensure_ascii=False)}")
    samples = [t[0] for t in tests]
    labels = [t[1] for t in tests]
    res = _run_and_export(samples, labels, pipeline, args.out, tag="DEMO")
    print(f"[完成] {args.out}/index.html  ({res['meta']['elapsed_sec']} s)")
    return 0


def _subsample_sample(sample: Sample, max_points: int, seed: int = 0) -> Sample:
    """等间隔抽稀点数（保持 pixel_index 对齐）。仅用于界面演示，正式评测不得使用。"""
    n = sample.n_points
    if n <= max_points:
        return sample
    idx = np.linspace(0, n - 1, max_points).astype(np.int64)
    return Sample(sample.sample_id, sample.category, sample.rgb,
                  sample.points[idx], sample.pixel_index[idx], sample.image_shape,
                  sample.input_valid_mask, sample.preprocess_id + "+sub")


def cmd_demo_real(args) -> int:
    """用真实 MVTec 数据 + 参考读取器跑通全流程（特征与检测器仍为模拟）。"""
    from app.reference.a_mvtec_reader import list_samples, load_sample

    items = list_samples(args.data_root, args.category)
    train_items = [i for i in items if i["split"] == "train"][: args.n_train]
    test_items = [i for i in items if i["split"] == "test"]
    # 每个缺陷类型各取若干个，保证演示覆盖多种缺陷
    by_defect = {}
    for it in test_items:
        by_defect.setdefault(it["defect"], []).append(it)
    picked = []
    for d, lst in sorted(by_defect.items()):
        picked += lst[: args.per_defect]
    picked = picked[: args.n_test_max]

    print(f"[数据] 类别 {args.category}：训练 {len(train_items)}，测试取样 {len(picked)}")
    t0 = time.perf_counter()
    train = [_subsample_sample(load_sample(i["path"]), args.max_points)
             for i in train_items]
    print(f"[读取] 训练集 {len(train)} 个，耗时 {time.perf_counter()-t0:.1f}s")

    modules = load_modules("mock")
    pipeline = Pipeline(modules)
    info = pipeline.build_bank(train)
    print(f"[建库] {json.dumps(info, ensure_ascii=False)}")

    samples, labels = [], []
    for it in picked:
        s = _subsample_sample(load_sample(it["path"]), args.max_points)
        samples.append(s)
        labels.append(it["label"] or "good")

    res = _run_and_export(samples, labels, pipeline, args.out, tag=args.category)
    meta = res["meta"]
    meta["note"] = ("数据为真实 MVTec 3D-AD；特征与检测器仍为 MOCK，"
                    "点云已抽稀至 %d 点用于演示" % args.max_points)
    export.write_meta(os.path.join(args.out, "run_meta.json"), meta)
    print(f"[完成] {args.out}/index.html  ({meta['elapsed_sec']} s)")
    return 0


def cmd_demo_mvtec(args) -> int:
    """真实 MVTec 数据 + A/B/C 真实模块 + C 交付的模型，端到端跑一遍。"""
    modules = load_modules("real")
    if modules.load_detector is None:
        raise SystemExit("modules/c.py 未提供 load_detector")

    detector = modules.load_detector(model_path=args.model or None, method=args.method)
    if args.method == "fpfh":
        import modules.b as _b
        cfg = _b.pilot_config("fpfh")
    else:
        cfg = {"method": "xyz"}
    pipeline = Pipeline(modules, detector=detector, config=cfg)

    items = modules.list_samples(args.data_root, args.category)
    tests = [i for i in items if i["split"] == "test"]
    by_defect = {}
    for it in tests:
        by_defect.setdefault(it["defect"], []).append(it)
    picked = []
    for d, lst in sorted(by_defect.items()):
        picked += lst[: args.per_defect]
    picked = picked[: args.n_test_max]

    print(f"[模块] {modules.name} / 类别 {args.category} / 方法 {args.method}")
    print(f"[模型] {detector.model_id}  feature={args.method}  样本 {len(picked)} 个")

    samples, labels = [], []
    for it in picked:
        samples.append(modules.load_sample(it["path"]))
        labels.append(it["label"] or "good")

    res = _run_and_export(samples, labels, pipeline, args.out, tag=args.category)
    meta = res["meta"]
    meta["note"] = ("真实 MVTec 3D-AD 数据 + A/B/C 真实模块 + C 交付模型；"
                    f"方法 {args.method}，未做任何抽稀")
    meta["category"] = args.category
    meta["method"] = args.method
    export.write_meta(os.path.join(args.out, "run_meta.json"), meta)
    print(f"[完成] {args.out}/index.html  ({meta['elapsed_sec']} s)")
    return 0


def cmd_predict(args) -> int:
    modules = load_modules(args.mode)
    if args.mock or modules.is_mock:
        sample = make_sample("live_demo", defect=args.defect, seed=args.seed)
        train, _ = build_mock_dataset(n_normal=8, n_anomalous=0)
    else:
        sample = modules.load_sample(args.path)
        train = []
        raise SystemExit("真实模式需要先用 build-bank 建立特征库；本命令当前仅支持模拟演示。")

    pipeline = Pipeline(modules)
    pipeline.build_bank(train)
    res = _run_and_export([sample], [None], pipeline, args.out, tag="单样本")
    print(f"[完成] {args.out}/index.html")
    return 0


def cmd_build_bank(args) -> int:
    modules = load_modules(args.mode)
    if modules.is_mock:
        train, _ = build_mock_dataset(n_normal=args.n_normal, n_anomalous=0)
    else:
        raise SystemExit("真实模式下请由 A 提供样本清单后调用。")
    pipeline = Pipeline(modules)
    info = pipeline.build_bank(train)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bank_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="app", description="3D 缺陷检测系统 · 统一入口")
    ap.add_argument("--mode", default="auto", choices=["auto", "mock", "real"],
                    help="模块来源：auto 自动检测 / mock 强制模拟 / real 强制真实")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="集成检查")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("demo", help="模拟数据端到端演示")
    p.add_argument("--n-normal", type=int, default=10)
    p.add_argument("--n-test", type=int, default=8)
    p.add_argument("--out", default="outputs/demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("demo-real", help="真实数据端到端演示（特征/检测为模拟）")
    p.add_argument("--data-root", default="data/mvtec3d")
    p.add_argument("--category", default="bagel")
    p.add_argument("--n-train", type=int, default=30)
    p.add_argument("--per-defect", type=int, default=2)
    p.add_argument("--n-test-max", type=int, default=12)
    p.add_argument("--max-points", type=int, default=30000)
    p.add_argument("--out", default="outputs/bagel_demo")
    p.set_defaults(func=cmd_demo_real)

    p = sub.add_parser("demo-mvtec", help="真实数据 + 真实模块端到端演示")
    p.add_argument("--data-root", default="data/mvtec3d")
    p.add_argument("--category", default="cable_gland")
    p.add_argument("--method", default="xyz", choices=["xyz", "fpfh"])
    p.add_argument("--model", default="")
    p.add_argument("--per-defect", type=int, default=2)
    p.add_argument("--n-test-max", type=int, default=10)
    p.add_argument("--out", default="outputs/mvtec_demo")
    p.set_defaults(func=cmd_demo_mvtec)

    p = sub.add_parser("predict", help="单样本预测")
    p.add_argument("--path", default="")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--defect", default="dent", choices=["dent", "hole", "scratch", "none"])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="outputs/one")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("build-bank", help="建立正常特征库")
    p.add_argument("--n-normal", type=int, default=12)
    p.add_argument("--out", default="outputs/bank")
    p.set_defaults(func=cmd_build_bank)

    args = ap.parse_args(argv)
    if getattr(args, "mode", None) is None:
        args.mode = "auto"
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
