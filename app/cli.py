"""统一对外入口（D 维护）。

四个运行能力，对应《分工范围.md》第三节：
    check        集成检查：接口是否可替换、字段是否合规
    build-bank   建立正常特征库
    predict      单样本预测与展示
    batch        批量预测并评测

附加演示入口：
    demo         模拟数据端到端演示
    demo-real    真实数据 + 模拟特征/检测器演示
    demo-mvtec   真实数据 + 真实 A/B/C 模块与正式模型端到端演示
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import datetime as _dt
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import export, render                                   # noqa: E402
from app.contracts import CONTRACT_VERSION, Prediction, Sample   # noqa: E402
from app.mocks import build_mock_dataset, make_sample            # noqa: E402
from app.pipeline import Pipeline, as_sample                     # noqa: E402
from app.registry import load_modules                            # noqa: E402


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _load_threshold_file(method: str) -> Optional[dict]:
    p = ROOT / "models" / f"thresholds_{method}_v2.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _run_and_export(
    samples: List[Sample],
    labels: Optional[List],
    pipeline: Pipeline,
    out_dir: str,
    tag: str = "",
    gt_masks: Optional[List[Optional[np.ndarray]]] = None,
    pixel_threshold: Optional[float] = None,
    image_threshold: Optional[float] = None,
) -> dict:
    samples = [as_sample(s) for s in samples]
    preds, rows, items = [], [], []
    t0 = time.perf_counter()
    for i, s in enumerate(samples):
        pred, _, diag = pipeline.run_single(s)
        preds.append(pred)
        gt = labels[i] if labels else None
        row = export.collect_row(s, pred, gt=gt)
        if image_threshold is not None and np.isfinite(pred.image_score):
            row["pred_anomalous"] = bool(pred.image_score > image_threshold)
        rows.append(row)
        if pred.status != "ok":
            print(f"  [{s.sample_id}] 失败：{diag.get('error')}", flush=True)

    vmin, vmax = export.compute_score_range(preds)
    os.makedirs(out_dir, exist_ok=True)
    gt_list = gt_masks or [None] * len(samples)
    lab_list = labels or [None] * len(samples)
    for s, p, lab, gtm in zip(samples, preds, lab_list, gt_list):
        suffix = tag
        if image_threshold is not None and np.isfinite(p.image_score):
            verdict = "异常" if p.image_score > image_threshold else "正常"
            suffix = (f"{tag} · 判定:{verdict}" if tag else f"判定:{verdict}")
        fig = render.make_figure(
            s, p, vmin=vmin, vmax=vmax, threshold=pixel_threshold, gt_mask=gtm,
            is_mock=pipeline.modules.is_mock, title_suffix=suffix,
        )
        png = render.figure_to_bytes(fig)
        items.append({
            "sample_id": s.sample_id,
            "category": s.category,
            "image_score": float(p.image_score) if np.isfinite(p.image_score) else -1.0,
            "status": p.status,
            "png_b64": export._b64(png),
            "gt": lab,
        })

    meta = {
        "contract_version": CONTRACT_VERSION,
        "model_id": rows[0]["model_id"] if rows else "-",
        "is_mock": pipeline.modules.is_mock,
        "time": _now(),
        "vmin": vmin,
        "vmax": vmax,
        "n_samples": len(samples),
        "modules": pipeline.modules.name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if image_threshold is not None:
        meta["image_threshold"] = round(float(image_threshold), 6)
    if pixel_threshold is not None:
        meta["pixel_threshold"] = round(float(pixel_threshold), 6)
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


def _subsample_sample(sample: Sample, max_points: int) -> Sample:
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
    by_defect = {}
    for it in test_items:
        by_defect.setdefault(it["defect"], []).append(it)
    picked = []
    for _, lst in sorted(by_defect.items()):
        picked += lst[: args.per_defect]
    picked = picked[: args.n_test_max]

    print(f"[数据] 类别 {args.category}：训练 {len(train_items)}，测试取样 {len(picked)}")
    t0 = time.perf_counter()
    train = [_subsample_sample(load_sample(i["path"]), args.max_points) for i in train_items]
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


def _prepare_real_pipeline(method: str, model_path: str = "", version: str = "auto"):
    modules = load_modules("real")
    if modules.load_detector is None:
        raise SystemExit("modules/c.py 未提供 load_detector")
    import modules.b as _b
    detector = modules.load_detector(model_path=model_path or None, method=method, version=version)
    meta_proc = detector.metadata.get("preprocess_id", "")
    is_fg = meta_proc.startswith("mvtec-v2-fg")
    if is_fg:
        jump_m = float(meta_proc.rsplit("-j", 1)[1]) / 1000
        modules = replace(modules, load_sample=partial(modules.load_sample, jump_thresh_m=jump_m))
    cfg_ver = "v2" if is_fg else "v1"
    cfg = _b.pilot_config(method, version=cfg_ver)
    pipeline = Pipeline(modules, detector=detector, config=cfg)
    thr = _load_threshold_file(method) if is_fg else None
    if thr and thr.get("model_id") != detector.model_id:
        thr = None
    return modules, pipeline, detector, is_fg, thr


def cmd_demo_mvtec(args) -> int:
    """真实 MVTec 数据 + A/B/C 真实模块 + 正式特征库，端到端演示。"""
    import modules.a as _a
    modules, pipeline, detector, is_fg, thr = _prepare_real_pipeline(
        args.method, args.model, args.version
    )
    items = modules.list_samples(args.data_root, args.category)
    tests = [i for i in items if i["split"] == "test"]
    by_defect = {}
    for it in tests:
        by_defect.setdefault(it["defect"], []).append(it)
    picked = []
    for _, lst in sorted(by_defect.items()):
        picked += lst[: args.per_defect]
    picked = picked[: args.n_test_max]

    print(f"[模块] {modules.name} / 类别 {args.category} / 方法 {args.method} / 前景净化={is_fg}")
    print(f"[模型] {detector.model_id}  样本 {len(picked)} 个")

    samples, labels, gt_masks = [], [], []
    for it in picked:
        samples.append(modules.load_sample(it["path"], foreground=is_fg))
        labels.append(it["label"] or "good")
        gt_masks.append(_a.load_gt_mask(it["path"]) if args.show_gt else None)

    res = _run_and_export(
        samples, labels, pipeline, args.out, tag=args.category,
        gt_masks=gt_masks,
        pixel_threshold=thr["pixel_threshold"] if thr else None,
        image_threshold=thr["image_threshold"] if thr else None,
    )
    meta = res["meta"]
    meta["note"] = f"真实 MVTec 3D-AD + A/B/C 真实模块；方法 {args.method}（前景净化={is_fg}）"
    meta["category"] = args.category
    meta["method"] = args.method
    export.write_meta(os.path.join(args.out, "run_meta.json"), meta)
    print(f"[完成] {args.out}/index.html  ({meta['elapsed_sec']} s)")
    return 0


def cmd_predict(args) -> int:
    modules = load_modules(args.mode)
    gt_mask = None
    thr = None
    if args.mock or modules.is_mock:
        sample = make_sample("live_demo", defect=args.defect, seed=args.seed)
        train, _ = build_mock_dataset(n_normal=8, n_anomalous=0)
        pipeline = Pipeline(modules)
        pipeline.build_bank(train)
    else:
        if not args.path:
            raise SystemExit("真实模式下单样本预测请提供 --path <.../xyz/000.tiff>")
        import modules.a as _a
        modules, pipeline, _, is_fg, thr = _prepare_real_pipeline(args.method, args.model, "auto")
        sample = modules.load_sample(args.path, foreground=is_fg)
        if args.show_gt and "/test/" in args.path.replace("\\", "/"):
            gt_mask = _a.load_gt_mask(args.path)
    res = _run_and_export(
        [sample], [None], pipeline, args.out, tag="单样本",
        gt_masks=[gt_mask],
        pixel_threshold=thr["pixel_threshold"] if thr else None,
        image_threshold=thr["image_threshold"] if thr else None,
    )
    failed = [p for p in res["preds"] if p.status != "ok"]
    if failed:
        for pred in failed:
            print(f"[预测失败] {pred.sample_id} ({pred.status})", file=sys.stderr)
        return 1
    print(f"[完成] {args.out}/index.html")
    return 0


def cmd_build_bank(args) -> int:
    modules = load_modules(args.mode)
    if modules.is_mock:
        train, _ = build_mock_dataset(n_normal=args.n_normal, n_anomalous=0)
        pipeline = Pipeline(modules)
        info = pipeline.build_bank(train)
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "bank_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print(json.dumps(info, ensure_ascii=False, indent=1))
        return 0

    import modules.b as _b
    cfg = _b.pilot_config(args.method, version="v2")
    items = modules.list_samples(args.data_root, args.category)
    train_items = [i for i in items if i["split"] == "train" and i["defect"] == "good"]
    if args.limit > 0:
        train_items = train_items[: args.limit]
    samples = [modules.load_sample(i["path"], foreground=True) for i in train_items]
    pipeline = Pipeline(modules, config=cfg)
    info = pipeline.build_bank(samples)
    os.makedirs(args.out, exist_ok=True)
    model_file = os.path.join(args.out, f"{args.method}_v2_model.npz")
    pipeline.detector.save(model_file)
    info["model_path"] = model_file
    with open(os.path.join(args.out, "bank_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_batch(args) -> int:
    """真实测试集批量预测、指标计算与 HTML/CSV 导出。"""
    import modules.a as _a
    from evaluation.metrics import compute_image_metrics, compute_pixel_metrics
    from evaluation.threshold import evaluate_threshold_decisions

    modules, pipeline, _, is_fg, thr = _prepare_real_pipeline(args.method, args.model, "auto")
    items = [i for i in modules.list_samples(args.data_root, args.category) if i["split"] == "test"]
    if args.limit > 0:
        items = items[: args.limit]

    samples, labels, gt_masks, fixed_fg = [], [], [], []
    for it in items:
        s = modules.load_sample(it["path"], foreground=is_fg)
        gtm = _a.load_gt_mask(it["path"])
        samples.append(s)
        labels.append(it["label"] or "good")
        gt_masks.append(gtm if args.show_gt else None)
        s_fg = s if s.preprocess_id.endswith("-j0") and is_fg else modules.load_sample(
            it["path"], foreground=True, jump_thresh_m=0.0
        )
        fixed_fg.append(s_fg.input_valid_mask | gtm)

    res = _run_and_export(
        samples, labels, pipeline, args.out, tag=args.category,
        gt_masks=gt_masks,
        pixel_threshold=thr["pixel_threshold"] if thr else None,
        image_threshold=thr["image_threshold"] if thr else None,
    )
    y = np.array([it["defect"] != "good" for it in items], dtype=bool)
    scores = np.array([p.image_score for p in res["preds"]], dtype=np.float64)
    n_pts = np.array([s.n_points for s in samples], dtype=np.float64)
    all_gts = [_a.load_gt_mask(it["path"]) for it in items]
    smaps = [p.score_map for p in res["preds"]]

    eval_summary = {
        "image_metrics": compute_image_metrics(y, scores, n_pts),
        "pixel_metrics": compute_pixel_metrics(smaps, all_gts, eval_masks=fixed_fg),
    }
    if thr:
        eval_summary["threshold_eval"] = evaluate_threshold_decisions(y, scores, thr["image_threshold"])
    res["meta"]["evaluation"] = eval_summary
    export.write_meta(os.path.join(args.out, "run_meta.json"), res["meta"])
    print(json.dumps(eval_summary, ensure_ascii=False, indent=2))
    print(f"[完成] {args.out}/index.html  ({res['meta']['elapsed_sec']} s)")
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
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--category", default="cable_gland")
    p.add_argument("--n-train", type=int, default=30)
    p.add_argument("--per-defect", type=int, default=2)
    p.add_argument("--n-test-max", type=int, default=12)
    p.add_argument("--max-points", type=int, default=30000)
    p.add_argument("--out", default="outputs/demo_real")
    p.set_defaults(func=cmd_demo_real)

    p = sub.add_parser("demo-mvtec", help="真实数据 + 真实模块端到端演示")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--category", default="cable_gland")
    p.add_argument("--method", default="fpfh", choices=["xyz", "fpfh", "rgb", "rgbd"])
    p.add_argument("--version", default="auto", choices=["auto", "v2", "v1"])
    p.add_argument("--model", default="")
    p.add_argument("--per-defect", type=int, default=2)
    p.add_argument("--n-test-max", type=int, default=10)
    p.add_argument("--show-gt", action="store_true", default=True)
    p.add_argument("--out", default="outputs/mvtec_demo")
    p.set_defaults(func=cmd_demo_mvtec)

    p = sub.add_parser("predict", help="单样本预测")
    p.add_argument("--path", default="")
    p.add_argument("--method", default="fpfh", choices=["xyz", "fpfh", "rgb", "rgbd"])
    p.add_argument("--model", default="")
    p.add_argument("--show-gt", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--defect", default="dent", choices=["dent", "hole", "scratch", "none"])
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="outputs/one")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("build-bank", help="建立正常特征库")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--category", default="cable_gland")
    p.add_argument("--method", default="fpfh", choices=["xyz", "fpfh"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n-normal", type=int, default=12)
    p.add_argument("--out", default="outputs/bank")
    p.set_defaults(func=cmd_build_bank)

    p = sub.add_parser("batch", help="测试集批量预测与指标评测")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--category", default="cable_gland")
    p.add_argument("--method", default="fpfh", choices=["xyz", "fpfh", "rgb", "rgbd"])
    p.add_argument("--model", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--show-gt", action="store_true", default=True)
    p.add_argument("--out", default="outputs/batch_eval")
    p.set_defaults(func=cmd_batch)

    args = ap.parse_args(argv)
    if getattr(args, "mode", None) is None:
        args.mode = "auto"
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
