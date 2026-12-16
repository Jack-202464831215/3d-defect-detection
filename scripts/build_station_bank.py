"""Build + evaluate the fixed-station detector (plan A) for one station category.

Train on train/good only, standardise branches and calibrate the image threshold on
validation/good only, then report test metrics (test labels are used for reporting only).

Outputs in models/<category>/ (never the MVTec root models/):
  station_model.npz            occupancy / height statistics / RGB bank + validation stats
  thresholds_station_v1.json   validation-only image threshold
  eval_report_station.json     per-sample scores, per-branch & per-defect metrics

Usage:
  python scripts/build_station_bank.py --category gland_side
  python scripts/build_station_bank.py --category real_gemini2_hd --legacy --station free \
      --model-dir outputs/station_smoke   # background-free smoke test on old free-pose data
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.station import BRANCHES, StationConfig, StationModel  # noqa: E402
from evaluation.metrics import compute_image_metrics  # noqa: E402
from evaluation.threshold import calibrate_thresholds, evaluate_threshold_decisions  # noqa: E402
from preprocessing.mvtec import discover_scans  # noqa: E402
from preprocessing.station import SegConfig, load_station_frame  # noqa: E402

MODEL_FILE = "station_model.npz"
THRESHOLD_FILE = "thresholds_station_v1.json"
REPORT_FILE = "eval_report_station.json"


def load_frames(refs, seg_cfg, legacy, label):
    frames, failed = [], []
    for i, r in enumerate(refs, 1):
        try:
            frames.append((r, load_station_frame(r, seg_cfg, legacy=legacy)))
        except Exception as exc:  # report, never silently drop
            failed.append(dict(split=r.split, group=r.group, stem=r.xyz_path.stem, error=str(exc)))
        print(f"\r[load] {label} {i}/{len(refs)}", end="", flush=True)
    print(flush=True)
    return frames, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--category", required=True)
    parser.add_argument("--station", choices=("side", "top", "free"), default=None,
                        help="Default: 'station' field of camera_meta.json, else side")
    parser.add_argument("--legacy", action="store_true", help="No background reference: RANSAC plane segmentation")
    parser.add_argument("--model-dir", type=Path, default=None, help="Defaults to models/<category>/")
    parser.add_argument("--branches", default=",".join(BRANCHES))
    parser.add_argument("--threshold-mode", choices=("p95", "max_p95_sigma"), default="max_p95_sigma")
    args = parser.parse_args()

    started = perf_counter()
    cat_root = args.root / args.category
    model_dir = args.model_dir or (ROOT / "models" / args.category)
    if model_dir.resolve() == (ROOT / "models").resolve():
        raise ValueError("Refusing to write into root models/ (MVTec cable_gland deliverables).")
    meta_cam = {}
    if (cat_root / "camera_meta.json").is_file():
        meta_cam = json.loads((cat_root / "camera_meta.json").read_text(encoding="utf-8"))
    station = args.station or meta_cam.get("station") or "side"
    branches = tuple(b.strip() for b in args.branches.split(",") if b.strip())
    cfg = StationConfig(station=station, branches=branches)
    seg_cfg = SegConfig()

    refs, issues = discover_scans(args.root, args.category)
    blocking = [x for x in issues if not (x.startswith("Missing split:") and "test" in x)]
    if blocking:
        raise ValueError("Dataset issues found:\n" + "\n".join(blocking))
    train_refs = [r for r in refs if r.split == "train" and r.group == "good"]
    val_refs = [r for r in refs if r.split == "validation" and r.group == "good"]
    test_refs = [r for r in refs if r.split == "test"]
    print(f"{args.category} | station={station} | legacy={args.legacy} | train={len(train_refs)} "
          f"val={len(val_refs)} test={len(test_refs)} | branches={branches}", flush=True)

    train, bad_train = load_frames(train_refs, seg_cfg, args.legacy, "train")
    val, bad_val = load_frames(val_refs, seg_cfg, args.legacy, "validation")
    if bad_train or bad_val:
        raise ValueError(f"Unloadable train/validation captures (fix or remove them): {bad_train + bad_val}")
    if len(train) < 3 or len(val) < 2:
        raise ValueError("Need >=3 train/good and >=2 validation/good captures")

    model = StationModel.fit([f for _, f in train], cfg)
    model.meta = dict(model.meta, segmentation=dict(legacy=args.legacy, config=asdict(seg_cfg)))
    val_preds = model.calibrate([f for _, f in val])
    thr = calibrate_thresholds(val_preds, model.model_id, args.category, mode=args.threshold_mode)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / MODEL_FILE)
    (model_dir / THRESHOLD_FILE).write_text(json.dumps(thr, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {model_dir / MODEL_FILE} | val threshold ({thr['rule']}) = {thr['image_threshold']:.3f}", flush=True)

    report = dict(
        category=args.category, station=station, legacy=args.legacy, model_id=model.model_id,
        branches=list(branches), train_good=len(train), val_good=len(val), test_total=len(test_refs),
        threshold=thr["image_threshold"], threshold_rule=thr["rule"],
        validation=[dict(stem=r.xyz_path.stem, score=round(p["image_score"], 4),
                         branches={k: round(v, 3) for k, v in p["branch_scores"].items()})
                    for (r, _), p in zip(val, val_preds)],
    )

    if test_refs:
        test, bad_test = load_frames(test_refs, seg_cfg, args.legacy, "test")
        rows = []
        for r, f in test:
            p = model.predict(f)
            rows.append(dict(
                group=r.group, stem=r.xyz_path.stem, score=round(p["image_score"], 4),
                branches={k: round(v, 3) for k, v in p["branch_scores"].items()},
                pred="NG" if p["image_score"] > thr["image_threshold"] else "OK",
                registration=p["registration"], ms=round(p["timing"]["predict_seconds"] * 1000, 1),
            ))
        report["test_rows"] = rows
        report["test_unloadable"] = bad_test
        groups = np.array([row["group"] for row in rows])
        y = groups != "good"
        if y.any() and (~y).any():
            def metrics_for(scores, thr_val=None):
                out = dict(i_auroc=round(compute_image_metrics(y, scores)["i_auroc"], 4), per_defect={})
                for grp in sorted(set(groups) - {"good"}):
                    sel = (groups == grp) | (~y)
                    out["per_defect"][grp] = round(compute_image_metrics(y[sel], scores[sel])["i_auroc"], 4)
                if thr_val is not None:
                    out["decisions"] = evaluate_threshold_decisions(y, scores, thr_val)
                return out
            fused = np.array([row["score"] for row in rows])
            report["test_metrics"] = dict(fused=metrics_for(fused, thr["image_threshold"]))
            for b in branches:
                report["test_metrics"][b] = metrics_for(np.array([row["branches"][b] for row in rows]))
            print("\n=== Test (labels used for reporting only) ===")
            for k, m in report["test_metrics"].items():
                dec = m.get("decisions")
                extra = f" | FP={dec['fp']} FN={dec['fn']} normal_pass={dec['normal_pass_rate']:.2f}" if dec else ""
                print(f"  {k:10s} I-AUROC={m['i_auroc']:.3f} per_defect={m['per_defect']}{extra}")
        ms = [row["ms"] for row in rows]
        print(f"  predict time: median {np.median(ms):.0f} ms, max {np.max(ms):.0f} ms")
        if bad_test:
            print(f"  WARNING: {len(bad_test)} test captures could not be loaded: {bad_test}")

    report["seconds"] = round(perf_counter() - started, 1)
    (model_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done in {report['seconds']}s -> {model_dir / REPORT_FILE}")
    print(f"Live demo: python -m app.live_server --category {args.category} --model-dir {model_dir} --watch outputs/live_inbox")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
