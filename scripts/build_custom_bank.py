"""Build isolated RGBD-2B + FPFH-v2.1 normal feature banks for a custom captured category.

Saves all artifacts under models/<category>/ (NEVER overwrites MVTec models in models/).
Compatible with:
  python -m app.live_server --category <category> --model-dir models/<category> --watch outputs/live_inbox

Usage:
  python scripts/build_custom_bank.py --category real_gemini2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.model import Detector  # noqa: E402
from detector.multimodal import MultimodalDetector, validation_stats  # noqa: E402
from evaluation.metrics import compute_image_metrics  # noqa: E402
from evaluation.threshold import calibrate_thresholds, evaluate_threshold_decisions  # noqa: E402
from features.cache import cached_features  # noqa: E402
from features.descriptors import FeatureConfig  # noqa: E402
from features.pilot import run_pilot  # noqa: E402
from features.rgb_backbone import RGBConfig  # noqa: E402
from preprocessing.mvtec import discover_scans, load_sample  # noqa: E402


def build_adaptive_pilot(train_refs, unit: str, out_path: Path) -> FeatureConfig:
    """Measure real median spacing on the first 3 normal scans and scale multi-scale FPFH radii."""
    base_report = run_pilot(train_refs, unit, limit=min(3, len(train_refs)), foreground=True)
    spacing = float(base_report["spacing_m"])
    # Reference MVTec cable_gland spacing is ~0.000236 m -> radii 3.2 mm & 9.5 mm, voxel 0.6 mm.
    # For Gemini 2 (~0.00040-0.00055 m spacing), keep radii scaled gently so neighborhood coverage stays >99%.
    scale = max(1.0, min(2.2, spacing / 0.00025))
    normal_r = round(0.0016 * scale, 5)
    fpfh_r1 = round(0.0032 * scale, 5)
    fpfh_r2 = round(0.0095 * scale, 5)
    voxel_sz = round(0.0006 * scale, 5)

    cfg = FeatureConfig(
        method="fpfh",
        normal_radius_m=normal_r,
        fpfh_radius_m=fpfh_r1,
        normal_max_nn=30,
        fpfh_max_nn=100,
        min_neighbors=5,
        viewpoint_m=(0.0, 0.0, 0.0),
        center_xyz=False,
        canonical_xyz=False,
        voxel_size_m=voxel_sz,
        smooth_px=0,
        l2_normalize=True,
        extra_fpfh_radius_m=fpfh_r2,
        pos_weight=6.0,
    )
    cfg_dict = dict(
        method=cfg.method,
        normal_radius_m=cfg.normal_radius_m,
        fpfh_radius_m=cfg.fpfh_radius_m,
        normal_max_nn=cfg.normal_max_nn,
        fpfh_max_nn=cfg.fpfh_max_nn,
        min_neighbors=cfg.min_neighbors,
        viewpoint_m=list(cfg.viewpoint_m),
        center_xyz=cfg.center_xyz,
        canonical_xyz=cfg.canonical_xyz,
        voxel_size_m=cfg.voxel_size_m,
        smooth_px=cfg.smooth_px,
        l2_normalize=cfg.l2_normalize,
        extra_fpfh_radius_m=cfg.extra_fpfh_radius_m,
        pos_weight=cfg.pos_weight,
    )
    # Match live_server.py schema: pilot["trials"][1]["config"]
    pilot_json = dict(
        spacing_m=spacing,
        scale_factor=round(scale, 3),
        foreground=True,
        trials=[
            {"config": cfg_dict, "feature_id": cfg.feature_id, "dimension": cfg.dimension},
            {"config": cfg_dict, "feature_id": cfg.feature_id, "dimension": cfg.dimension},
        ],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pilot_json, indent=2) + "\n", encoding="utf-8")
    print(
        f"Adaptive FPFH config | spacing={spacing*1000:.2f}mm (scale={scale:.2f}x) | "
        f"normal={normal_r*1000:.2f}mm | r1={fpfh_r1*1000:.2f}mm | r2={fpfh_r2*1000:.2f}mm | voxel={voxel_sz*1000:.2f}mm",
        flush=True,
    )
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--category", default="real_gemini2")
    parser.add_argument("--unit", choices=("m", "mm"), default="m")
    parser.add_argument("--model-dir", type=Path, default=None, help="Defaults to models/<category>/")
    parser.add_argument("--geo-capacity", type=int, default=15000)
    parser.add_argument("--rgb-capacity", type=int, default=6000)
    parser.add_argument("--aggregation", default="top32-mean")
    parser.add_argument("--agg-margin-px", type=int, default=1)
    args = parser.parse_args()

    started = perf_counter()
    model_dir = args.model_dir or (ROOT / "models" / args.category)
    if model_dir.resolve() == (ROOT / "models").resolve():
        raise ValueError("Refusing to write directly into root models/ (would overwrite MVTec cable_gland models).")
    model_dir.mkdir(parents=True, exist_ok=True)

    refs, issues = discover_scans(args.root, args.category)
    # Allow missing test split when user only captured train+validation so far
    blocking = [x for x in issues if not x.startswith("Missing split:") or "test" not in x]
    if blocking:
        raise ValueError(f"Dataset issues found:\n" + "\n".join(blocking))

    train = [r for r in refs if r.split == "train" and r.group == "good"]
    val = [r for r in refs if r.split == "validation" and r.group == "good"]
    test = [r for r in refs if r.split == "test"]
    if len(train) < 3 or len(val) < 2:
        raise ValueError(f"Need at least 3 train/good and 2 validation/good scans (got train={len(train)}, val={len(val)}).")

    print(f"Category: {args.category} | train/good={len(train)} | val/good={len(val)} | test={len(test)}", flush=True)
    cache_dir = ROOT / "outputs" / "ab" / "cache" / args.category
    geo_cfg = build_adaptive_pilot(train + val, args.unit, model_dir / "fpfh_v2_pilot.json")
    rgb_cfg = RGBConfig()

    def train_pairs(cfg):
        for r in train:
            s = load_sample(r, args.unit)
            yield s, cached_features(s, cfg, cache_dir)[0]

    fit_kw = dict(
        sampling="greedy-coreset-v1",
        k_neighbors=5,
        local_scale_norm=True,
        inpaint_holes=True,
        aggregation=args.aggregation,
        agg_margin_px=args.agg_margin_px,
    )
    geo = Detector.fit(train_pairs(geo_cfg), capacity=args.geo_capacity, score_smooth_px=3, **fit_kw)
    geo.save(model_dir / "fpfh_v2_model.npz")
    print(f"Saved geometry bank ({len(geo.bank)} pts) -> {model_dir / 'fpfh_v2_model.npz'}", flush=True)

    rgb = Detector.fit(
        train_pairs(rgb_cfg), capacity=args.rgb_capacity, pool_per_frame=400, score_smooth_px=5, **fit_kw
    )
    rgb.save(model_dir / "rgb_v2_model.npz")
    print(f"Saved RGB bank ({len(rgb.bank)} pts) -> {model_dir / 'rgb_v2_model.npz'}", flush=True)

    def run_branches(ref):
        s = load_sample(ref, args.unit)
        g = geo.predict(s, cached_features(s, geo_cfg, cache_dir)[0])
        b = rgb.predict(s, cached_features(s, rgb_cfg, cache_dir)[0])
        return s, g, b

    val_runs = [run_branches(r) for r in val]
    stats = {
        "geometry": validation_stats([v[1] for v in val_runs]),
        "rgb": validation_stats([v[2] for v in val_runs]),
    }
    rgbd = MultimodalDetector(geo, rgb, stats, "max")
    rgbd.save(model_dir / "rgbd_v2_model.npz")
    print(f"Saved RGBD-2B-Max model -> {model_dir / 'rgbd_v2_model.npz'}", flush=True)

    val_fpfh = [v[1] for v in val_runs]
    val_rgb = [v[2] for v in val_runs]
    val_rgbd = [rgbd.fuse(*v) for v in val_runs]

    thr_map = {}
    for key, model, preds in (
        ("fpfh", geo, val_fpfh),
        ("rgb", rgb, val_rgb),
        ("rgbd", rgbd, val_rgbd),
    ):
        thr = calibrate_thresholds(preds, model.model_id, args.category)
        thr_map[key] = thr
        (model_dir / f"thresholds_{key}_v2.json").write_text(json.dumps(thr, indent=2) + "\n", encoding="utf-8")
        print(f"Calibrated {key.upper()} threshold (val p95): {thr['image_threshold']:.4f}", flush=True)

    report = dict(
        category=args.category,
        model_dir=str(model_dir),
        train_good=len(train),
        val_good=len(val),
        test_total=len(test),
        thresholds={k: v["image_threshold"] for k, v in thr_map.items()},
        seconds=round(perf_counter() - started, 2),
    )

    if test:
        rows = []
        for r in test:
            s, g, b = run_branches(r)
            f = rgbd.fuse(s, g, b)
            rows.append(
                dict(
                    group=r.group,
                    stem=r.xyz_path.stem,
                    fg_points=len(s.points),
                    fpfh=round(float(g["image_score"]), 4),
                    rgb=round(float(b["image_score"]), 4),
                    rgbd=round(float(f["image_score"]), 4),
                    pred_rgbd="NG" if f["image_score"] > thr_map["rgbd"]["image_threshold"] else "OK",
                )
            )
        report["test_rows"] = rows
        groups = np.array([row["group"] for row in rows])
        y = groups != "good"
        if y.any() and (~y).any():
            metrics = {}
            for key in ("fpfh", "rgb", "rgbd"):
                sc = np.array([row[key] for row in rows], dtype=np.float64)
                thr_val = thr_map[key]["image_threshold"]
                per_def = {}
                for grp in sorted(set(groups) - {"good"}):
                    sel = (groups == grp) | (~y)
                    per_def[grp] = dict(
                        auroc=round(compute_image_metrics(y[sel], sc[sel])["i_auroc"], 4),
                        hits=int(np.sum((groups == grp) & (sc > thr_val))),
                        n=int(np.sum(groups == grp)),
                    )
                metrics[key] = dict(
                    i_auroc=round(compute_image_metrics(y, sc)["i_auroc"], 4),
                    decisions=evaluate_threshold_decisions(y, sc, thr_val),
                    per_defect=per_def,
                )
            report["test_metrics"] = metrics
            print("\n=== Test Set Results ===", flush=True)
            for key, m in metrics.items():
                d = m["decisions"]
                print(
                    f"  {key.upper():4s} | I-AUROC={m['i_auroc']:.4f} | F1={d['f1']:.4f} | "
                    f"FP={d['fp']} FN={d['fn']} | per_defect={m['per_defect']}",
                    flush=True,
                )
        else:
            ok_cnt = sum(1 for row in rows if row["pred_rgbd"] == "OK")
            print(f"\nTest sanity check (single-class): {ok_cnt}/{len(rows)} predicted OK by RGBD-2B.", flush=True)

    (model_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDone in {report['seconds']}s. Next, launch live Slide-13 demo with:")
    print(f"  python -m app.live_server --category {args.category} --model-dir models/{args.category} --watch outputs/live_inbox")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
