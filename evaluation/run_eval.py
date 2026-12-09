"""Formal evaluation & ablation suite for 3D defect detection (Member E).

Usage:
    python -m evaluation.run_eval --category cable_gland --with-ablations
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector.model import Detector
from evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from evaluation.threshold import calibrate_thresholds, evaluate_threshold_decisions
from features.cache import cached_features
from features.descriptors import FeatureConfig, extract_features
from features.pilot import run_pilot
from preprocessing.annotations import load_test_ground_truth
from preprocessing.mvtec import ScanRef, discover_scans, load_sample


def _eval_configuration(
    name: str,
    train_refs: list[ScanRef],
    val_refs: list[ScanRef],
    test_refs: list[ScanRef],
    gt_masks: list[np.ndarray],
    fixed_fg_masks: list[np.ndarray],
    foreground: bool,
    feat_cfg: FeatureConfig,
    fit_kwargs: dict,
    cache_dir: Path,
    jump_thresh_m: float = 0.0,
    threshold_mode: str = "max_p95_sigma",
    save_model_path: Path | None = None,
    save_thr_path: Path | None = None,
) -> dict:
    def get_pair(ref: ScanRef):
        s = load_sample(ref, "m", foreground=foreground, jump_thresh_m=jump_thresh_m)
        if feat_cfg.method == "xyz":
            r = extract_features(s, feat_cfg)
        else:
            r, _ = cached_features(s, feat_cfg, cache_dir)
        return s, r

    t0 = perf_counter()
    det = Detector.fit(map(get_pair, train_refs), **fit_kwargs)
    fit_sec = perf_counter() - t0
    if save_model_path is not None:
        det.save(save_model_path)

    val_preds = []
    for ref in val_refs:
        s, r = get_pair(ref)
        val_preds.append(det.predict(s, r))
    thr_info = calibrate_thresholds(val_preds, det.model_id, train_refs[0].category, mode=threshold_mode)
    if save_thr_path is not None:
        save_thr_path.parent.mkdir(parents=True, exist_ok=True)
        save_thr_path.write_text(json.dumps(thr_info, indent=2) + "\n", encoding="utf-8")

    rows = []
    score_maps = []
    t_pred_total = 0.0
    for ref in test_refs:
        t_frame = perf_counter()
        s, r = get_pair(ref)
        pred = det.predict(s, r)
        el = perf_counter() - t_frame
        t_pred_total += el
        score_maps.append(pred["score_map"])
        rows.append({
            "sample_id": s.sample_id,
            "stem": ref.xyz_path.stem,
            "defect": ref.group,
            "is_anomaly": ref.group != "good",
            "n_points": int(len(s.points)),
            "image_score": float(pred["image_score"]),
            "predict_seconds": float(pred["timing"]["predict_seconds"]),
            "e2e_seconds": float(el),
        })

    y = np.array([r["is_anomaly"] for r in rows], dtype=bool)
    scores = np.array([r["image_score"] for r in rows], dtype=np.float64)
    n_pts = np.array([r["n_points"] for r in rows], dtype=np.float64)

    img_metrics = compute_image_metrics(y, scores, n_pts)
    pix_metrics = compute_pixel_metrics(score_maps, gt_masks, eval_masks=fixed_fg_masks, fill_value=None)
    thr_metrics = evaluate_threshold_decisions(y, scores, thr_info["image_threshold"])

    per_defect = {}
    for d in sorted({r["defect"] for r in rows}):
        sub_s = np.array([r["image_score"] for r in rows if r["defect"] == d])
        sub_d = {"n": int(len(sub_s)), "median": float(np.median(sub_s)),
                 "mean": float(np.mean(sub_s)), "min": float(sub_s.min()), "max": float(sub_s.max())}
        sub_d["hits"] = int((sub_s > thr_info["image_threshold"]).sum())
        if d != "good":
            mask_sel = np.array([(r["defect"] in ("good", d)) for r in rows])
            sub_d["i_auroc_vs_good"] = float(
                compute_image_metrics(y[mask_sel], scores[mask_sel])["i_auroc"]
            )
        per_defect[d] = sub_d

    return {
        "name": name,
        "model_id": det.model_id,
        "preprocess_id": det.metadata["preprocess_id"],
        "feature_id": feat_cfg.feature_id,
        "dimension": feat_cfg.dimension,
        "detector_config": {k: v for k, v in det.metadata.items() if k != "train_ids"},
        "fit_seconds": round(fit_sec, 3),
        "mean_e2e_ms": round(t_pred_total / len(test_refs) * 1000.0, 2),
        "image_metrics": img_metrics,
        "pixel_metrics": pix_metrics,
        "threshold_eval": thr_metrics,
        "validation_thresholds": thr_info,
        "per_defect": per_defect,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--category", default="cable_gland")
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/ab/cache"))
    ap.add_argument("--with-ablations", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("docs/results/formal_eval_v2.json"))
    args = ap.parse_args()

    scans, issues = discover_scans(args.data_root, args.category)
    if issues:
        raise ValueError("\n".join(issues))
    train_refs = [r for r in scans if r.split == "train" and r.group == "good"]
    val_refs = [r for r in scans if r.split == "validation" and r.group == "good"]
    test_refs = [r for r in scans if r.split == "test"]
    print(f"[{args.category}] train={len(train_refs)} val={len(val_refs)} test={len(test_refs)}", flush=True)

    # Pre-fix evaluation region on test set (foreground input mask union GT) once for fair comparison
    fixed_fg_masks = []
    gt_masks = []
    for ref in test_refs:
        s_fg = load_sample(ref, "m", foreground=True, jump_thresh_m=0.0)
        gt = load_test_ground_truth(ref, s_fg.image_shape)
        gt_masks.append(gt)
        fixed_fg_masks.append(s_fg.input_valid_mask | gt)

    # Ensure v2 pilot report exists (calibrated strictly on 3 train + 3 val scans)
    pilot_v2_path = Path("models/fpfh_v2_pilot.json")
    pilot_v2 = run_pilot(scans, "m", limit=3, foreground=True)
    pilot_v2_path.parent.mkdir(parents=True, exist_ok=True)
    pilot_v2_path.write_text(json.dumps(pilot_v2, indent=2) + "\n", encoding="utf-8")

    def _cfg_from_trial(pilot_dict: dict, idx: int) -> FeatureConfig:
        c = dict(pilot_dict["trials"][idx]["config"])
        if isinstance(c.get("viewpoint_m"), list):
            c["viewpoint_m"] = tuple(c["viewpoint_m"])
        return FeatureConfig(**c)

    fpfh_v2_cfg = _cfg_from_trial(pilot_v2, 1)  # Coordinate-conditioned multi-scale FPFH (D=69)
    xyz_v2_cfg = FeatureConfig("xyz", canonical_xyz=True)

    v2_fit = dict(
        capacity=25000, seed=42, sampling="greedy-coreset-v1",
        k_neighbors=5, score_smooth_px=3, aggregation="top64-mean",
        local_scale_norm=True, inpaint_holes=True,
    )
    v1_fit = dict(
        capacity=20000, seed=42, sampling="uniform-random-priority-v1",
        k_neighbors=1, score_smooth_px=0, aggregation="max-valid",
    )

    print("\n[1/2] Evaluating Canonical XYZ v2 Baseline (Foreground, D=3)...", flush=True)
    res_xyz_v2 = _eval_configuration(
        "XYZ-v2 (Foreground + SO3-Canonical + Coreset-LOF-5NN + Top64)",
        train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
        foreground=True, feat_cfg=xyz_v2_cfg, fit_kwargs=v2_fit, cache_dir=args.cache_dir,
        save_model_path=Path("models/xyz_v2_model.npz"),
        save_thr_path=Path("models/thresholds_xyz_v2.json"),
    )
    print(f"  XYZ-v2: I-AUROC={res_xyz_v2['image_metrics']['i_auroc']:.4f} | "
          f"P-AUROC(fg)={res_xyz_v2['pixel_metrics']['p_auroc_fg']:.4f} | "
          f"AUPRO@0.30={res_xyz_v2['pixel_metrics']['aupro_30_fg']:.4f}", flush=True)

    print("\n[2/2] Evaluating Upgraded FPFH v2 Main Method (Foreground, Multi-Scale + Pos, D=69)...", flush=True)
    res_fpfh_v2 = _eval_configuration(
        "FPFH-v2.1 Pure 3D (Margin2+Top64)",
        train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
        foreground=True, feat_cfg=fpfh_v2_cfg, fit_kwargs={**v2_fit, "aggregation": "top64-mean", "agg_margin_px": 2},
        jump_thresh_m=0.003, threshold_mode="p95", cache_dir=args.cache_dir,
        save_model_path=Path("models/fpfh_v2_model.npz"),
        save_thr_path=Path("models/thresholds_fpfh_v2.json"),
    )
    print(f"  FPFH-v2: I-AUROC={res_fpfh_v2['image_metrics']['i_auroc']:.4f} | "
          f"P-AUROC(fg)={res_fpfh_v2['pixel_metrics']['p_auroc_fg']:.4f} | "
          f"P-AUROC(full)={res_fpfh_v2['pixel_metrics']['p_auroc_full']:.4f} | "
          f"AUPRO@0.30={res_fpfh_v2['pixel_metrics']['aupro_30_fg']:.4f} | "
          f"PointCount-AUROC={res_fpfh_v2['image_metrics']['point_count_auroc_neg']:.4f}", flush=True)

    ablations = []
    if args.with_ablations:
        for name, jump, margin, mode in (
            ("Baseline-FPFH-v2", 0.0, 0, "max_p95_sigma"),
            ("Baseline-FPFH-v2-p95", 0.0, 0, "p95"),
            ("Ablation-P1-Jump3mm-Only", 0.003, 0, "p95"),
            ("Ablation-P1-Margin2-Top64", 0.003, 2, "p95"),
        ):
            print(name, flush=True)
            ablations.append(_eval_configuration(
                name, train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
                True, fpfh_v2_cfg, {**v2_fit, "agg_margin_px": margin}, args.cache_dir,
                jump_thresh_m=jump, threshold_mode=mode,
            ))
        print("\n[Ablation A] Foreground + Legacy Small-Scale FPFH v1 (1.49mm, 1NN+Max)...", flush=True)
        pilot_v1_path = Path("models/fpfh_pilot.json")
        if pilot_v1_path.is_file():
            pilot_v1 = json.loads(pilot_v1_path.read_text(encoding="utf-8"))
        else:
            pilot_v1 = run_pilot(scans, "m", limit=3, foreground=False)
        fpfh_v1_cfg = _cfg_from_trial(pilot_v1, 1)
        abl_fg_v1 = _eval_configuration(
            "Ablation-FG-only (v2 FG + v1 1.49mm FPFH + 1NN Max)",
            train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
            foreground=True, feat_cfg=fpfh_v1_cfg, fit_kwargs=v1_fit, cache_dir=args.cache_dir,
        )
        ablations.append({k: v for k, v in abl_fg_v1.items() if k != "rows"})

        print("[Ablation B1] Single-Scale Sharp FPFH Trial 0 (5.5mm, D=33)...", flush=True)
        abl_scale0 = _eval_configuration(
            "Ablation-SingleScale-5.5mm (D=33)",
            train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
            foreground=True, feat_cfg=_cfg_from_trial(pilot_v2, 0), fit_kwargs=v2_fit, cache_dir=args.cache_dir,
        )
        ablations.append({k: v for k, v in abl_scale0.items() if k != "rows"})

        print("[Ablation B2] Pure Multi-Scale FPFH without Coordinate Conditioning Trial 2 (D=66)...", flush=True)
        abl_scale2 = _eval_configuration(
            "Ablation-PureMultiScale-3.2+9.5mm-NoPos (D=66)",
            train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
            foreground=True, feat_cfg=_cfg_from_trial(pilot_v2, 2), fit_kwargs=v2_fit, cache_dir=args.cache_dir,
        )
        ablations.append({k: v for k, v in abl_scale2.items() if k != "rows"})

        print("[Ablation C1] Detector Scoring: v2 Features + Legacy 1NN-Max (No LOF, No Smooth)...", flush=True)
        abl_det_1nn = _eval_configuration(
            "Ablation-Detector-1NN-Max (No LOF / No Smooth)",
            train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
            foreground=True, feat_cfg=fpfh_v2_cfg, fit_kwargs=v1_fit, cache_dir=args.cache_dir,
        )
        ablations.append({k: v for k, v in abl_det_1nn.items() if k != "rows"})

        print("[Ablation C2] Detector Scoring: v2 Features + Coreset-5NN Raw Distance (No LOF Scale Norm)...", flush=True)
        abl_det_nolof = _eval_configuration(
            "Ablation-Detector-5NN-NoLOF-Top64",
            train_refs, val_refs, test_refs, gt_masks, fixed_fg_masks,
            foreground=True, feat_cfg=fpfh_v2_cfg,
            fit_kwargs={**v2_fit, "local_scale_norm": False}, cache_dir=args.cache_dir,
        )
        ablations.append({k: v for k, v in abl_det_nolof.items() if k != "rows"})

    report = {
        "category": args.category,
        "n_train": len(train_refs),
        "n_val": len(val_refs),
        "n_test": len(test_refs),
        "main_results": {
            "fpfh_v2": res_fpfh_v2,
            "xyz_v2": res_xyz_v2,
        },
        "ablations": ablations,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


    print("\n================ FORMAL EVALUATION SUMMARY ================")
    summary_items = [
        ("XYZ-v2 (FG SO3-Canonical)", res_xyz_v2),
        ("FPFH-v2.1 Pure 3D (Margin2+Top64)", res_fpfh_v2),
    ] + [(a["name"], a) for a in ablations]
    for title, item in summary_items:
        im = item["image_metrics"]
        pm = item["pixel_metrics"]
        print(f"  {title:<52} | I-AUROC={im['i_auroc']:.4f} | P-AUROC(fg)={pm['p_auroc_fg']:.4f} | "
              f"AUPRO={pm['aupro_30_fg']:.4f} | F1@ValThr={item['threshold_eval']['f1']:.4f}")
    print(f"\nSaved full evaluation report to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
