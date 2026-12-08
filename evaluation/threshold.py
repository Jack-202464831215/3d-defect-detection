"""Validation-only threshold selection rule (Member E).

Thresholds are calibrated strictly on `validation/good` normal scans without
touching any test scan or ground-truth defect mask.
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np


def calibrate_thresholds(
    val_predictions: List[Dict],
    model_id: str,
    category: str,
    image_quantile: float = 0.95,
    sigma_k: float = 2.5,
    pixel_quantile: float = 0.995,
    mode: str = "p95",
) -> dict:
    img_scores = np.array(
        [p["image_score"] for p in val_predictions if np.isfinite(p["image_score"])],
        dtype=np.float64,
    )
    if not len(img_scores):
        raise ValueError("No finite validation image scores to calibrate threshold")

    pt_arrays = [
        p["point_scores"][np.isfinite(p["point_scores"])]
        for p in val_predictions
        if len(p["point_scores"])
    ]
    pt_scores = np.concatenate([a for a in pt_arrays if len(a)]) if pt_arrays else img_scores

    q_thr = float(np.percentile(img_scores, image_quantile * 100.0))
    s_thr = float(np.mean(img_scores) + sigma_k * np.std(img_scores))
    if mode not in ("p95", "max_p95_sigma"):
        raise ValueError(f"Unknown threshold mode: {mode}")
    image_threshold = q_thr if mode == "p95" else max(q_thr, s_thr)
    rule = f"p{image_quantile*100:g}" if mode == "p95" else f"max(p{image_quantile*100:g}, mean+{sigma_k:g}*std)"
    median = float(np.median(img_scores))
    pixel_threshold = float(np.percentile(pt_scores, pixel_quantile * 100.0))

    return {
        "category": category,
        "model_id": model_id,
        "rule": f"{rule} on validation/good; pixel=p{pixel_quantile*100:g}",
        "n_validation_frames": int(len(img_scores)),
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "validation_stats": {
            "mean": float(np.mean(img_scores)),
            "std": float(np.std(img_scores)),
            "min": float(np.min(img_scores)),
            "max": float(np.max(img_scores)),
            "p95": float(np.percentile(img_scores, 95)),
            "median": median,
            "mad_sigma": float(1.4826 * np.median(np.abs(img_scores - median))),
            "mean_plus_2.5std": float(img_scores.mean() + 2.5 * img_scores.std()),
            "val_false_positive_rate": float((img_scores > image_threshold).mean()),
        },
    }


def evaluate_threshold_decisions(is_anomaly: np.ndarray, scores: np.ndarray, image_threshold: float) -> dict:
    y = np.asarray(is_anomaly, dtype=bool)
    pred = np.asarray(scores, dtype=np.float64) > image_threshold
    tp = int((pred & y).sum())
    tn = int(((~pred) & (~y)).sum())
    fp = int((pred & (~y)).sum())
    fn = int(((~pred) & y).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "image_threshold": float(image_threshold),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "normal_pass_rate": float(tn / max(tn + fp, 1)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
