""" Quantitative metrics for 3D anomaly detection & localization (Member E).

Implements:
- Image-level: I-AUROC, Average Precision (AP), Point-Count Baseline AUROC, Score-PointCount Pearson r
- Pixel/Point-level: Full-image P-AUROC, Pre-fixed Foreground-Region P-AUROC, Official MVTec AUPRO@0.30
"""
from __future__ import annotations

from typing import Iterable, List, Optional
import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_image_metrics(
    is_anomaly: np.ndarray,
    scores: np.ndarray,
    n_points: Optional[np.ndarray] = None,
) -> dict:
    y = np.asarray(is_anomaly, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    out = {
        "n_samples": int(len(y)),
        "n_valid": int(valid.sum()),
        "i_auroc": float(roc_auc_score(y[valid], s[valid])) if valid.sum() > 1 else float("nan"),
        "i_ap": float(average_precision_score(y[valid], s[valid])) if valid.sum() > 1 else float("nan"),
    }
    if n_points is not None:
        pts = np.asarray(n_points, dtype=np.float64)
        out["point_count_auroc_neg"] = float(roc_auc_score(y, -pts))
        out["point_count_auroc_pos"] = float(roc_auc_score(y, pts))
        if valid.sum() > 2 and np.std(s[valid]) > 1e-12 and np.std(pts[valid]) > 1e-12:
            out["score_npoints_corr"] = float(np.corrcoef(s[valid], pts[valid])[0, 1])
        else:
            out["score_npoints_corr"] = 0.0
    return out


def _fill_unpredicted(smap: np.ndarray, fill_value: Optional[float]) -> np.ndarray:
    finite = np.isfinite(smap)
    if fill_value is not None:
        fv = float(fill_value)
    elif np.any(finite):
        fv = float(np.median(smap[finite]))
    else:
        fv = 0.0
    return np.where(finite, smap, fv).astype(np.float32)


def compute_aupro(
    score_maps: List[np.ndarray],
    gt_masks: List[np.ndarray],
    eval_masks: Optional[List[np.ndarray]] = None,
    fill_value: Optional[float] = None,
    max_fpr: float = 0.30,
    num_thresholds: int = 80,
) -> float:
    """Compute Area Under the Per-Region Overlap curve up to FPR = max_fpr."""
    regions = []
    neg_scores_list = []
    all_max, all_min = -np.inf, np.inf

    for idx, (smap, gt) in enumerate(zip(score_maps, gt_masks)):
        gt_b = np.asarray(gt, dtype=bool)
        ev = np.ones_like(gt_b, dtype=bool) if eval_masks is None else (np.asarray(eval_masks[idx], dtype=bool) | gt_b)
        s = _fill_unpredicted(smap, fill_value)
        s_ev = s[ev]
        if len(s_ev):
            all_max = max(all_max, float(s_ev.max()))
            all_min = min(all_min, float(s_ev.min()))

        neg_mask = ev & (~gt_b)
        if np.any(neg_mask):
            neg_scores_list.append(s[neg_mask])

        if np.any(gt_b):
            labeled, n_comp = ndimage.label(gt_b, structure=np.ones((3, 3), dtype=int))
            for comp_id in range(1, n_comp + 1):
                comp_scores = s[labeled == comp_id]
                if len(comp_scores):
                    regions.append(comp_scores)

    if not regions or not neg_scores_list or not np.isfinite(all_max):
        return float("nan")

    neg_scores = np.concatenate(neg_scores_list)
    total_neg = float(len(neg_scores))
    # Subsample negative scores if huge for fast exact quantile/FPR evaluation
    if len(neg_scores) > 400_000:
        rng = np.random.default_rng(0)
        neg_scores = neg_scores[rng.choice(len(neg_scores), 400_000, replace=False)]
        total_neg = float(len(neg_scores))

    # Concentrate thresholds across the upper tail where FPR in [0, max_fpr] lives
    q_low = float(np.percentile(neg_scores, max(0.0, (1.0 - max_fpr * 1.15) * 100.0)))
    thresholds = np.linspace(q_low, all_max + 1e-7, num_thresholds)

    neg_sorted = np.sort(neg_scores)
    fprs = (len(neg_sorted) - np.searchsorted(neg_sorted, thresholds, side="left")) / total_neg
    pros = np.empty(len(thresholds), dtype=np.float64)
    for i, thr in enumerate(thresholds):
        pros[i] = float(np.mean([(reg >= thr).mean() for reg in regions]))

    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    # Ensure endpoints 0.0 and max_fpr are anchored cleanly
    keep = fprs <= max_fpr
    if not np.any(keep):
        return 0.0
    f_sub = fprs[keep]
    p_sub = pros[keep]
    if f_sub[0] > 0.0:
        f_sub = np.concatenate(([0.0], f_sub))
        p_sub = np.concatenate(([p_sub[0]], p_sub))
    if f_sub[-1] < max_fpr:
        # Linearly interpolate at max_fpr if next point exists
        after = np.flatnonzero(~keep)
        if len(after):
            j = after[0]
            f0, p0 = f_sub[-1], p_sub[-1]
            f1, p1 = fprs[j], pros[j]
            p_end = p0 + (p1 - p0) * (max_fpr - f0) / max(f1 - f0, 1e-12)
        else:
            p_end = p_sub[-1]
        f_sub = np.concatenate((f_sub, [max_fpr]))
        p_sub = np.concatenate((p_sub, [p_end]))

    area = float(np.trapz(p_sub, f_sub))
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def compute_pixel_metrics(
    score_maps: List[np.ndarray],
    gt_masks: List[np.ndarray],
    eval_masks: Optional[List[np.ndarray]] = None,
    fill_value: Optional[float] = None,
) -> dict:
    """Compute P-AUROC (both pre-fixed foreground region and full image) and AUPRO@0.30.

    Note: `eval_masks` MUST be pre-fixed (e.g. foreground input region union GT),
    NEVER shrunk dynamically to the detector's `prediction_valid_mask`.
    """
    full_y, full_s = [], []
    fg_y, fg_s = [], []
    anom_fg_aurocs = []

    for idx, (smap, gt) in enumerate(zip(score_maps, gt_masks)):
        gt_b = np.asarray(gt, dtype=bool)
        s_full = np.where(np.isfinite(smap), smap, 0.0).astype(np.float32)
        full_y.append(gt_b.ravel())
        full_s.append(s_full.ravel())

        s = _fill_unpredicted(smap, fill_value)

        ev = np.ones_like(gt_b, dtype=bool) if eval_masks is None else (np.asarray(eval_masks[idx], dtype=bool) | gt_b)
        fg_y.append(gt_b[ev])
        fg_s.append(s[ev])
        if gt_b[ev].any() and (~gt_b[ev]).any():
            anom_fg_aurocs.append(float(roc_auc_score(gt_b[ev], s[ev])))

    fy = np.concatenate(full_y)
    fs = np.concatenate(full_s)
    ey = np.concatenate(fg_y)
    es = np.concatenate(fg_s)

    # Subsample negative pixels only if > 2M for fast exact-scale ROC computation
    def _fast_auroc(y_arr: np.ndarray, s_arr: np.ndarray) -> float:
        pos = s_arr[y_arr]
        neg = s_arr[~y_arr]
        if not len(pos) or not len(neg):
            return float("nan")
        if len(neg) > 1_000_000:
            rng = np.random.default_rng(0)
            neg = neg[rng.choice(len(neg), 1_000_000, replace=False)]
        y_sub = np.concatenate([np.ones(len(pos), dtype=bool), np.zeros(len(neg), dtype=bool)])
        s_sub = np.concatenate([pos, neg])
        return float(roc_auc_score(y_sub, s_sub))

    return {
        "p_auroc_fg": _fast_auroc(ey, es),
        "p_auroc_full": _fast_auroc(fy, fs),
        "per_frame_p_auroc_mean": float(np.mean(anom_fg_aurocs)) if anom_fg_aurocs else float("nan"),
        "per_frame_p_auroc_median": float(np.median(anom_fg_aurocs)) if anom_fg_aurocs else float("nan"),
        "aupro_30_fg": compute_aupro(score_maps, gt_masks, eval_masks=eval_masks, fill_value=fill_value),
    }
