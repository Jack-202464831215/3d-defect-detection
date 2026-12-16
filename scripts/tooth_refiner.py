"""Depth-first tooth-accurate contour & sub-mm geometry refiner for yellow 3D-printed parts.

Fixes cardboard/warm-background false foreground lift by:
  1. Fitting the dominant flat support plane directly on 3D depth points (RANSAC + SVD);
  2. Selecting the central 3D protruding object component as spatial gate (ignores box walls & floor);
  3. Learning background vs. part chroma directly from flat-plane vs. elevated-3D pixels (adapts to
     grey desk mats, brown cardboard boxes, or wooden desks alike);
  4. Carving 1.25mm inter-tooth slots via 11x11 Black-Hat while preserving enclosed side blind holes.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def _fit_dominant_plane(pts: np.ndarray, thresh_m: float = 0.0025, seed: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    """RANSAC + SVD fit of the largest flat support plane; normal points toward camera (-Z)."""
    if len(pts) < 120:
        return None
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), min(len(pts), 6000), replace=False)]
    best_nrm, best_d, best_cnt = None, 0.0, -1
    for _ in range(300):
        idx = rng.choice(len(sub), 3, replace=False)
        a, b, c = sub[idx]
        nrm = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-9:
            continue
        nrm /= ln
        d = -float(nrm @ a)
        cnt = int((np.abs(sub @ nrm + d) < thresh_m).sum())
        if cnt > best_cnt:
            best_cnt, best_nrm, best_d = cnt, nrm, d
    if best_nrm is None or best_cnt < len(sub) * 0.15:
        return None

    inliers = np.abs(pts @ best_nrm + best_d) < thresh_m
    pts_in = pts[inliers] if int(inliers.sum()) >= 50 else pts
    center = pts_in.mean(axis=0).astype(np.float32)
    diff = (pts_in - center).astype(np.float64)
    _, evecs = np.linalg.eigh(diff.T @ diff)
    nrm = evecs[:, 0].astype(np.float32)
    if float(np.dot(nrm, -center)) < 0.0:
        nrm = -nrm
    return nrm, center


def _pick_central_depth_fg(raw_valid: np.ndarray, elev: np.ndarray, min_elev_m: float = 0.0025) -> np.ndarray:
    """Pick the primary elevated 3D object closest to ROI center (rejecting border box walls)."""
    h, w = raw_valid.shape
    raw_fg = raw_valid & (elev >= min_elev_m)
    lbl, ncc = ndimage.label(raw_fg, structure=np.ones((3, 3), dtype=int))
    if ncc == 0:
        return np.zeros_like(raw_valid)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    cy, cx = h * 0.5, w * 0.5
    best_lb, best_score = 0, -1.0
    for lb in np.flatnonzero(sizes >= 150):
        comp = lbl == lb
        ys, xs = np.where(comp)
        touches = bool(comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any())
        dist = float(np.hypot(ys.mean() - cy, xs.mean() - cx)) / max(h, w)
        # Prefer large central components; strongly penalize border walls (e.g. cardboard box sides)
        score = float(sizes[lb]) / (1.0 + 4.0 * dist) * (0.25 if touches else 1.0)
        if score > best_score:
            best_score, best_lb = score, int(lb)
    if best_lb == 0:
        return np.zeros_like(raw_valid)
    return lbl == best_lb


def extract_yellow_tooth_mask(
    rgb: np.ndarray,
    *,
    depth_fg: np.ndarray | None = None,
    bg_plane_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Segment the yellow PETG part and carve 1.25mm inter-tooth slots, robust to warm/brown backgrounds."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    L, b = lab[:, :, 0], lab[:, :, 2]
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Vivid yellow score: separates bright yellow PETG (H~20-38, S>110, b*>158) from brown cardboard (H~14-20, S~50-90, b*~140-152)
    chroma_y = (b - 128.0) + 0.35 * S

    if depth_fg is not None and int(depth_fg.sum()) >= 150 and bg_plane_mask is not None and int(bg_plane_mask.sum()) >= 200:
        bg_q = float(np.percentile(chroma_y[bg_plane_mask], 85))
        fg_q = float(np.percentile(chroma_y[depth_fg], 60))
        bg_s_hi = float(np.percentile(S[bg_plane_mask], 90))
        bg_b_hi = float(np.percentile(b[bg_plane_mask], 90))
        thr_coarse = max(bg_q + 0.38 * max(fg_q - bg_q, 10.0), bg_q + 8.0)
        s_min = max(68.0, min(125.0, bg_s_hi + 15.0))
        b_min = max(142.0, min(162.0, bg_b_hi + 6.0))
        spatial_gate = ndimage.binary_dilation(depth_fg, iterations=18)
        hard_floor = bg_plane_mask & (~ndimage.binary_dilation(depth_fg, iterations=3))
    else:
        bg_est = (S < 75.0) & (b < 150.0)
        bg_q = float(np.percentile(chroma_y[bg_est], 75)) if int(bg_est.sum()) > 200 else 18.0
        fg_cands = chroma_y[(S >= 95.0) & (b >= 152.0) & (V >= 75.0) & (H >= 15.0) & (H <= 46.0)]
        if len(fg_cands) < 150:
            fg_cands = chroma_y[(S >= 68.0) & (b >= 142.0) & (V >= 75.0)]
        if len(fg_cands) < 150:
            return np.zeros(rgb.shape[:2], dtype=bool)
        fg_q = float(np.percentile(fg_cands, 75))
        thr_coarse = max(34.0, bg_q + 0.36 * (fg_q - bg_q))
        s_min, b_min = 82.0, 148.0
        spatial_gate = np.ones(rgb.shape[:2], dtype=bool)
        hard_floor = np.zeros(rgb.shape[:2], dtype=bool)

    coarse = (
        spatial_gate
        & (~hard_floor)
        & (chroma_y >= thr_coarse)
        & (S >= s_min)
        & (b >= b_min)
        & (H >= 14.0)
        & (H <= 48.0)
        & (V >= 70.0)
    )
    coarse = ndimage.binary_opening(coarse, structure=np.ones((3, 3), bool))
    coarse = ndimage.binary_closing(coarse, structure=np.ones((5, 5), bool))
    lbl, ncc = ndimage.label(coarse)
    if ncc == 0:
        return depth_fg.copy() if depth_fg is not None else np.zeros(rgb.shape[:2], dtype=bool)
    sz = np.bincount(lbl.ravel())
    sz[0] = 0
    body = lbl == int(np.argmax(sz))

    # 11x11 Morphological Black-Hat: carves 2-8px dark inter-tooth slots without hurting broad shaded faces
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bhat_L = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k11)
    bhat_c = cv2.morphologyEx(chroma_y, cv2.MORPH_BLACKHAT, k11)
    local_hi_L = cv2.dilate(L, k11)

    dist_in = ndimage.distance_transform_edt(ndimage.binary_fill_holes(body))
    in_comb_zone = dist_in <= 44.0

    slot_valley = in_comb_zone & (
        ((bhat_L >= 17.0) & (L < local_hi_L * 0.81))
        | ((bhat_c >= 11.5) & (bhat_L >= 9.5))
        | (S < max(72.0, s_min - 8.0))
        | (V < 74.0)
    )

    refined = body & (~slot_valley)
    # Preserve enclosed internal surface cavities (e.g. 5.2mm side blind hole) while keeping open slots carved
    filled_all = ndimage.binary_fill_holes(refined)
    enclosed_holes = filled_all & (~refined)
    eh_lbl, n_eh = ndimage.label(enclosed_holes)
    if n_eh > 0:
        eh_sz = np.bincount(eh_lbl.ravel())
        eh_sz[0] = 0
        small_cavities = np.flatnonzero((eh_sz >= 1) & (eh_sz <= 1200))
        if len(small_cavities):
            refined = refined | np.isin(eh_lbl, small_cavities)

    lbl2, ncc2 = ndimage.label(refined, structure=np.ones((3, 3), int))
    if ncc2 > 0:
        sz2 = np.bincount(lbl2.ravel())
        sz2[0] = 0
        main_sz = int(sz2.max())
        keep_lb = np.flatnonzero(sz2 >= max(45, int(0.005 * main_sz)))
        refined = np.isin(lbl2, keep_lb)
    return refined


def refine_tooth_xyz(rgb: np.ndarray, xyz_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refine HxWx3 meter-unit XYZ using depth-first plane fitting + depth-gated optical tooth mask."""
    h, w = rgb.shape[:2]
    raw_valid = np.isfinite(xyz_m).all(axis=2) & np.any(xyz_m != 0.0, axis=2)
    if int(raw_valid.sum()) < 200:
        return xyz_m, np.zeros((h, w), dtype=bool)

    # 1. Fit support plane directly from raw 3D points (background-color agnostic)
    plane = _fit_dominant_plane(xyz_m[raw_valid], thresh_m=0.0025)
    if plane is None:
        return xyz_m, extract_yellow_tooth_mask(rgb)
    nrm, center = plane

    elev = np.zeros((h, w), dtype=np.float32)
    elev[raw_valid] = (xyz_m[raw_valid] - center) @ nrm

    depth_fg = _pick_central_depth_fg(raw_valid, elev, min_elev_m=0.0025)
    bg_plane_mask = raw_valid & (np.abs(elev) < 0.0022)

    # 2. Extract tooth mask gated by 3D depth protrusion & calibrated against actual floor pixels
    opt_mask = extract_yellow_tooth_mask(
        rgb,
        depth_fg=depth_fg if int(depth_fg.sum()) >= 150 else None,
        bg_plane_mask=bg_plane_mask if int(bg_plane_mask.sum()) >= 200 else None,
    )
    if int(opt_mask.sum()) < 150:
        return xyz_m, opt_mask

    # 3. Re-refine support plane strictly on non-part background pixels for sub-mm flatness
    bg_clean = bg_plane_mask & (~ndimage.binary_dilation(opt_mask, iterations=8))
    if int(bg_clean.sum()) >= 200:
        refined_plane = _fit_dominant_plane(xyz_m[bg_clean], thresh_m=0.0022)
        if refined_plane is not None:
            nrm, center = refined_plane
            elev[raw_valid] = (xyz_m[raw_valid] - center) @ nrm

    # 4. Recover exact per-pixel pinhole rays from valid XYZ pixels
    vy, vx = np.where(raw_valid & (xyz_m[:, :, 2] > 0.05))
    if len(vy) < 100:
        return xyz_m, opt_mask
    z_val = xyz_m[vy, vx, 2]
    ax, bx = np.polyfit(vx.astype(np.float64), (xyz_m[vy, vx, 0] / z_val).astype(np.float64), 1)
    ay, by = np.polyfit(vy.astype(np.float64), (xyz_m[vy, vx, 1] / z_val).astype(np.float64), 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rays = np.stack([(ax * xx + bx).astype(np.float32), (ay * yy + by).astype(np.float32), np.ones_like(xx)], axis=2)

    denom = np.sum(rays * nrm[None, None, :], axis=2)
    safe_denom = np.where(np.abs(denom) > 1e-5, denom, 1.0)
    z_table = float(np.dot(center, nrm)) / safe_denom

    good_fg = opt_mask & raw_valid & (elev >= 0.0016)
    out_z = z_table.copy().astype(np.float32)
    bg_real = (~opt_mask) & raw_valid & (np.abs(elev) < 0.0020)
    out_z[bg_real] = xyz_m[bg_real, 2]

    if int(good_fg.sum()) >= 80:
        fg_elev = np.zeros((h, w), dtype=np.float32)
        fg_elev[good_fg] = elev[good_fg]
        _, nearest_idx = ndimage.distance_transform_edt(~good_fg, return_indices=True)
        filled_elev = fg_elev[nearest_idx[0], nearest_idx[1]]
        smooth_elev = ndimage.gaussian_filter(filled_elev, sigma=1.8)

        w_real = ndimage.gaussian_filter(good_fg.astype(np.float32), sigma=0.8)
        raw_clamped = np.where(good_fg, elev, smooth_elev)
        blended_elev = w_real * raw_clamped + (1.0 - w_real) * smooth_elev
        blended_elev = cv2.bilateralFilter(blended_elev.astype(np.float32), d=5, sigmaColor=0.004, sigmaSpace=2.5)
        use_elev = np.maximum(blended_elev, 0.0034)

        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        opt_buffered = ndimage.binary_dilation(opt_mask, structure=cross)
        sep_h = (~opt_mask) & np.pad(opt_mask[:, :-1], ((0, 0), (1, 0))) & np.pad(opt_mask[:, 1:], ((0, 0), (0, 1)))
        sep_v = (~opt_mask) & np.pad(opt_mask[:-1, :], ((1, 0), (0, 0))) & np.pad(opt_mask[1:, :], ((0, 1), (0, 0)))
        final_fg = opt_buffered & (~sep_h) & (~sep_v)

        z_fg = (float(np.dot(center, nrm)) + use_elev) / safe_denom
        out_z[final_fg] = z_fg[final_fg]

    out_xyz = (rays * out_z[:, :, None]).astype(np.float32)
    return out_xyz, opt_mask
