"""Lightweight local inference server & animation payload packer for Slide 14 live demo.

Supports:
  1. Aligned RGB + XYZ (.tiff/.tif + .png/.jpg) -> RGBD-2B dual-branch inference
  2. Single XYZ (.tiff/.tif)                    -> FPFH-v2.1 pure-3D inference
  3. Point cloud (.ply / .pcd, mm or m)         -> Auto unit + 3x3 eigh plane removal + FPFH-v2.1
  4. Optional folder watch (--watch <dir>)      -> Zero-click camera capture trigger

Usage:
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m app.live_server
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m app.live_server --watch outputs/live_inbox
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import tempfile
import threading
import time
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
from scipy import ndimage
from tifffile import imread

from detector.model import Detector
from detector.multimodal import MultimodalDetector
from features.descriptors import FeatureConfig, extract_features
from features.rgb_backbone import extract_rgb
from preprocessing.mvtec import Sample, extract_foreground_mask
from preprocessing.station import SegConfig, build_frame, load_background

ROOT = Path(__file__).resolve().parents[1]
# 汇报页文件名：现行为 3D_Pre.html，旧名 3D_Preview.html 作为回退
DECK_NAMES = ("3D_Pre.html", "3D_Preview.html")
PREPROCESS_ID_V21 = "mvtec-v2-fg-p2.5-e1-j3"
PAPER_RGB = np.array([247, 245, 240], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Visual & animation payload helpers (shared with presentation/build_deck.py)
# ---------------------------------------------------------------------------

def _crop_bbox(mask: np.ndarray, pad: int = 16) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    h, w = mask.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, min(h - side, cy - side // 2))
    x0 = max(0, min(w - side, cx - side // 2))
    return y0, min(h, y0 + side), x0, min(w, x0 + side)


def _arr_to_b64(arr: np.ndarray, size: tuple[int, int] = (260, 260), fmt: str = "JPEG") -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    if size is not None:
        img = img.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=92, optimize=True)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_heatmap_overlay(
    rgb: np.ndarray,
    fg_mask: np.ndarray,
    score_map: np.ndarray,
    vmin: float,
    vmax: float,
    gt_mask: np.ndarray | None = None,
    crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = np.broadcast_to(PAPER_RGB, rgb.shape).copy()
    valid = fg_mask & np.isfinite(score_map)
    if valid.any():
        gray = np.dot(rgb.astype(np.float32), [0.299, 0.587, 0.114])
        gray = np.clip((gray - gray[valid].min()) / (np.ptp(gray[valid]) + 1e-6) * 235 + 15, 0, 255)
        base_gray = np.stack([gray, gray, gray], axis=2)
        t = np.clip((np.nan_to_num(score_map, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat_rgb = (cm.turbo(t)[..., :3] * 255.0).astype(np.float32)
        blend = np.clip(0.32 * base_gray + 0.68 * heat_rgb, 0, 255).astype(np.uint8)
        canvas[valid] = blend[valid]

    if gt_mask is not None and gt_mask.any():
        outer = ndimage.binary_dilation(gt_mask, iterations=2) ^ gt_mask
        inner = gt_mask ^ ndimage.binary_erosion(gt_mask, iterations=1)
        canvas[outer] = np.array([28, 25, 22], dtype=np.uint8)
        canvas[inner] = np.array([255, 255, 255], dtype=np.uint8)

    if crop is not None:
        y0, y1, x0, x1 = crop
        return canvas[y0:y1, x0:x1]
    return canvas


def _align_to_table_frame(
    fg_xyz: np.ndarray,
    bg_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform (fg_xyz, bg_xyz) into a normalized display frame where:
    - Table plane sits cleanly at z = 0 and object extrudes toward +z
    - (x, y) preserve the camera's natural front/top orientation (no upside-down flip)
    - Returns (fg_norm, bg_norm, plane_normal_cam)
    """
    all_pts = fg_xyz if len(bg_xyz) < 30 else bg_xyz
    center_bg = all_pts.mean(axis=0).astype(np.float64)
    if len(bg_xyz) >= 30:
        diff = (bg_xyz - center_bg).astype(np.float64)
        _, evecs = np.linalg.eigh(diff.T @ diff)
        nrm = evecs[:, 0]
        # Orient normal toward the foreground object (pointing +z toward camera).
        fg_mean = fg_xyz.mean(axis=0).astype(np.float64)
        if float(np.dot(nrm, fg_mean - center_bg)) < 0.0:
            nrm = -nrm
    else:
        nrm = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # Build right-handed orthonormal basis (u, v, nrm) aligned to camera X (+right) and Y (+down).
    cam_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = cam_x - np.dot(cam_x, nrm) * nrm
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = u - np.dot(u, nrm) * nrm
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    # Keep +v matching camera +Y (screen-down) so Stage 1 matches the 2D image upright.
    if v[1] < 0:
        v = -v
    R = np.stack([u, v, nrm], axis=1)  # columns are basis vectors

    fg_c = fg_xyz.mean(axis=0).astype(np.float64)
    # Anchor XY origin at foreground center, Z origin at table plane.
    origin = fg_c - float(np.dot(fg_c - center_bg, nrm)) * nrm
    fg_local = (fg_xyz.astype(np.float64) - origin) @ R
    bg_local = ((bg_xyz.astype(np.float64) - origin) @ R) if len(bg_xyz) else np.zeros((0, 3), dtype=np.float64)

    # Scale cleanly so foreground sits nicely within [-0.82, 0.82].
    span = float(np.percentile(np.linalg.norm(fg_local[:, :2], axis=1), 98))
    scale = 1.0 / max(span, 1e-4) * 0.78
    fg_norm = fg_local * scale
    bg_norm = bg_local * scale

    # Clip extreme far-away table corners to keep the stage tidy.
    if len(bg_norm):
        keep_bg = (np.abs(bg_norm[:, 0]) <= 1.38) & (np.abs(bg_norm[:, 1]) <= 1.28) & (np.abs(bg_norm[:, 2]) <= 0.35)
        bg_norm = bg_norm[keep_bg]
    else:
        keep_bg = np.zeros(0, dtype=bool)
    return fg_norm, bg_norm, keep_bg


def pack_demo_payload(
    *,
    name: str,
    subtitle: str,
    mode: str,
    fg_xyz: np.ndarray,
    fg_rgb: np.ndarray,
    fg_scores: np.ndarray,
    bg_xyz: np.ndarray,
    bg_rgb: np.ndarray,
    rgb_preview: np.ndarray,
    heat_preview: np.ndarray,
    score_fused: float,
    score_3d: float | None,
    score_2d: float | None,
    threshold: float,
    vmin: float,
    vmax: float,
    n_raw: int,
    n_fg: int,
    timing_ms: float,
    max_fg_pts: int = 5200,
    max_bg_pts: int = 2000,
) -> dict[str, Any]:
    """Pack a real inference result into the compact JSON schema consumed by Slide 14."""
    rng = np.random.default_rng(7)
    fg_norm, bg_norm, keep_bg = _align_to_table_frame(fg_xyz, bg_xyz)
    bg_rgb_kept = bg_rgb[keep_bg] if len(keep_bg) else bg_rgb[:0]

    # Uniform random subsample across foreground so point density is completely even in Stages 1-3.
    n_pts = len(fg_norm)
    finite_scores = np.nan_to_num(fg_scores, nan=vmin)
    if n_pts > max_fg_pts:
        sel = np.sort(rng.choice(n_pts, max_fg_pts, replace=False))
    else:
        sel = np.arange(n_pts)

    fg_sel = fg_norm[sel]
    rgb_sel = fg_rgb[sel]
    sc_sel = np.clip((finite_scores[sel] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    fg_packed = [
        [
            round(float(p[0]), 3),
            round(float(p[1]), 3),
            round(float(p[2]), 3),
            int(c[0]),
            int(c[1]),
            int(c[2]),
            int(round(float(t) * 1000)),
        ]
        for p, c, t in zip(fg_sel, rgb_sel, sc_sel)
    ]

    if len(bg_norm) > max_bg_pts:
        bsel = rng.choice(len(bg_norm), max_bg_pts, replace=False)
        bg_sel = bg_norm[bsel]
        brgb_sel = bg_rgb_kept[bsel]
    else:
        bg_sel = bg_norm
        brgb_sel = bg_rgb_kept

    bg_packed = [
        [
            round(float(p[0]), 3),
            round(float(p[1]), 3),
            round(float(p[2]), 3),
            int(c[0]),
            int(c[1]),
            int(c[2]),
        ]
        for p, c in zip(bg_sel, brgb_sel)
    ]

    is_ng = bool(score_fused > threshold)
    return {
        "name": name,
        "subtitle": subtitle,
        "mode": mode,
        "verdict": "NG" if is_ng else "OK",
        "score_fused": round(float(score_fused), 3),
        "score_3d": round(float(score_3d), 3) if score_3d is not None else None,
        "score_2d": round(float(score_2d), 3) if score_2d is not None else None,
        "threshold": round(float(threshold), 3),
        "vmin": round(float(vmin), 3),
        "vmax": round(float(vmax), 3),
        "n_raw": int(n_raw),
        "n_fg": int(n_fg),
        "timing_ms": round(float(timing_ms), 1),
        "rgb_b64": _arr_to_b64(rgb_preview, (240, 240), fmt="JPEG"),
        "heat_b64": _arr_to_b64(heat_preview, (240, 240), fmt="JPEG"),
        "fg_pts": fg_packed,
        "bg_pts": bg_packed,
    }


# ---------------------------------------------------------------------------
# Plane removal & virtual grid projection for arbitrary .ply / .pcd uploads
# ---------------------------------------------------------------------------

def _segment_point_cloud_3d(
    pts_m: np.ndarray,
    plane_thresh_m: float = 0.0025,
    seed: int = 0,
) -> np.ndarray:
    """RANSAC + 3x3 eigh plane removal directly on an unordered 3D point cloud."""
    if len(pts_m) < 200:
        return np.ones(len(pts_m), dtype=bool)

    rng = np.random.default_rng(seed)
    sub = pts_m[rng.choice(len(pts_m), min(len(pts_m), 6000), replace=False)]
    best_nrm, best_d, best_cnt = None, 0.0, -1
    for _ in range(300):
        idx = rng.choice(len(sub), 3, replace=False)
        a, b, c = sub[idx]
        nrm = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = -float(nrm @ a)
        cnt = int((np.abs(sub @ nrm + d) < plane_thresh_m).sum())
        if cnt > best_cnt:
            best_cnt, best_nrm, best_d = cnt, nrm, d

    if best_nrm is None or best_cnt < len(sub) * 0.15:
        return np.ones(len(pts_m), dtype=bool)

    inliers = np.abs(pts_m @ best_nrm + best_d) < plane_thresh_m
    if int(inliers.sum()) < 30:
        return np.ones(len(pts_m), dtype=bool)
    pts_in = pts_m[inliers]
    center = pts_in.mean(axis=0)
    diff = (pts_in - center).astype(np.float64)
    _, evecs = np.linalg.eigh(diff.T @ diff)
    nrm = evecs[:, 0]
    signed = (pts_m - center) @ nrm
    # Pick the side with the main non-plane mass (object sits on one side of table).
    pos_cnt = int((signed >= plane_thresh_m).sum())
    neg_cnt = int((signed <= -plane_thresh_m).sum())
    if neg_cnt > pos_cnt:
        nrm = -nrm
        signed = -signed
    fg = signed >= plane_thresh_m
    return fg if int(fg.sum()) >= 64 else np.ones(len(pts_m), dtype=bool)


def _shade_from_height(xyz: np.ndarray) -> np.ndarray:
    """Clean studio grayscale shading when a scan has no RGB texture."""
    z = xyz[:, 2].astype(np.float64)
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    v = (78 + 142 * (1.0 - t)).astype(np.uint8)
    return np.stack([v, v, v], axis=1)


# ---------------------------------------------------------------------------
# Live inference engine (models kept warm in RAM)
# ---------------------------------------------------------------------------

class LiveEngine:
    def __init__(self, category: str = "cable_gland", model_dir: Path | None = None) -> None:
        self.category = category
        self.model_dir = Path(model_dir) if model_dir is not None else (ROOT / "models")
        self._lock = threading.Lock()

        pilot_path = self.model_dir / "fpfh_v2_pilot.json"
        if not pilot_path.is_file():
            pilot_path = ROOT / "models" / "fpfh_v2_pilot.json"
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        cfg_dict = dict(pilot["trials"][1]["config"])
        if isinstance(cfg_dict.get("viewpoint_m"), list):
            cfg_dict["viewpoint_m"] = tuple(cfg_dict["viewpoint_m"])
        self.fpfh_cfg = FeatureConfig(**cfg_dict)

        self.det_rgbd = MultimodalDetector.load(self.model_dir / "rgbd_v2_model.npz")
        self.det_fpfh = Detector.load(self.model_dir / "fpfh_v2_model.npz")
        self.preprocess_id = str(self.det_fpfh.metadata["preprocess_id"])

        thr_rgbd_path = self.model_dir / "thresholds_rgbd_v2.json"
        thr_fpfh_path = self.model_dir / "thresholds_fpfh_v2.json"
        self.thr_rgbd = float(json.loads(thr_rgbd_path.read_text(encoding="utf-8"))["image_threshold"])
        self.thr_fpfh = float(json.loads(thr_fpfh_path.read_text(encoding="utf-8"))["image_threshold"])

    def infer_ordered_tiff(
        self,
        xyz_bytes: bytes,
        xyz_name: str,
        rgb_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        xyz_raw = imread(io.BytesIO(xyz_bytes))
        if xyz_raw.ndim != 3 or xyz_raw.shape[2] < 3:
            raise ValueError(f"XYZ TIFF 必须是 H×W×3，当前形状: {xyz_raw.shape}")
        xyz = np.asarray(xyz_raw[..., :3], dtype=np.float32)

        valid = np.isfinite(xyz).all(axis=2) & ~np.all(xyz == 0.0, axis=2)
        if int(valid.sum()) < 64:
            raise ValueError("有效三维点数过少（< 64）")

        # Auto unit detection: MVTec is in meters (~0.08 m); structured-light cameras often export mm (~80 mm).
        valid_pts = xyz[valid]
        span = float(np.linalg.norm(np.percentile(valid_pts, 98, axis=0) - np.percentile(valid_pts, 2, axis=0)))
        if span > 1.5:
            xyz = xyz * np.float32(0.001)

        h, w = xyz.shape[:2]
        has_rgb = rgb_bytes is not None
        if has_rgb:
            pil = Image.open(io.BytesIO(rgb_bytes)).convert("RGB")
            if pil.size != (w, h):
                pil = pil.resize((w, h), Image.Resampling.BILINEAR)
            rgb = np.asarray(pil, dtype=np.uint8)
        else:
            rgb = np.broadcast_to(PAPER_RGB, (h, w, 3)).copy()
            rgb[valid] = _shade_from_height(xyz[valid])

        fg_mask = extract_foreground_mask(xyz, valid, plane_thresh_m=0.0025, border_erode_px=1, jump_thresh_m=0.003)
        bg_mask = valid & ~fg_mask

        fg_idx = np.flatnonzero(fg_mask.ravel()).astype(np.int64)
        sample = Sample(
            sample_id=sha256(f"live/{xyz_name}/{len(xyz_bytes)}".encode()).hexdigest()[:24],
            category=self.category,
            rgb=rgb,
            points=xyz.reshape(-1, 3)[fg_idx].astype(np.float32),
            pixel_index=fg_idx,
            image_shape=(h, w),
            input_valid_mask=fg_mask,
            preprocess_id=self.preprocess_id,
        )

        with self._lock:
            f_3d = extract_features(sample, self.fpfh_cfg)
            if has_rgb:
                f_2d = extract_rgb(sample)
                p_3d = self.det_rgbd.geometry.predict(sample, f_3d)
                p_2d = self.det_rgbd.rgb.predict(sample, f_2d)
                pred = self.det_rgbd.fuse(sample, p_3d, p_2d)
                mode = "RGBD-2B"
                thr = self.thr_rgbd
                vmin, vmax = -0.30, 5.50
                s3, s2 = float(p_3d["image_score"]), float(p_2d["image_score"])
            else:
                pred = self.det_fpfh.predict(sample, f_3d)
                mode = "FPFH-v2.1"
                thr = self.thr_fpfh
                vmin, vmax = 0.80, 2.00
                s3, s2 = float(pred["image_score"]), None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        crop = _crop_bbox(fg_mask, pad=18)
        rgb_clean = np.broadcast_to(PAPER_RGB, rgb.shape).copy()
        rgb_clean[fg_mask] = rgb[fg_mask]
        y0, y1, x0, x1 = crop
        rgb_preview = rgb_clean[y0:y1, x0:x1]
        heat_preview = render_heatmap_overlay(rgb, fg_mask, pred["score_map"], vmin=vmin, vmax=vmax, crop=crop)

        return pack_demo_payload(
            name=Path(xyz_name).name,
            subtitle=f"{mode} · 实时上传推理",
            mode=mode,
            fg_xyz=sample.points,
            fg_rgb=rgb.reshape(-1, 3)[fg_idx],
            fg_scores=pred["point_scores"],
            bg_xyz=xyz[bg_mask],
            bg_rgb=rgb[bg_mask],
            rgb_preview=rgb_preview,
            heat_preview=heat_preview,
            score_fused=float(pred["image_score"]),
            score_3d=s3,
            score_2d=s2,
            threshold=thr,
            vmin=vmin,
            vmax=vmax,
            n_raw=int(valid.sum()),
            n_fg=int(len(sample.points)),
            timing_ms=elapsed_ms,
        )

    def infer_point_cloud(
        self,
        pc_bytes: bytes,
        pc_name: str,
    ) -> dict[str, Any]:
        import open3d as o3d

        t0 = time.perf_counter()
        suffix = Path(pc_name).suffix.lower() or ".ply"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(pc_bytes)
            tmp_path = Path(tf.name)
        try:
            pcd = o3d.io.read_point_cloud(str(tmp_path))
        finally:
            tmp_path.unlink(missing_ok=True)

        pts = np.asarray(pcd.points, dtype=np.float64)
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if len(pts) < 64:
            raise ValueError(f"点云有效点数不足: {len(pts)}")

        if pcd.has_colors():
            cols = np.clip(np.asarray(pcd.colors, dtype=np.float64)[finite] * 255.0, 0, 255).astype(np.uint8)
        else:
            cols = _shade_from_height(pts)

        # Auto mm -> m detection
        span = float(np.linalg.norm(np.percentile(pts, 98, axis=0) - np.percentile(pts, 2, axis=0)))
        if span > 1.5:
            pts = pts * 0.001

        n_raw = len(pts)
        fg_mask_1d = _segment_point_cloud_3d(pts, plane_thresh_m=0.0025)
        fg_pts = pts[fg_mask_1d]
        fg_cols = cols[fg_mask_1d]
        bg_pts = pts[~fg_mask_1d]
        bg_cols = cols[~fg_mask_1d]

        # Statistical outlier filter on foreground to mimic 3 mm flying-pixel cleanup
        if len(fg_pts) > 300:
            fg_pcd = o3d.geometry.PointCloud()
            fg_pcd.points = o3d.utility.Vector3dVector(fg_pts)
            _, keep_idx = fg_pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.2)
            keep_idx = np.asarray(keep_idx, dtype=np.int64)
            if len(keep_idx) >= 64:
                fg_pts = fg_pts[keep_idx]
                fg_cols = fg_cols[keep_idx]

        # Project foreground orthographically onto a virtual 400x400 grid (unique pixel_index 1-to-1)
        side = 400
        fg_norm, _, _ = _align_to_table_frame(fg_pts, bg_pts)
        u = ((fg_norm[:, 0] / 1.15) * 0.5 + 0.5) * (side - 1)
        v = ((fg_norm[:, 1] / 1.15) * 0.5 + 0.5) * (side - 1)
        ui = np.clip(np.round(u).astype(np.int64), 0, side - 1)
        vi = np.clip(np.round(v).astype(np.int64), 0, side - 1)
        pix_all = vi * side + ui

        # Keep front-most point (highest elevation z) per unique pixel so pixel_index is strictly unique.
        order = np.argsort(-fg_norm[:, 2])
        pix_sorted = pix_all[order]
        _, first_pos = np.unique(pix_sorted, return_index=True)
        keep_order = np.sort(order[first_pos])

        pts_grid = fg_pts[keep_order].astype(np.float32)
        cols_grid = fg_cols[keep_order]
        pix_grid = pix_all[keep_order].astype(np.int64)

        # Sort by pixel_index for canonical row-major ordering
        row_ord = np.argsort(pix_grid)
        pts_grid = pts_grid[row_ord]
        cols_grid = cols_grid[row_ord]
        pix_grid = pix_grid[row_ord]

        mask_2d = np.zeros((side, side), dtype=bool)
        mask_2d.ravel()[pix_grid] = True
        rgb_2d = np.broadcast_to(PAPER_RGB, (side, side, 3)).copy()
        rgb_2d.reshape(-1, 3)[pix_grid] = cols_grid

        sample = Sample(
            sample_id=sha256(f"ply/{pc_name}/{len(pc_bytes)}".encode()).hexdigest()[:24],
            category=self.category,
            rgb=rgb_2d,
            points=pts_grid,
            pixel_index=pix_grid,
            image_shape=(side, side),
            input_valid_mask=mask_2d,
            preprocess_id=self.preprocess_id,
        )

        with self._lock:
            f_3d = extract_features(sample, self.fpfh_cfg)
            pred = self.det_fpfh.predict(sample, f_3d)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        vmin, vmax = 0.80, 2.00
        crop = _crop_bbox(mask_2d, pad=18)
        y0, y1, x0, x1 = crop
        heat_preview = render_heatmap_overlay(rgb_2d, mask_2d, pred["score_map"], vmin=vmin, vmax=vmax, crop=crop)

        return pack_demo_payload(
            name=Path(pc_name).name,
            subtitle="FPFH-v2.1 · 三维点云实时推理",
            mode="FPFH-v2.1",
            fg_xyz=pts_grid,
            fg_rgb=cols_grid,
            fg_scores=pred["point_scores"],
            bg_xyz=bg_pts.astype(np.float32),
            bg_rgb=bg_cols,
            rgb_preview=rgb_2d[y0:y1, x0:x1],
            heat_preview=heat_preview,
            score_fused=float(pred["image_score"]),
            score_3d=float(pred["image_score"]),
            score_2d=None,
            threshold=self.thr_fpfh,
            vmin=vmin,
            vmax=vmax,
            n_raw=n_raw,
            n_fg=len(pts_grid),
            timing_ms=elapsed_ms,
        )

    def infer_uploaded(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        """Dispatch uploaded file list (.tiff+.png, single .tiff, or .ply/.pcd)."""
        xyz_file = None
        rgb_file = None
        pc_file = None
        for fname, data in files:
            ext = Path(fname).suffix.lower()
            if ext in {".tif", ".tiff"}:
                xyz_file = (fname, data)
            elif ext in {".png", ".jpg", ".jpeg", ".bmp"}:
                rgb_file = (fname, data)
            elif ext in {".ply", ".pcd"}:
                pc_file = (fname, data)

        if xyz_file is not None:
            return self.infer_ordered_tiff(
                xyz_file[1],
                xyz_file[0],
                rgb_bytes=rgb_file[1] if rgb_file is not None else None,
            )
        if pc_file is not None:
            return self.infer_point_cloud(pc_file[1], pc_file[0])
        raise ValueError("请上传 .tiff/.tif（可同时多选对应 .png/.jpg 彩图）或 .ply/.pcd 三维点云文件。")


# ---------------------------------------------------------------------------
# Fixed-station engine (plan A): background differencing + RGB / silhouette / height
# ---------------------------------------------------------------------------

class StationEngine:
    methods = ["STATION-v1"]

    def __init__(self, category: str, model_dir: Path, data_root: Path | None = None) -> None:
        from detector.station import StationModel

        self.category = category
        self.model_dir = Path(model_dir)
        self.cat_root = Path(data_root or ROOT / "data" / "raw") / category
        self._lock = threading.Lock()
        self.model = StationModel.load(self.model_dir / "station_model.npz")
        thr = json.loads((self.model_dir / "thresholds_station_v1.json").read_text(encoding="utf-8"))
        if thr.get("model_id") != self.model.model_id:
            raise ValueError("thresholds_station_v1.json belongs to a different station model - rebuild")
        self.thr = float(thr["image_threshold"])
        self.thr_rgbd, self.thr_fpfh = self.thr, None  # /api/health compatibility
        seg = self.model.meta.get("segmentation", {})
        self.legacy = bool(seg.get("legacy", False))
        self.seg_cfg = SegConfig(**seg.get("config", {}))
        self.station = self.model.cfg.station
        if "rgb" in self.model.cfg.branches:  # warm the backbone so the first live shot is not slow
            from features.rgb_backbone import rgb_feature_grid
            rgb_feature_grid(np.zeros((64, 64, 3), np.uint8), np.ones((64, 64), bool))

    def infer_uploaded(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        xyz_file = rgb_file = side_file = None
        for fname, data in files:
            ext = Path(fname).suffix.lower()
            if ext in {".tif", ".tiff"}:
                xyz_file = (fname, data)
            elif ext in {".png", ".jpg", ".jpeg", ".bmp"}:
                rgb_file = (fname, data)
            elif ext == ".json":
                side_file = (fname, data)
        if xyz_file is None or rgb_file is None:
            raise ValueError("工位模式需要同时上传对齐的 .tiff（XYZ）与 .png（RGB）。")
        t0 = time.perf_counter()
        xyz = np.asarray(imread(io.BytesIO(xyz_file[1])), dtype=np.float32)[..., :3]
        valid = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)
        span = float(np.linalg.norm(np.ptp(xyz[valid], axis=0))) if valid.any() else 0.0
        if span > 1.5:  # millimetre export
            xyz = xyz * np.float32(0.001)
        rgb = np.asarray(Image.open(io.BytesIO(rgb_file[1])).convert("RGB"), dtype=np.uint8)
        if rgb.shape[:2] != xyz.shape[:2]:
            raise ValueError(f"RGB {rgb.shape[:2]} 与 XYZ {xyz.shape[:2]} 尺寸不一致")
        bg_id = None
        if side_file is not None:
            try:
                bg_id = json.loads(side_file[1].decode("utf-8")).get("background")
            except ValueError:
                bg_id = None
        bg = None
        if not self.legacy:
            bg = load_background(self.cat_root, bg_id)
            if bg is None:
                raise ValueError(f"{self.cat_root} 下没有空工位背景参考，请在采集端按 B 拍摄。")
        sid = sha256(f"live/{xyz_file[0]}/{len(xyz_file[1])}".encode()).hexdigest()[:24]

        with self._lock:
            frame = build_frame(sid, self.category, rgb, xyz, bg, self.seg_cfg, legacy=self.legacy)
            pred = self.model.predict(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s = frame.sample
        mask = s.input_valid_mask
        bz = pred["branch_scores"]
        vmin, vmax = -1.0, max(2.0 * self.thr, self.thr + 4.0)
        crop = _crop_bbox(mask | pred["missing_mask"], pad=18)
        y0, y1, x0, x1 = crop
        rgb_clean = np.broadcast_to(PAPER_RGB, rgb.shape).copy()
        rgb_clean[mask] = rgb[mask]
        heat = render_heatmap_overlay(rgb, mask, pred["score_map"], vmin=vmin, vmax=vmax)
        miss = pred["missing_mask"]
        if miss.any():  # material that should be there but is not (cut / notch)
            ring = ndimage.binary_dilation(miss, iterations=1) & ~ndimage.binary_erosion(miss, iterations=1)
            heat[miss] = (0.5 * heat[miss] + 0.5 * np.array([230, 40, 40])).astype(np.uint8)
            heat[ring] = (200, 0, 0)
        names = {"rgb": "RGB", "silhouette": "轮廓", "height": "高度"}
        detail = " / ".join(f"{names[k]} {v:+.1f}" for k, v in bz.items())
        geo = [bz[k] for k in ("silhouette", "height") if k in bz]
        payload = pack_demo_payload(
            name=Path(xyz_file[0]).name,
            subtitle=f"固定工位 {self.station} · {detail}",
            mode="STATION-v1",
            fg_xyz=s.points,
            fg_rgb=rgb.reshape(-1, 3)[s.pixel_index],
            fg_scores=pred["point_scores"],
            bg_xyz=xyz[valid & ~mask],
            bg_rgb=rgb[valid & ~mask],
            rgb_preview=rgb_clean[y0:y1, x0:x1],
            heat_preview=heat[y0:y1, x0:x1],
            score_fused=pred["image_score"],
            score_3d=max(geo) if geo else None,
            score_2d=bz.get("rgb"),
            threshold=self.thr,
            vmin=vmin,
            vmax=vmax,
            n_raw=int(valid.sum()),
            n_fg=int(len(s.points)),
            timing_ms=elapsed_ms,
        )
        payload.update(
            branch_scores={k: round(v, 3) for k, v in bz.items()},
            registration=pred["registration"],
            segmentation=frame.seg_info,
            background_id=frame.background_id,
        )
        return payload


# ---------------------------------------------------------------------------
# Minimal stdlib multipart/form-data parser (Python 3.12+ safe, no cgi)
# ---------------------------------------------------------------------------

def _parse_multipart(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"')
            break
    if not boundary:
        raise ValueError("Missing multipart boundary")

    delim = ("--" + boundary).encode("utf-8")
    chunks = body.split(delim)
    files: list[tuple[str, bytes]] = []
    for chunk in chunks[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        sep = chunk.find(b"\r\n\r\n")
        if sep < 0:
            continue
        header_raw = chunk[:sep].decode("utf-8", errors="replace")
        payload = chunk[sep + 4 :]
        filename = None
        for line in header_raw.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                for item in line.split(";"):
                    item = item.strip()
                    if item.lower().startswith("filename="):
                        filename = item.split("=", 1)[1].strip().strip('"')
        if filename and payload:
            files.append((filename, payload))
    return files


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

def make_handler(engine: "LiveEngine | StationEngine", watch_dir: Path | None):
    latest_cache: dict[str, Any] = {"mtime": 0.0, "payload": None}

    def _poll_watch_dir() -> dict[str, Any] | None:
        if watch_dir is None or not watch_dir.is_dir():
            return None
        cands = [
            p for p in watch_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".tif", ".tiff", ".ply", ".pcd"}
        ]
        if not cands:
            return None
        newest = max(cands, key=lambda p: p.stat().st_mtime)
        mt = newest.stat().st_mtime
        if mt <= latest_cache["mtime"] and latest_cache["payload"] is not None:
            return latest_cache["payload"]

        files = [(newest.name, newest.read_bytes())]
        if newest.suffix.lower() in {".tif", ".tiff"}:
            for ext in (".png", ".jpg", ".jpeg"):
                sib = newest.with_suffix(ext)
                if sib.is_file():
                    files.append((sib.name, sib.read_bytes()))
                    break
            sidecar = newest.with_suffix(".json")
            if sidecar.is_file():
                files.append((sidecar.name, sidecar.read_bytes()))
        payload = engine.infer_uploaded(files)
        payload["watch_mtime"] = mt
        latest_cache["mtime"] = mt
        latest_cache["payload"] = payload
        return payload

    class Handler(BaseHTTPRequestHandler):
        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"} | {f"/{name}" for name in DECK_NAMES}:
                deck = next((ROOT / "presentation" / name for name in DECK_NAMES
                             if (ROOT / "presentation" / name).is_file()), None)
                if deck is None:
                    self._send_json(404, {"ok": False, "error": f"presentation/ 下未找到汇报页（{' / '.join(DECK_NAMES)}）"})
                    return
                raw = deck.read_bytes()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/health":
                self._send_json(200, {
                    "ok": True,
                    "category": engine.category,
                    "methods": getattr(engine, "methods", ["RGBD-2B", "FPFH-v2.1"]),
                    "thr_rgbd": engine.thr_rgbd,
                    "thr_fpfh": engine.thr_fpfh,
                    "watch_dir": str(watch_dir) if watch_dir else None,
                })
                return

            if path == "/api/latest":
                try:
                    payload = _poll_watch_dir()
                    self._send_json(200, {"ok": True, "payload": payload})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/infer":
                self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 80 * 1024 * 1024:
                    raise ValueError("上传体积超出限制（最大 80 MB）")
                body = self.rfile.read(length)
                ctype = self.headers.get("Content-Type", "")
                files = _parse_multipart(ctype, body)
                if not files:
                    raise ValueError("未解析到上传文件")
                payload = engine.infer_uploaded(files)
                self._send_json(200, {"ok": True, "payload": payload})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[live_server] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="本地实时三维缺陷检测推理服务（配合第 14 页演示台）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--category", default="cable_gland")
    parser.add_argument("--model-dir", type=Path, default=None, help="可选：自定义模型目录（默认 models/）")
    parser.add_argument("--watch", type=Path, default=None, help="可选：监听相机导出的文件夹路径（如 outputs/live_inbox）")
    parser.add_argument("--engine", choices=("auto", "station", "legacy"), default="auto",
                        help="auto：模型目录含 station_model.npz 时使用固定工位引擎")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw", help="工位背景参考所在数据根目录")
    args = parser.parse_args()

    model_dir = args.model_dir or (ROOT / "models")
    use_station = args.engine == "station" or (
        args.engine == "auto" and (model_dir / "station_model.npz").is_file())
    if use_station:
        print(f"Loading fixed-station model from {model_dir} ...", flush=True)
        engine = StationEngine(args.category, model_dir, args.data_root)
    else:
        print("Loading RGBD-2B & FPFH-v2.1 models into memory...", flush=True)
        engine = LiveEngine(category=args.category, model_dir=args.model_dir)
    if args.watch is not None:
        args.watch.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.watch))
    url = f"http://{args.host}:{args.port}/#s14"
    print(f"Live demo server ready: {url}", flush=True)
    if args.watch is not None:
        print(f"Watching camera inbox folder: {args.watch.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down live server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
