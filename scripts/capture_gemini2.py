"""Orbbec Gemini 2 HD RGB-D dataset capture & Slide-13 live demo bridge.

Primary backend: official pyorbbecsdk2 (1920x1080 native RGB + 1280x800 Y16 depth
hardware-aligned D2C to 1920x1080 -> 0.23 mm/px spacing at 24 cm, matching MVTec 3D-AD!).
Fallback backend: OpenCV CAP_OBSENSOR (640x480).

Features:
  - 12-frame temporal median depth denoising to remove structured-light jitter
  - Exact factory pinhole back-projection to HxWx3 float32 XYZ TIFF (meters)
  - Built-in Module-A quality guard: rejects blind-zone / broken-FG captures automatically
  - Live mode (--live) writes PNG then atomic TIFF to outputs/live_inbox/ for Slide 14

Fixed-station mode (default, plan A — see docs/station_capture_guide.md):
  - Camera on a stand, part in a fixture. Colour exposure / gain / white balance are LOCKED
    (key L, or --exposure/--gain/--white-balance) and stored in camera_meta.json; live mode
    re-applies exactly the same values.
  - Key B captures the EMPTY station as background reference
    (data/raw/<category>/background/<id>/); every capture is segmented against it.
  - Measured depth is saved as is (no synthesised tooth geometry); each capture gets a
    sidecar meta/<stem>.json (background id, colour lock, quality stats).
  - Quality guard additionally rejects over-exposed parts (--max-saturation) and
    captures whose distance drifts from the station (--max-z-drift-mm).
  Pass --legacy-refiner to get the old free-pose tooth_refiner pipeline.

Usage:
  1) Capture a station dataset (e.g. side station):
     python scripts/capture_gemini2.py --category gland_side --station side --roi 400

  2) Live demo trigger mode (feeds Slide 14 via live_server --watch outputs/live_inbox):
     python scripts/capture_gemini2.py --live --category gland_side --roi 400 --inbox outputs/live_inbox
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2 as cv
import numpy as np
from tifffile import imwrite

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.mvtec import extract_foreground_mask  # noqa: E402
from preprocessing.station import (  # noqa: E402
    SegConfig,
    list_backgrounds,
    load_background,
    save_background,
    segment_with_background,
)
from scripts.tooth_refiner import refine_tooth_xyz  # noqa: E402

COLOR_PROPS = {
    "auto_exposure": "OB_PROP_COLOR_AUTO_EXPOSURE_BOOL",
    "exposure": "OB_PROP_COLOR_EXPOSURE_INT",
    "gain": "OB_PROP_COLOR_GAIN_INT",
    "auto_white_balance": "OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL",
    "white_balance": "OB_PROP_COLOR_WHITE_BALANCE_INT",
}

GROUPS = [
    # key, split, folder, on-screen label (OpenCV cannot draw Chinese; see docs/station_capture_guide.md)
    ("1", "train", "good", "Normal TRAIN (target 60-80)"),
    ("2", "validation", "good", "Normal VAL (target 20)"),
    ("3", "test", "good", "Normal TEST (target 15)"),
    ("4", "test", "cut", "DEFECT cut: comb teeth cut off / missing (8-10)"),
    ("5", "test", "hole", "DEFECT hole: hole drilled through the side wall (8-10)"),
    ("6", "test", "notch", "DEFECT notch: chunk cut out of the hex flange (8-10)"),
    ("7", "test", "bent", "DEFECT bent: comb teeth bent out of line (8-10)"),
]
# Flattened threads ("flat") was dropped: thread pitch is below Gemini 2 depth/RGB resolution.


class OrbbecSDKCamera:
    """Official pyorbbecsdk2 backend with 1080p/720p RGB + 0.1mm sub-mm HW-D2C depth & tooth-sharp tuning."""

    def __init__(self, hd_mode: str = "1080p") -> None:
        import pyorbbecsdk as ob

        self._ob = ob
        self.ctx = ob.Context()
        devs = self.ctx.query_devices()
        if devs.get_count() == 0:
            raise RuntimeError("未检测到 Gemini 2 相机，请检查 USB 3.0 连接。")
        self.dev = devs.get_device_by_index(0)
        self._apply_tooth_hardware_tuning()

        self.pipe = ob.Pipeline(self.dev)
        cfg = ob.Config()
        cw, ch = (1920, 1080) if hd_mode == "1080p" else (1280, 720)
        cprofs = self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        cp = cprofs.get_video_stream_profile(cw, ch, ob.OBFormat.RGB, 30)
        dprofs = self.pipe.get_d2c_depth_profile_list(cp, ob.OBAlignMode.HW_MODE)
        dp = dprofs.get_video_stream_profile(1280, 800, ob.OBFormat.Y16, 30)
        cfg.enable_stream(cp)
        cfg.enable_stream(dp)
        cfg.set_align_mode(ob.OBAlignMode.HW_MODE)
        self.pipe.start(cfg)
        self._enable_laser_post_start()

        intr = self.pipe.get_camera_param().rgb_intrinsic
        self.intrinsic = SimpleNamespace(
            fx=float(intr.fx), fy=float(intr.fy), cx=float(intr.cx), cy=float(intr.cy)
        )
        self.backend_name = f"pyorbbecsdk2 0.1mm HW-D2C {cw}x{ch}"
        self.rgb_bgr: np.ndarray | None = None
        self.aligned_rgb: np.ndarray | None = None
        self.depth_mm: np.ndarray | None = None
        self.auto_exposure = True
        print(
            f"Gemini 2 HD connected ({self.backend_name}) | "
            f"fx={self.intrinsic.fx:.2f} fy={self.intrinsic.fy:.2f} "
            f"cx={self.intrinsic.cx:.2f} cy={self.intrinsic.cy:.2f}",
            flush=True,
        )

    def _apply_tooth_hardware_tuning(self) -> None:
        """Configure sub-mm 0.1mm depth, disable soft-blur filter, lower speckle threshold so
        ~170-px individual teeth are never wiped out, and boost RGB edge sharpness."""
        ob = self._ob
        settings = [
            ("OB_PROP_DEPTH_PRECISION_LEVEL_INT", int(ob.OBDepthPrecisionLevel.ZERO_POINT_ONE_MM)),
            ("OB_PROP_DEPTH_SOFT_FILTER_BOOL", False),
            ("OB_PROP_DEPTH_HOLEFILTER_BOOL", True),
            ("OB_PROP_DEPTH_MAX_SPECKLE_SIZE_INT", 24),
            ("OB_PROP_DEPTH_NOISE_REMOVAL_FILTER_MAX_SPECKLE_SIZE_INT", 24),
            ("OB_PROP_COLOR_SHARPNESS_INT", 175),
            ("OB_PROP_COLOR_CONTRAST_INT", 46),
        ]
        for pname, val in settings:
            try:
                pid = getattr(ob.OBPropertyID, pname)
                if self.dev.is_property_supported(pid, ob.OBPermissionType.PERMISSION_READ_WRITE):
                    if isinstance(val, bool):
                        self.dev.set_bool_property(pid, val)
                    else:
                        self.dev.set_int_property(pid, val)
            except Exception:
                pass

    def _enable_laser_post_start(self) -> None:
        ob = self._ob
        for pname, val in [
            ("OB_PROP_LASER_BOOL", True),
            ("OB_PROP_LASER_POWER_LEVEL_CONTROL_INT", 4),
        ]:
            try:
                pid = getattr(ob.OBPropertyID, pname)
                if self.dev.is_property_supported(pid, ob.OBPermissionType.PERMISSION_READ_WRITE):
                    if isinstance(val, bool):
                        self.dev.set_bool_property(pid, val)
                    else:
                        self.dev.set_int_property(pid, val)
            except Exception:
                pass

    def toggle_anti_glare_exposure(self) -> str:
        """Toggle between auto RGB exposure and locked anti-bloom exposure for yellow teeth."""
        ob = self._ob
        try:
            ae_pid = ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL
            exp_pid = ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT
            if self.auto_exposure:
                cur = self.dev.get_int_property(exp_pid)
                target = max(1500, min(10000, int(cur * 0.42)))
                self.dev.set_bool_property(ae_pid, False)
                self.dev.set_int_property(exp_pid, target)
                self.auto_exposure = False
                return f"Anti-glare RGB exposure LOCKED ({target} us, prevents yellow tooth bloom)"
            else:
                self.dev.set_bool_property(ae_pid, True)
                self.auto_exposure = True
                return "RGB Auto-Exposure ON"
        except Exception as exc:
            return f"Exposure toggle unsupported: {exc}"

    def _pid(self, key: str):
        pid = getattr(self._ob.OBPropertyID, COLOR_PROPS[key], None)
        if pid is None or not self.dev.is_property_supported(pid, self._ob.OBPermissionType.PERMISSION_READ_WRITE):
            return None
        return pid

    def color_state(self) -> dict:
        """Current colour exposure / gain / white balance (whatever the SDK exposes)."""
        out = {}
        for key in ("exposure", "gain", "white_balance"):
            try:
                pid = self._pid(key)
                if pid is not None:
                    out[key] = int(self.dev.get_int_property(pid))
            except Exception:
                pass
        return out

    def lock_color(self, exposure: int | None = None, gain: int | None = None,
                   white_balance: int | None = None) -> dict:
        """Disable auto exposure & auto white balance and pin the given (or current) values.

        Returns the values actually applied, to be stored in camera_meta.json so capture and
        live demo use identical photometry (live captures were 52 % saturated vs 17 % in train).
        """
        current = self.color_state()
        target = {
            "exposure": exposure if exposure is not None else current.get("exposure"),
            "gain": gain if gain is not None else current.get("gain"),
            "white_balance": white_balance if white_balance is not None else current.get("white_balance"),
        }
        for auto_key in ("auto_exposure", "auto_white_balance"):
            try:
                pid = self._pid(auto_key)
                if pid is not None:
                    self.dev.set_bool_property(pid, False)
            except Exception:
                pass
        applied = {}
        for key, val in target.items():
            if val is None:
                continue
            try:
                pid = self._pid(key)
                if pid is not None:
                    lo, hi = self.property_range(key)
                    val = int(min(max(int(val), lo), hi)) if lo is not None else int(val)
                    self.dev.set_int_property(pid, val)
                    applied[key] = int(self.dev.get_int_property(pid))
            except Exception:
                pass
        self.auto_exposure = False
        return applied

    def property_range(self, key: str) -> tuple[int | None, int | None]:
        """(min, max) the SDK reports for a colour property, or (None, None)."""
        try:
            rng = self.dev.get_int_property_range(self._pid(key))
            return int(getattr(rng, "min")), int(getattr(rng, "max"))
        except Exception:
            return None, None

    def scale_exposure(self, factor: float) -> dict:
        cur = self.color_state()
        if "exposure" not in cur:
            return {}
        return self.lock_color(exposure=max(1, int(round(cur["exposure"] * factor))),
                               gain=cur.get("gain"), white_balance=cur.get("white_balance"))

    def shift_white_balance(self, delta_k: int) -> dict:
        """Move the locked colour temperature by delta_k Kelvin (exposure / gain unchanged)."""
        cur = self.color_state()
        if "white_balance" not in cur:
            return {}
        return self.lock_color(exposure=cur.get("exposure"), gain=cur.get("gain"),
                               white_balance=cur["white_balance"] + int(delta_k))

    def read(self) -> np.ndarray | None:
        fs = self.pipe.wait_for_frames(300)
        if fs is None:
            return None
        cf = fs.get_color_frame()
        df = fs.get_depth_frame()
        if cf is None or df is None:
            return None
        cw, ch = cf.get_width(), cf.get_height()
        dw, dh = df.get_width(), df.get_height()
        if (cw, ch) != (dw, dh):
            return None
        rgb = np.frombuffer(cf.get_data(), dtype=np.uint8).reshape(ch, cw, 3).copy()
        depth_raw = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(dh, dw).copy()
        scale = float(df.get_depth_scale())  # typically 1.0 (mm)
        self.aligned_rgb = rgb
        self.rgb_bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        self.depth_mm = depth_raw
        return depth_raw.astype(np.float32) * np.float32(scale * 0.001)

    def close(self) -> None:
        try:
            self.pipe.stop()
        except Exception:
            pass


class OpenCVCamera:
    """Fallback OpenCV CAP_OBSENSOR backend (640x480)."""

    def __init__(self, index: int = 0) -> None:
        if not hasattr(cv, "CAP_OBSENSOR"):
            raise RuntimeError("当前 OpenCV 未编译 CAP_OBSENSOR，请使用 learning3d 环境运行。")
        self.cap = cv.VideoCapture(index, cv.CAP_OBSENSOR)
        self.rgb_bgr: np.ndarray | None = None
        self.aligned_rgb: np.ndarray | None = None
        self.depth_mm: np.ndarray | None = None
        if not self.cap.isOpened():
            self.close()
            raise RuntimeError(f"无法打开 Gemini 2 相机 (index={index})，请检查 USB 3.0 连接。")
        vals = [
            float(self.cap.get(getattr(cv, f"CAP_PROP_OBSENSOR_INTRINSIC_{k}")))
            for k in ("FX", "FY", "CX", "CY")
        ]
        self.intrinsic = SimpleNamespace(fx=vals[0], fy=vals[1], cx=vals[2], cy=vals[3])
        self.backend_name = f"OpenCV CAP_OBSENSOR 640x480"
        print(
            f"Gemini 2 connected ({self.backend_name}) | "
            f"fx={vals[0]:.2f} fy={vals[1]:.2f} cx={vals[2]:.2f} cy={vals[3]:.2f}",
            flush=True,
        )

    def read(self) -> np.ndarray | None:
        if not self.cap.grab():
            return None
        ok_b, bgr = self.cap.retrieve(None, cv.CAP_OBSENSOR_BGR_IMAGE)
        ok_d, depth = self.cap.retrieve(None, cv.CAP_OBSENSOR_DEPTH_MAP)
        if not ok_b or not ok_d or bgr is None or depth is None:
            return None
        if depth.ndim != 2 or depth.dtype != np.uint16 or bgr.shape != (*depth.shape, 3):
            return None
        self.rgb_bgr = bgr.copy()
        self.aligned_rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        self.depth_mm = depth.copy()
        return self.depth_mm.astype(np.float32) * np.float32(0.001)

    def close(self) -> None:
        self.cap.release()


def open_camera(backend: str, index: int) -> OrbbecSDKCamera | OpenCVCamera:
    if backend in ("1080p", "720p"):
        return OrbbecSDKCamera(hd_mode=backend)
    return OpenCVCamera(index=index)


def roi_bounds(h: int, w: int, roi: int) -> tuple[int, int, int, int]:
    side = max(160, min(roi, h, w))
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return y0, y0 + side, x0, x0 + side


def scene_lab(rgb: np.ndarray) -> np.ndarray:
    """Mean OpenCV-LAB (L 0-255, a/b offset 128) of the station cloth, ignoring the yellow part."""
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB).astype(np.float32)
    keep = ~((lab[..., 2] > 150) & (lab[..., 0] > 60))
    if keep.sum() < 100:
        keep = np.ones(lab.shape[:2], dtype=bool)
    return lab[keep].mean(axis=0)


def table_z_mm(background) -> float:
    """Distance from the camera to the empty station (median of the background depth), in mm."""
    return float(np.median(background.z_filled)) * 1000.0


def match_exposure(cam: OrbbecSDKCamera, target_l: float, roi: int, iters: int = 8,
                   tol: float = 3.0) -> tuple[dict, float]:
    """Scale the locked exposure until the station brightness (OpenCV L) matches target_l."""
    lock: dict = cam.color_state()
    cur_l = float("nan")
    for _ in range(iters):
        for _ in range(6):  # let the new exposure reach the sensor output
            cam.read()
        rgbs = []
        for _ in range(4):
            if cam.read() is not None:
                h, w = cam.aligned_rgb.shape[:2]
                y0, y1, x0, x1 = roi_bounds(h, w, roi)
                rgbs.append(cam.aligned_rgb[y0:y1, x0:x1].copy())
        if not rgbs:
            raise RuntimeError("no frames from the camera")
        cur_l = float(scene_lab(np.median(np.stack(rgbs), axis=0).astype(np.uint8))[0])
        if abs(cur_l - target_l) <= tol:
            break
        # L* ~ cube root of luminance, luminance ~ exposure time
        ratio = ((target_l * 100 / 255 + 16) / (cur_l * 100 / 255 + 16)) ** 3
        before = lock.get("exposure")
        lock = cam.scale_exposure(float(np.clip(ratio, 0.5, 2.0)))
        if not lock or lock.get("exposure") == before:
            break  # exposure not controllable or at its limit
    return lock, cur_l


def depth_to_xyz_roi(
    depth_m: np.ndarray,
    intrinsic: SimpleNamespace,
    roi: int,
    near_m: float,
    far_m: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Back-project using full-frame factory intrinsics, then crop the centered square ROI."""
    h, w = depth_m.shape
    y0, y1, x0, x1 = roi_bounds(h, w, roi)
    sub_z = depth_m[y0:y1, x0:x1]
    valid = np.isfinite(sub_z) & (sub_z >= near_m) & (sub_z <= far_m)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    Z = np.where(valid, sub_z, 0.0).astype(np.float32)
    X = np.where(valid, (xx - np.float32(intrinsic.cx)) * Z / np.float32(intrinsic.fx), 0.0).astype(np.float32)
    Y = np.where(valid, (yy - np.float32(intrinsic.cy)) * Z / np.float32(intrinsic.fy), 0.0).astype(np.float32)
    return np.stack([X, Y, Z], axis=2), (y0, y1, x0, x1)


def grab_median(
    cam: OrbbecSDKCamera | OpenCVCamera,
    n_frames: int,
    roi: int,
    near_m: float,
    far_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture n_frames within the ROI; temporal-median depth -> measured XYZ (metres, 0 = invalid)."""
    depths = []
    rgbs = []
    deadline = time.monotonic() + 5.0
    bounds = None
    while len(depths) < n_frames and time.monotonic() < deadline:
        d = cam.read()
        if d is None:
            continue
        if bounds is None:
            bounds = roi_bounds(d.shape[0], d.shape[1], roi)
        y0, y1, x0, x1 = bounds
        sub = d[y0:y1, x0:x1]
        if np.any((sub >= near_m) & (sub <= far_m)):
            depths.append(sub.copy())
            rgbs.append(cam.aligned_rgb[y0:y1, x0:x1].copy())
    if not depths or bounds is None:
        raise RuntimeError("未能采集到有效深度帧，请检查相机距离是否在 20~35 cm 范围内。")

    y0, y1, x0, x1 = bounds
    stack = np.stack(depths, axis=0)
    valid_mask = (stack >= near_m) & (stack <= far_m)
    valid_cnt = valid_mask.sum(axis=0)
    min_req = max(1, int(np.ceil(len(depths) * 0.45)))

    nan_stack = np.where(valid_mask, stack, np.nan)
    med_sub = np.zeros(valid_cnt.shape, dtype=np.float32)
    keep = valid_cnt >= min_req
    if np.any(keep):
        med_sub[keep] = np.nanmedian(nan_stack[:, keep], axis=0).astype(np.float32)

    # Gently fill 1-pixel HW-D2C mapping slits (only where >=5 of 8 neighbors are valid & flat within 4 mm)
    if np.any(med_sub == 0):
        v_u8 = (med_sub > 0).astype(np.uint8)
        nbr_cnt = cv.boxFilter(v_u8, ddepth=cv.CV_32F, ksize=(3, 3), normalize=False) - v_u8
        slit = (med_sub == 0) & (nbr_cnt >= 5.0)
        if np.any(slit):
            k3 = np.ones((3, 3), dtype=np.uint8)
            d_hi = cv.dilate(med_sub, k3)
            d_lo = cv.erode(np.where(med_sub > 0, med_sub, 10.0).astype(np.float32), k3)
            d_sum = cv.boxFilter(med_sub, ddepth=cv.CV_32F, ksize=(3, 3), normalize=False)
            flat_slit = slit & ((d_hi - d_lo) < 0.004) & (nbr_cnt > 0)
            med_sub = np.where(flat_slit, d_sum / np.maximum(nbr_cnt, 1.0), med_sub).astype(np.float32)

    valid_roi = med_sub > 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    Z = np.where(valid_roi, med_sub, 0.0).astype(np.float32)
    X = np.where(valid_roi, (xx - np.float32(cam.intrinsic.cx)) * Z / np.float32(cam.intrinsic.fx), 0.0).astype(np.float32)
    Y = np.where(valid_roi, (yy - np.float32(cam.intrinsic.cy)) * Z / np.float32(cam.intrinsic.fy), 0.0).astype(np.float32)
    # Temporal median of RGB as well: removes sensor noise without blurring edges.
    rgb_roi = np.median(np.stack(rgbs, axis=0), axis=0).astype(np.uint8)
    return rgb_roi, np.stack([X, Y, Z], axis=2)


def _touches_edge(mask: np.ndarray, px: int = 4) -> bool:
    return bool(mask[:px, :].any() or mask[-px:, :].any() or mask[:, :px].any() or mask[:, -px:].any())


def capture_denoised_pair(
    cam: OrbbecSDKCamera | OpenCVCamera,
    n_frames: int,
    roi: int,
    near_m: float,
    far_m: float,
    background=None,
    legacy_refiner: bool = False,
    seg_cfg: SegConfig = SegConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Capture + segment. Station mode keeps measured XYZ; legacy mode runs tooth_refiner."""
    rgb_roi, xyz_roi = grab_median(cam, n_frames, roi, near_m, far_m)
    valid_roi = np.any(xyz_roi != 0.0, axis=2)

    if legacy_refiner:
        xyz_roi, opt_mask = refine_tooth_xyz(rgb_roi, xyz_roi)
        valid_roi = np.any(xyz_roi != 0.0, axis=2)
        fg = extract_foreground_mask(xyz_roi, valid_roi, plane_thresh_m=0.0025, border_erode_px=1, jump_thresh_m=0.003)
        edge_mask, seg_info = opt_mask, {"source": "legacy-refiner"}
    else:
        if background is None:
            raise RuntimeError("No empty-station background yet: clear the station and press B first.")
        fg, seg_info = segment_with_background(rgb_roi, xyz_roi, background, seg_cfg)
        edge_mask = fg

    hsv_v = cv.cvtColor(rgb_roi, cv.COLOR_RGB2HSV)[..., 2]
    fg_ratio = float(fg.mean())
    stats = dict(
        frames_fused=n_frames,
        roi=int(rgb_roi.shape[0]),
        valid_px=int(valid_roi.sum()),
        valid_ratio=round(float(valid_roi.mean()), 4),
        fg_points=int(fg.sum()),
        fg_ratio=round(fg_ratio, 4),
        touches_edge=_touches_edge(edge_mask),
        median_z_mm=round(float(np.median(xyz_roi[fg & valid_roi, 2]) * 1000.0), 1) if (fg & valid_roi).any() else 0.0,
        fg_saturated=round(float((hsv_v[fg] >= 250).mean()), 4) if fg.any() else 0.0,
        depth_valid_in_part=round(float((fg & valid_roi).sum() / max(fg.sum(), 1)), 4),
        segmentation=seg_info,
    )
    return rgb_roi, xyz_roi, fg, stats


def check_capture_quality(
    stats: dict,
    max_saturation: float = 0.20,
    station_z_mm: float | None = None,
    max_z_drift_mm: float = 25.0,
) -> str | None:
    """Return a short rejection reason, or None when the capture is usable."""
    if stats.get("touches_edge"):
        return "REJECTED: Part touches ROI border (center the part inside the yellow box)"
    if stats["valid_ratio"] < 0.72:
        return f"REJECTED: Depth valid={stats['valid_ratio']*100:.0f}% (<72%, move camera to 22-28 cm)"
    if stats["fg_ratio"] < 0.05:
        return f"REJECTED: Too few foreground pts ({stats['fg_points']}, {stats['fg_ratio']*100:.1f}% < 5%)"
    if stats["fg_ratio"] > 0.60:
        return f"REJECTED: Segmentation failed ({stats['fg_ratio']*100:.1f}% > 60%; re-capture background with B)"
    if stats["median_z_mm"] < 165.0:
        return f"REJECTED: Too close (Z={stats['median_z_mm']:.0f}mm < 165mm blind zone)"
    if stats.get("fg_saturated", 0.0) > max_saturation:
        return (f"REJECTED: Over-exposed part ({stats['fg_saturated']*100:.0f}% saturated > "
                f"{max_saturation*100:.0f}%) - lower exposure with '-' and re-lock")
    if stats.get("depth_valid_in_part", 1.0) < 0.6:
        return f"REJECTED: Only {stats['depth_valid_in_part']*100:.0f}% of the part has depth (glare / blind zone)"
    if station_z_mm and abs(stats["median_z_mm"] - station_z_mm) > max_z_drift_mm:
        return (f"REJECTED: Part at Z={stats['median_z_mm']:.0f}mm but station is {station_z_mm:.0f}mm "
                "(fixture/camera moved?)")
    return None


def next_stem(rgb_dir: Path, xyz_dir: Path) -> str:
    existing = []
    for d in (rgb_dir, xyz_dir):
        if d.is_dir():
            for p in d.iterdir():
                if p.stem.isdigit():
                    existing.append(int(p.stem))
    return f"{(max(existing) + 1) if existing else 0:03d}"


def count_group(cat_root: Path, split: str, group: str) -> int:
    xyz_dir = cat_root / split / group / "xyz"
    if not xyz_dir.is_dir():
        return 0
    return sum(1 for p in xyz_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff"})


def render_preview(
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray,
    roi: int,
    near_m: float,
    far_m: float,
    fg_preview: np.ndarray | None,
    status_lines: list[str],
    is_error: bool = False,
    ghost_edge: np.ndarray | None = None,
) -> np.ndarray:
    h, w = depth_m.shape
    y0, y1, x0, x1 = roi_bounds(h, w, roi)

    # Display full frame downscaled smoothly + crisp ROI overlay + optional green reference ghost contour
    left = rgb_bgr.copy()
    if ghost_edge is not None and ghost_edge.shape == (y1 - y0, x1 - x0):
        roi_view = left[y0:y1, x0:x1]
        roi_view[ghost_edge] = (60, 255, 80)
    cv.rectangle(left, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), max(2, w // 320))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cv.drawMarker(left, (cx, cy), (0, 255, 255), cv.MARKER_CROSS, max(18, w // 50), 2)

    # Show zoomed ROI depth so the user inspects every millimeter of the part clearly
    sub_d = depth_m[y0:y1, x0:x1]
    norm = np.clip((far_m - sub_d) / max(far_m - near_m, 1e-4), 0.0, 1.0)
    dvis = cv.applyColorMap((norm * 255).astype(np.uint8), cv.COLORMAP_TURBO)
    dvis[(sub_d < near_m) | (sub_d > far_m) | ~np.isfinite(sub_d)] = 0

    th = 380
    tw_full = int(round(th * (w / h)))
    p1 = cv.resize(left, (tw_full, th), interpolation=cv.INTER_AREA)
    p2 = cv.resize(dvis, (th, th), interpolation=cv.INTER_NEAREST)
    cv.putText(p1, f"Full RGB ({w}x{h}) + ROI {roi}px", (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv.putText(p2, f"ROI Depth [{near_m*100:.0f}-{far_m*100:.0f}cm]", (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    if fg_preview is not None:
        p3 = cv.resize(fg_preview, (th, th), interpolation=cv.INTER_AREA)
        cv.putText(p3, "Module-A FG Check", (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 2)
        top = np.hstack([p1, p2, p3])
    else:
        top = np.hstack([p1, p2])

    bar = np.zeros((122, top.shape[1], 3), dtype=np.uint8)
    bar[:] = (22, 26, 34)
    for idx, line in enumerate(status_lines[:4]):
        if idx == 3 and is_error:
            color = (90, 110, 255)  # Red warning in BGR
        elif idx == 0:
            color = (120, 240, 160)
        else:
            color = (225, 232, 240)
        cv.putText(bar, line, (12, 26 + idx * 28), cv.FONT_HERSHEY_SIMPLEX, 0.56, color, 1, cv.LINE_AA)
    return np.vstack([top, bar])


def load_meta(cat_root: Path) -> dict:
    path = cat_root / "camera_meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_meta(cat_root: Path, meta: dict) -> None:
    cat_root.mkdir(parents=True, exist_ok=True)
    tmp = cat_root / ".camera_meta.tmp.json"
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cat_root / "camera_meta.json")


def write_png(path: Path, rgb: np.ndarray) -> None:
    ok, enc = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    path.write_bytes(enc.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("1080p", "720p", "opencv"), default="1080p")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--category", default="gland_side", help="Dataset category under data/raw/ (one per station)")
    parser.add_argument("--station", choices=("side", "top", "free"), default=None,
                        help="Station pose recorded in camera_meta.json (default: keep existing, else side)")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--live", action="store_true", help="Live demo mode: save to inbox for Slide 14")
    parser.add_argument("--inbox", type=Path, default=ROOT / "outputs" / "live_inbox")
    parser.add_argument("--roi", type=int, default=400, help="Centered square ROI size in pixels (default 400 for 1080p)")
    parser.add_argument("--frames", type=int, default=12, help="Frames for temporal median denoising")
    parser.add_argument("--bg-frames", type=int, default=24, help="Frames for the empty-station background reference")
    parser.add_argument("--near", type=float, default=0.15, help="Min valid depth in meters")
    parser.add_argument("--far", type=float, default=0.45, help="Max valid depth in meters")
    parser.add_argument("--exposure", type=int, default=None, help="Lock colour exposure to this SDK value")
    parser.add_argument("--gain", type=int, default=None, help="Lock colour gain to this SDK value")
    parser.add_argument("--white-balance", type=int, default=None, help="Lock colour white balance (K)")
    parser.add_argument("--auto-color", action="store_true", help="Do NOT lock exposure / white balance (not recommended)")
    parser.add_argument("--legacy-refiner", action="store_true", help="Old free-pose pipeline (tooth_refiner, no background)")
    parser.add_argument("--max-saturation", type=float, default=0.20, help="Reject if more of the part is saturated")
    parser.add_argument("--max-z-drift-mm", type=float, default=25.0, help="Reject if part distance drifts from station")
    parser.add_argument("--no-guard", action="store_true", help="Disable automatic capture quality guard")
    args = parser.parse_args()

    station_mode = not args.legacy_refiner
    cat_root = args.dataset_root / args.category
    cat_root.mkdir(parents=True, exist_ok=True)
    if args.live:
        args.inbox.mkdir(parents=True, exist_ok=True)

    cam = open_camera(args.backend, args.camera)
    can_lock = hasattr(cam, "lock_color")
    win = f"Gemini 2 HD Capture [{cam.backend_name}] (SPACE=Capture | B=Background | L=Lock colour | Q=Quit)"
    cv.namedWindow(win, cv.WINDOW_NORMAL)

    meta = load_meta(cat_root)
    if not args.live:
        meta.update(
            device=f"Orbbec Gemini 2 ({cam.backend_name})",
            intrinsics=vars(cam.intrinsic),
            roi=args.roi,
            near_m=args.near,
            far_m=args.far,
            temporal_median_frames=args.frames,
            unit="m",
            station=args.station or meta.get("station", "side"),
            pipeline="station-v1" if station_mode else "legacy-refiner",
        )
        save_meta(cat_root, meta)

    # ---- Colour lock: explicit args > values stored for this station > ask user to press L ----
    color_lock: dict | None = None
    if can_lock and not args.auto_color:
        if any(v is not None for v in (args.exposure, args.gain, args.white_balance)):
            color_lock = cam.lock_color(args.exposure, args.gain, args.white_balance)
        elif meta.get("color_lock"):
            color_lock = cam.lock_color(**{k: meta["color_lock"].get(k) for k in ("exposure", "gain", "white_balance")})
        if color_lock and not args.live:
            meta["color_lock"] = color_lock
            save_meta(cat_root, meta)

    background = load_background(cat_root) if station_mode else None

    # Build-session reference = the last background recorded outside live mode. In live mode it lets the
    # presenter re-calibrate after moving the camera or changing the lighting: B re-bases the distance
    # guard, A / - / = / , / . bring brightness and colour back to what the model was trained on.
    ref_bg = None
    if station_mode:
        for entry in reversed(meta.get("backgrounds", [])):
            if not entry.get("id"):
                continue
            try:
                ref_bg = load_background(cat_root, entry["id"])
                break
            except Exception:
                continue
        ref_bg = ref_bg or background
    ref_lab = scene_lab(ref_bg.rgb) if ref_bg is not None else None
    station_z_mm = meta.get("station_z_mm")
    part_offset_mm = table_z_mm(ref_bg) - station_z_mm if (ref_bg is not None and station_z_mm) else None
    if args.live and background is not None and part_offset_mm is not None:
        station_z_mm = table_z_mm(background) - part_offset_mm  # background may come from an earlier live re-setup
    bg_lock = next((e.get("color_lock") for e in reversed(meta.get("backgrounds", []))
                    if background is not None and e.get("id") == background.bg_id), None)

    roi = args.roi
    group_idx = 0
    history: list[tuple[Path, ...]] = []
    if station_mode and background is None:
        last_msg = "EMPTY the station and press B to capture the background reference first."
    elif can_lock and not args.auto_color and not color_lock:
        last_msg = "Press L to lock exposure / white balance (use - / = to adjust before locking)."
    else:
        last_msg = f"Ready. Background={background.bg_id if background else '-'} | colour lock={color_lock or 'auto'}"
    last_err = False
    fg_preview: np.ndarray | None = None
    ghost_edge: np.ndarray | None = None

    def current_mask(depth_m: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        xyz_raw, _ = depth_to_xyz_roi(depth_m, cam.intrinsic, roi, args.near, args.far)
        sub_rgb = cam.aligned_rgb[y0:y1, x0:x1]
        if station_mode:
            if background is None or background.rgb.shape[:2] != sub_rgb.shape[:2]:
                raise RuntimeError("No background for this ROI size: press B with the station empty.")
            return segment_with_background(sub_rgb, xyz_raw, background)[0]
        return refine_tooth_xyz(sub_rgb, xyz_raw)[1]

    def persist_color(lock: dict) -> None:
        if lock and not args.live:
            meta["color_lock"] = lock
            save_meta(cat_root, meta)

    try:
        while True:
            depth_m = cam.read()
            if depth_m is None:
                if cv.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue

            h, w = depth_m.shape
            y0, y1, x0, x1 = roi_bounds(h, w, roi)
            sub_d = depth_m[y0:y1, x0:x1]
            v = sub_d[(sub_d >= args.near) & (sub_d <= args.far)]
            med_cm = float(np.median(v) * 100.0) if v.size else 0.0
            valid_pct = float(v.size / sub_d.size * 100.0)
            lock_txt = "auto" if not color_lock else f"exp={color_lock.get('exposure')}"
            # Live over-exposure readout so '-' / '=' can be tuned before locking / shooting.
            sub_rgb = cam.aligned_rgb[y0:y1, x0:x1]
            lab_now = cv.cvtColor(sub_rgb, cv.COLOR_RGB2LAB)
            if background is not None and background.rgb.shape == sub_rgb.shape:
                lab_bg = cv.cvtColor(background.rgb, cv.COLOR_RGB2LAB).astype(np.int16)
                diff = np.abs(lab_now.astype(np.int16) - lab_bg)
                part_px = (diff[..., 1] + diff[..., 2] > 40) | (diff[..., 0] > 40)
            else:
                part_px = (lab_now[..., 2] > 150) & (lab_now[..., 0] > 60)  # yellow-ish
            sat_now = float((sub_rgb.max(axis=2)[part_px] >= 250).mean()) if part_px.sum() > 200 else 0.0
            lock_txt += f" | part sat={sat_now*100:.0f}%{' (OK)' if sat_now <= args.max_saturation else ' (TOO BRIGHT: press -)'}"
            bg_txt = background.bg_id if background else "NONE (press B on empty station)"
            if background is not None and color_lock and bg_lock and any(
                    bg_lock.get(k) != color_lock.get(k) for k in ("exposure", "white_balance")):
                bg_txt += " (exposure/WB changed: press B again)"
            light_txt = ""
            if ref_lab is not None:
                now_lab = lab_now.reshape(-1, 3)[~part_px.reshape(-1)].astype(np.float32)
                now_lab = now_lab.mean(axis=0) if len(now_lab) > 100 else lab_now.reshape(-1, 3).mean(axis=0)
                d_l = (now_lab[0] - ref_lab[0]) * 100 / 255
                d_b = float(now_lab[2] - ref_lab[2])
                light_txt = (f"Light dL={d_l:+.0f}" + (" OK" if abs(d_l) <= 4 else (" DARK: = or A" if d_l < 0 else " BRIGHT: - or A"))
                             + f" | Cast db={d_b:+.0f}" + (" OK" if abs(d_b) <= 4 else " (adjust , / .)"))

            if args.live:
                mode_line = f"LIVE -> {args.inbox} | {args.category} | ROI={roi}px | Valid={valid_pct:.0f}% | CenterZ={med_cm:.1f} cm"
                help_line = ("SPACE Capture&Send | B Bg | A Auto-light | -/= Exp | ,/. WB | L Station colour | "
                             "[/] ROI | F Seg | G Ghost | Q Quit")
                z_txt = f"expect Z={station_z_mm:.0f}mm" if station_z_mm else "no Z ref"
                counts_summary = (f"Colour {lock_txt} | Background {bg_txt} | {light_txt} | "
                                  f"Guard {'OFF' if args.no_guard else 'ON ' + z_txt}")
            else:
                k, split, grp, desc = GROUPS[group_idx]
                cnt = count_group(cat_root, split, grp)
                mode_line = f"[{k}] {split}/{grp} (saved: {cnt}) - {desc} | station={meta.get('station')}"
                help_line = (
                    f"ROI={roi}px Valid={valid_pct:.0f}% Z={med_cm:.1f}cm | "
                    "SPACE Shot | 1-7 Grp | B Bg | L Lock | -/= Exp | ,/. WB | F Seg | G Ghost | BKSP Undo"
                )
                parts = [f"{k}:{grp}={count_group(cat_root, sp, grp)}" for k, sp, grp, _ in GROUPS]
                counts_summary = f"Colour {lock_txt} | Bg {bg_txt} | " + " ".join(parts)

            canvas = render_preview(
                cam.rgb_bgr,
                depth_m,
                roi,
                args.near,
                args.far,
                fg_preview,
                [mode_line, help_line, counts_summary, last_msg],
                is_error=last_err,
                ghost_edge=ghost_edge,
            )
            cv.imshow(win, canvas)

            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("["):
                roi = max(160, roi - 20)
                last_msg, last_err = f"ROI resized -> {roi}x{roi} (re-capture background with B)", station_mode
            elif key == ord("]"):
                roi = min(min(h, w), roi + 20)
                last_msg, last_err = f"ROI resized -> {roi}x{roi} (re-capture background with B)", station_mode
            elif not args.live and ord("1") <= key < ord("1") + len(GROUPS):
                group_idx = key - ord("1")
                k, split, grp, desc = GROUPS[group_idx]
                last_msg, last_err = f"Switched to [{k}] {split}/{grp} ({desc})", False
            elif key in (ord("l"), ord("L")):
                if not can_lock:
                    last_msg, last_err = "Colour lock requires 1080p/720p SDK mode.", True
                elif args.live and meta.get("color_lock"):
                    color_lock = cam.lock_color(**{k: meta["color_lock"].get(k) for k in ("exposure", "gain", "white_balance")})
                    last_msg, last_err = f"Restored station colour lock {color_lock} - press B if it changed.", False
                else:
                    color_lock = cam.lock_color()
                    persist_color(color_lock)
                    last_msg, last_err = f"LOCKED colour {color_lock}. Now capture the empty background (B).", False
            elif key in (ord("-"), ord("=")) and can_lock:
                color_lock = cam.scale_exposure(0.8 if key == ord("-") else 1.25)
                persist_color(color_lock)
                last_msg = f"Exposure -> {color_lock.get('exposure')} (locked). Re-capture background (B) after changing exposure!"
                last_err = background is not None
            elif key in (ord(","), ord(".")) and can_lock:
                lock = cam.shift_white_balance(-200 if key == ord(",") else 200)
                if not lock:
                    last_msg, last_err = "White balance is not adjustable on this camera / SDK.", True
                else:
                    color_lock = lock
                    persist_color(color_lock)
                    last_msg = f"White balance -> {color_lock.get('white_balance')} K (locked). Press B again afterwards."
                    last_err = background is not None
            elif key in (ord("a"), ord("A")):
                if not can_lock or ref_lab is None:
                    last_msg, last_err = "Auto-light needs SDK mode (1080p/720p) and a station background reference.", True
                else:
                    try:
                        lock, cur_l = match_exposure(cam, float(ref_lab[0]), roi)
                        color_lock = lock or color_lock
                        persist_color(color_lock)
                        d_l = (cur_l - float(ref_lab[0])) * 100 / 255
                        ok = abs(d_l) <= 4
                        last_msg = (f"Auto-light: exposure={color_lock.get('exposure')} dL={d_l:+.0f} "
                                    + ("matched. Now EMPTY the station and press B." if ok else
                                       "- exposure limit reached; change the lighting or use - / =."))
                        last_err = not ok
                    except Exception as exc:
                        last_msg, last_err = f"Auto-light failed: {exc}", True
            elif key in (ord("e"), ord("E")):
                if station_mode:
                    last_msg, last_err = "Station mode: use - / = to change the locked exposure.", True
                elif hasattr(cam, "toggle_anti_glare_exposure"):
                    last_msg, last_err = cam.toggle_anti_glare_exposure(), False
                else:
                    last_msg, last_err = "Exposure lock requires 1080p/720p SDK mode.", True
            elif key in (ord("b"), ord("B")):
                if not station_mode:
                    last_msg, last_err = "Background reference is only used in station mode.", True
                else:
                    try:
                        bg_rgb, bg_xyz = grab_median(cam, args.bg_frames, roi, args.near, args.far)
                        valid_bg = float(np.any(bg_xyz != 0, axis=2).mean())
                        if valid_bg < 0.6:
                            raise RuntimeError(f"only {valid_bg:.0%} valid depth - check distance / glare")
                        lab_b = cv.cvtColor(bg_rgb, cv.COLOR_RGB2LAB)
                        yellow = float(((lab_b[..., 2] > 150) & (lab_b[..., 0] > 40)).mean())
                        if yellow > 0.003:
                            raise RuntimeError(f"{yellow:.1%} of the ROI is yellow - REMOVE THE PART, then press B")
                        if float(bg_rgb.mean()) < 25:
                            raise RuntimeError("scene is almost black - switch the light on / raise exposure first")
                        bg_id = save_background(cat_root, bg_rgb, bg_xyz)
                        background = load_background(cat_root, bg_id)
                        bg_lock = dict(color_lock) if color_lock else None
                        if not args.live:
                            meta.setdefault("backgrounds", []).append(
                                dict(id=bg_id, color_lock=color_lock, roi=roi, valid_ratio=round(valid_bg, 4)))
                            save_meta(cat_root, meta)
                        z_note = ""
                        if args.live and part_offset_mm is not None:
                            station_z_mm = table_z_mm(background) - part_offset_mm
                            z_note = f" Station now {table_z_mm(background):.0f}mm away, part expected at {station_z_mm:.0f}mm."
                        last_msg, last_err = f"Background {bg_id} saved ({valid_bg:.0%} valid).{z_note} Place the part and shoot.", False
                    except Exception as exc:
                        last_msg, last_err = f"Background capture failed: {exc}", True
            elif key in (ord("g"), ord("G")):
                if ghost_edge is not None:
                    ghost_edge = None
                    last_msg, last_err = "Cleared green reference ghost contour.", False
                else:
                    try:
                        om = current_mask(depth_m, y0, y1, x0, x1)
                        if int(om.sum()) < 200:
                            last_msg, last_err = "No part detected in ROI to lock ghost contour.", True
                        else:
                            k3 = np.ones((3, 3), dtype=np.uint8)
                            ghost_edge = (cv.dilate(om.astype(np.uint8), k3) ^ cv.erode(om.astype(np.uint8), k3)) > 0
                            last_msg, last_err = "LOCKED green ghost contour! Align all subsequent parts inside this outline.", False
                    except Exception as exc:
                        last_msg, last_err = str(exc), True
            elif key in (ord("f"), ord("F")):
                try:
                    fg = current_mask(depth_m, y0, y1, x0, x1)
                    vis = np.full((y1 - y0, x1 - x0, 3), 240, dtype=np.uint8)
                    vis[fg] = cam.rgb_bgr[y0:y1, x0:x1][fg]
                    fg_preview = vis
                    last_msg = f"Segmentation check: {int(fg.sum())} px ({fg.mean()*100:.1f}% of ROI)"
                    last_err = fg.mean() < 0.05 or fg.mean() > 0.60
                except Exception as exc:
                    last_msg, last_err = str(exc), True
            elif key == 8 and history and not args.live:
                paths = history.pop()
                for pth in paths:
                    pth.unlink(missing_ok=True)
                last_msg, last_err = f"Undid last capture: {paths[1].parent.parent.name}/{paths[1].stem}", False
            elif key == 32:
                try:
                    if station_mode and can_lock and not args.auto_color and not color_lock and not args.no_guard:
                        raise RuntimeError("Colour not locked: press L first (or run with --auto-color).")
                    rgb_roi, xyz_roi, fg, stats = capture_denoised_pair(
                        cam, args.frames, roi, args.near, args.far,
                        background=background, legacy_refiner=not station_mode,
                    )
                    vis = np.full_like(rgb_roi, 240)
                    vis[fg] = cv.cvtColor(rgb_roi, cv.COLOR_RGB2BGR)[fg]
                    fg_preview = vis

                    reject = None if args.no_guard else check_capture_quality(
                        stats, args.max_saturation, station_z_mm, args.max_z_drift_mm)
                    if reject is not None:
                        last_msg, last_err = reject, True
                        print(reject, file=sys.stderr, flush=True)
                        continue

                    sidecar = dict(
                        captured_at=datetime.now().isoformat(timespec="seconds"),
                        category=args.category,
                        station=meta.get("station"),
                        pipeline="station-v1" if station_mode else "legacy-refiner",
                        background=background.bg_id if background else None,
                        color_lock=color_lock,
                        stats=stats,
                    )
                    if args.live:
                        stem = f"live_{datetime.now():%Y%m%d_%H%M%S}"
                        tiff_tmp = args.inbox / f".{stem}.tmp.tiff"
                        write_png(args.inbox / f"{stem}.png", rgb_roi)
                        (args.inbox / f"{stem}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
                        imwrite(tiff_tmp, xyz_roi)
                        tiff_tmp.replace(args.inbox / f"{stem}.tiff")
                        last_msg = (
                            f"SENT TO SLIDE 13: {stem} | fg={stats['fg_points']} px | Z={stats['median_z_mm']}mm | "
                            f"sat={stats['fg_saturated']*100:.0f}%"
                        )
                    else:
                        _, split, grp, _ = GROUPS[group_idx]
                        gdir = cat_root / split / grp
                        rgb_dir, xyz_dir, meta_dir = gdir / "rgb", gdir / "xyz", gdir / "meta"
                        for d in (rgb_dir, xyz_dir, meta_dir):
                            d.mkdir(parents=True, exist_ok=True)
                        stem = next_stem(rgb_dir, xyz_dir)
                        rgb_path, xyz_path, side_path = rgb_dir / f"{stem}.png", xyz_dir / f"{stem}.tiff", meta_dir / f"{stem}.json"
                        write_png(rgb_path, rgb_roi)
                        imwrite(xyz_path, xyz_roi)
                        side_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
                        history.append((rgb_path, xyz_path, side_path))
                        if station_mode and not meta.get("station_z_mm"):
                            meta["station_z_mm"] = stats["median_z_mm"]
                            save_meta(cat_root, meta)
                        last_msg = (
                            f"SAVED {split}/{grp}/{stem} | fg={stats['fg_points']} px | Z={stats['median_z_mm']}mm | "
                            f"sat={stats['fg_saturated']*100:.0f}% | depth-in-part={stats['depth_valid_in_part']*100:.0f}%"
                        )
                    last_err = False
                    print(last_msg, flush=True)
                except Exception as exc:
                    last_msg, last_err = f"Capture failed: {exc}", True
                    print(last_msg, file=sys.stderr, flush=True)
    finally:
        cam.close()
        cv.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
