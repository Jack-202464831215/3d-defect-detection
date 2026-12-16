"""Fixed-station preprocessing (Module A, v4): empty-scene background differencing.

With the camera bolted to a stand, the most reliable way to separate the part from the
table / fixture is to compare every capture against a reference capture of the *empty*
station (same camera pose, same locked exposure):

  * depth difference  -> coarse but lighting-independent object body;
  * Lab chroma / brightening difference against the background RGB -> sharp tooth-level
    silhouette (shadows only darken, so they are ignored);
  * colour mask gated by the dilated depth body, plus the eroded depth core.

Nothing is synthesised: measured XYZ is kept as is. Pixels inside the silhouette whose depth
is missing get the nearest measured depth inside the part *only* so that every silhouette
pixel can carry a point (A->B contract); `depth_valid` records which depths are real and the
height branch only ever uses those.

Datasets without a background reference (e.g. the free-pose `real_gemini2_hd` captures) can
still be loaded with `legacy=True` (RANSAC table-plane foreground) for smoke tests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from tifffile import imread, imwrite

from preprocessing.mvtec import Sample, ScanRef, extract_foreground_mask

BACKGROUND_DIR = "background"


@dataclass(frozen=True)
class SegConfig:
    depth_delta_m: float = 0.003   # part must be >= 3 mm closer than the empty station
    chroma_delta: float = 14.0     # minimum Lab a*b* distance from the background colour
    chroma_mid: float = 0.5        # edge = this fraction between background and part chroma (half-max)
    bright_delta: float = 28.0     # or this much brighter (specular PETG); darker = shadow
    gate_px: int = 10              # a colour blob is the part if it touches the depth body (+gate)
    min_area_px: int = 300
    max_hole_px: int = 2500        # enclosed holes up to this size are filled (side hole stays in-part)

    @property
    def preprocess_id(self) -> str:
        return (
            f"station-v2-d{self.depth_delta_m * 1000:g}-c{self.chroma_delta:g}-m{self.chroma_mid:g}"
            f"-b{self.bright_delta:g}-g{self.gate_px}-a{self.min_area_px}-h{self.max_hole_px}"
        )


LEGACY_PREPROCESS_ID = "station-legacy-plane-p2.5-e1-j3"


@dataclass
class Background:
    bg_id: str
    rgb: np.ndarray        # H x W x 3 uint8
    xyz: np.ndarray        # H x W x 3 float32 metres, 0 = invalid
    z_filled: np.ndarray   # H x W float32, holes filled with nearest valid depth


@dataclass(frozen=True)
class StationFrame:
    sample: Sample               # standard A->B sample (points == silhouette pixels)
    height_m: np.ndarray         # H x W float32 height above the empty station, NaN = unmeasured
    depth_valid: np.ndarray      # H x W bool, measured (not filled) depth
    spacing_m: float             # metres per pixel at the part
    background_id: str | None
    seg_info: dict


# ---------------------------------------------------------------------------
# Background reference I/O
# ---------------------------------------------------------------------------

def save_background(cat_root: Path, rgb: np.ndarray, xyz: np.ndarray, bg_id: str | None = None) -> str:
    bg_id = bg_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(cat_root) / BACKGROUND_DIR / bg_id
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(out / "rgb.png")
    tmp = out / ".xyz.tmp.tiff"
    imwrite(tmp, np.asarray(xyz, dtype=np.float32))
    tmp.replace(out / "xyz.tiff")
    return bg_id


def list_backgrounds(cat_root: Path) -> list[str]:
    base = Path(cat_root) / BACKGROUND_DIR
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "xyz.tiff").is_file())


def _fill_nearest(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all() or not valid.any():
        return values.copy()
    _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
    return values[idx[0], idx[1]]


_BG_CACHE: dict[tuple[str, str], Background] = {}


def load_background(cat_root: Path, bg_id: str | None = None) -> Background | None:
    ids = list_backgrounds(cat_root)
    if not ids:
        return None
    if bg_id is None:
        bg_id = ids[-1]
    if bg_id not in ids:
        raise FileNotFoundError(f"Background reference '{bg_id}' not found under {Path(cat_root) / BACKGROUND_DIR}")
    key = (str(Path(cat_root).resolve()), bg_id)
    if key not in _BG_CACHE:
        d = Path(cat_root) / BACKGROUND_DIR / bg_id
        xyz = np.asarray(imread(d / "xyz.tiff"), dtype=np.float32)
        with Image.open(d / "rgb.png") as im:
            rgb = np.array(im.convert("RGB"))
        z = xyz[..., 2]
        valid = np.isfinite(z) & (z > 0)
        if valid.mean() < 0.3:
            raise ValueError(f"Background {bg_id} has only {valid.mean():.0%} valid depth")
        _BG_CACHE[key] = Background(bg_id, rgb, xyz, _fill_nearest(np.where(valid, z, 0), valid).astype(np.float32))
    return _BG_CACHE[key]


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _components(mask: np.ndarray, keep_ratio: float = 0.05, min_area: int = 0) -> np.ndarray:
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    big = int(sizes.max())
    if big < min_area:
        return np.zeros_like(mask)
    keep = np.flatnonzero(sizes >= max(min_area, keep_ratio * big))
    return np.isin(lbl, keep)


def _fill_small_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    holes = ndimage.binary_fill_holes(mask) & ~mask
    if not holes.any():
        return mask
    lbl, _ = ndimage.label(holes)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = max_px + 1
    return mask | np.isin(lbl, np.flatnonzero(sizes <= max_px))


def segment_with_background(
    rgb: np.ndarray, xyz: np.ndarray, bg: Background, cfg: SegConfig = SegConfig()
) -> tuple[np.ndarray, dict]:
    if rgb.shape[:2] != bg.rgb.shape[:2] or xyz.shape != bg.xyz.shape:
        raise ValueError(
            f"Capture {rgb.shape[:2]} does not match background {bg.rgb.shape[:2]} — "
            "ROI changed? Re-capture the empty-station background."
        )
    z = xyz[..., 2]
    valid = np.isfinite(z) & (z > 0)
    depth_fg = valid & ((bg.z_filled - z) > cfg.depth_delta_m)
    depth_fg = ndimage.binary_opening(depth_fg, structure=np.ones((3, 3), bool))
    depth_fg = _components(depth_fg, keep_ratio=0.05, min_area=cfg.min_area_px)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_bg = cv2.cvtColor(bg.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    d_ab = np.hypot(lab[..., 1] - lab_bg[..., 1], lab[..., 2] - lab_bg[..., 2])
    d_l = lab[..., 0] - lab_bg[..., 0]

    # The silhouette EDGE comes from colour only. Depth is missing on glare / stereo-occluded
    # faces and is offset 3-10 px from RGB (D2C), so it must never cut the colour edge.
    # Edge at half-maximum between background chroma (~0) and the part's own chroma: the
    # sub-pixel-correct boundary of a blurred step, instead of a low fixed threshold that
    # swallows the blur halo.
    strong = d_ab > max(3.0 * cfg.chroma_delta, 40.0)
    ref = strong & depth_fg if int((strong & depth_fg).sum()) >= 50 else strong
    part_chroma = float(np.median(d_ab[ref])) if int(ref.sum()) >= 50 else 4.0 * cfg.chroma_delta
    thr = max(cfg.chroma_delta, cfg.chroma_mid * part_chroma)
    color_fg = (d_ab > thr) | (d_l > cfg.bright_delta)  # shadows are darker & same hue -> excluded
    cross = ndimage.generate_binary_structure(2, 1)
    color_fg = ndimage.binary_opening(color_fg, structure=cross)

    # Depth only decides WHICH colour blobs are the part (component-level gate).
    lbl, n = ndimage.label(color_fg, structure=np.ones((3, 3), int))
    if n and depth_fg.any():
        gate = ndimage.binary_dilation(depth_fg, iterations=cfg.gate_px)
        sizes = np.bincount(lbl.ravel())
        touching = np.unique(lbl[gate & color_fg])
        keep = [int(l) for l in touching if l and sizes[l] >= 30]
        mask = np.isin(lbl, keep) if keep else np.zeros_like(color_fg)
        mask = mask if mask.sum() >= cfg.min_area_px else _components(color_fg, 0.05, cfg.min_area_px)
        source = "color-edge+depth-gate"
    else:
        mask = _components(color_fg, keep_ratio=0.05, min_area=cfg.min_area_px)
        source = "color-only"
    mask = _fill_small_holes(mask, cfg.max_hole_px)
    info = dict(
        source=source,
        depth_fg_px=int(depth_fg.sum()),
        chroma_threshold=round(thr, 1),
        part_chroma=round(part_chroma, 1),
        mask_px=int(mask.sum()),
        depth_in_mask=round(float((valid & mask).sum() / max(mask.sum(), 1)), 3),
    )
    return mask, info


def segment_legacy(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Background-free fallback: RANSAC table plane (old pipeline). Returns mask, height, info."""
    z = xyz[..., 2]
    valid = np.isfinite(xyz).all(axis=2) & np.any(xyz != 0, axis=2)
    mask = extract_foreground_mask(xyz, valid, plane_thresh_m=0.0025, border_erode_px=1, jump_thresh_m=0.003)
    # Plane = valid pixels well outside the part.
    table = valid & ~ndimage.binary_dilation(mask, iterations=8)
    pts = xyz[table]
    height = np.full(z.shape, np.nan, np.float32)
    if len(pts) >= 100:
        c = pts.mean(axis=0)
        _, evecs = np.linalg.eigh(np.cov((pts - c).T))
        nrm = evecs[:, 0]
        if float(np.dot(nrm, -c)) < 0:
            nrm = -nrm
        height[valid] = ((xyz[valid] - c) @ nrm).astype(np.float32)
    return mask, height, dict(source="legacy-plane", mask_px=int(mask.sum()))


# ---------------------------------------------------------------------------
# Frame assembly
# ---------------------------------------------------------------------------

def fit_rays(xyz: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-pixel pinhole rays (x/z, y/z, 1) recovered from measured XYZ; also returns 1/f."""
    h, w = valid.shape
    vy, vx = np.nonzero(valid)
    if len(vy) < 100:
        raise ValueError("Too few valid depth pixels to recover camera rays")
    sel = np.linspace(0, len(vy) - 1, min(len(vy), 20000)).astype(int)
    vy, vx = vy[sel], vx[sel]
    zz = xyz[vy, vx, 2]
    ax, bx = np.polyfit(vx.astype(np.float64), (xyz[vy, vx, 0] / zz).astype(np.float64), 1)
    ay, by = np.polyfit(vy.astype(np.float64), (xyz[vy, vx, 1] / zz).astype(np.float64), 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([ax * xx + bx, ay * yy + by, np.ones_like(xx)], axis=2).astype(np.float32)
    return rays, float(0.5 * (abs(ax) + abs(ay)))


def build_frame(
    sample_id: str,
    category: str,
    rgb: np.ndarray,
    xyz: np.ndarray,
    background: Background | None,
    cfg: SegConfig = SegConfig(),
    legacy: bool = False,
) -> StationFrame:
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or rgb.shape[:2] != xyz.shape[:2]:
        raise ValueError(f"Expected aligned HxWx3 XYZ and RGB, got {xyz.shape} / {rgb.shape}")
    z = xyz[..., 2]
    valid = np.isfinite(xyz).all(axis=2) & (z > 0)
    if legacy or background is None:
        if not legacy:
            raise ValueError("No background reference: capture the empty station first (key B), or pass legacy=True")
        mask, height, info = segment_legacy(xyz)
        preprocess_id, bg_id = LEGACY_PREPROCESS_ID, None
    else:
        mask, info = segment_with_background(rgb, xyz, background, cfg)
        height = np.where(valid, background.z_filled - z, np.nan).astype(np.float32)
        preprocess_id, bg_id = cfg.preprocess_id, background.bg_id
    if mask.sum() < 64:
        raise ValueError(f"No part found in the station (mask={int(mask.sum())} px)")

    rays, inv_f = fit_rays(xyz, valid)
    in_part = valid & mask
    if in_part.sum() < 32:
        raise ValueError("Part silhouette has almost no measured depth")
    # Display / contract point cloud: colour-edge rim pixels often carry TABLE depth (D2C offset,
    # stereo shadow); taking that depth drops them onto the plane. Use only depth that is really
    # above the table and fill the rest from the nearest such part pixel. (Scoring does not use
    # these points: height map, mask and spacing below are unchanged.)
    src = in_part
    if not legacy and background is not None:
        above = in_part & (np.nan_to_num(height, nan=0.0) > cfg.depth_delta_m)
        if above.sum() >= 32:
            src = above
    z_fill = _fill_nearest(np.where(src, z, 0.0), src)
    pts = (rays * z_fill[..., None])[mask].astype(np.float32)
    spacing = float(np.median(z[in_part]) * inv_f)
    info = dict(info, depth_valid_in_part=round(float(in_part.sum() / mask.sum()), 4))
    sample = Sample(sample_id, category, np.asarray(rgb, np.uint8), pts, np.flatnonzero(mask),
                    mask.shape, mask, preprocess_id)
    return StationFrame(sample, height, valid, spacing, bg_id, info)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def sidecar_path(scan: ScanRef) -> Path:
    return scan.xyz_path.parent.parent / "meta" / f"{scan.xyz_path.stem}.json"


def read_sidecar(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_station_frame(scan: ScanRef, cfg: SegConfig = SegConfig(), legacy: bool = False) -> StationFrame:
    cat_root = scan.xyz_path.parents[3]
    xyz = np.asarray(imread(scan.xyz_path), dtype=np.float32)
    with Image.open(scan.rgb_path) as im:
        rgb = np.array(im.convert("RGB"))
    bg = None
    if not legacy:
        bg = load_background(cat_root, read_sidecar(sidecar_path(scan)).get("background"))
    return build_frame(scan.sample_id, scan.category, rgb, xyz, bg, cfg, legacy=legacy)


def seg_config_dict(cfg: SegConfig) -> dict:
    return asdict(cfg)
