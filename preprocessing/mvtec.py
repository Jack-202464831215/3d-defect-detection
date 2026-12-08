from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from tifffile import imread

SPLITS = ("train", "validation", "test")
UNIT_TO_METERS = {"m": 1.0, "mm": 0.001}


@dataclass(frozen=True)
class ScanRef:
    category: str
    split: str
    group: str
    xyz_path: Path
    rgb_path: Path

    @property
    def sample_id(self) -> str:
        # The directory includes defect names; don't expose them to B/C.
        logical_path = f"{self.category}/{self.split}/{self.group}/{self.xyz_path.stem}"
        return sha256(logical_path.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    category: str
    rgb: np.ndarray
    points: np.ndarray
    pixel_index: np.ndarray
    image_shape: tuple[int, int]
    input_valid_mask: np.ndarray
    preprocess_id: str


def discover_scans(root: Path, category: str) -> tuple[list[ScanRef], list[str]]:
    """Pair files by stem without shuffling or looking at ground truth."""
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError("category must be a single directory name")
    base = root / category
    if not base.is_dir():
        raise FileNotFoundError(f"Category directory not found: {base}")
    scans, issues = [], []
    for split in SPLITS:
        split_dir = base / split
        if not split_dir.is_dir():
            issues.append(f"Missing split: {split_dir}")
            continue
        groups = sorted(path for path in split_dir.iterdir() if path.is_dir())
        if not groups:
            issues.append(f"No sample groups: {split_dir}")
        if split != "test" and not (split_dir / "good").is_dir():
            issues.append(f"Missing normal group: {split_dir / 'good'}")
        for group in groups:
            if split != "test" and group.name != "good":
                issues.append(f"Unexpected non-normal group outside test: {group}")
                continue
            xyz = _by_stem(group / "xyz", {".tif", ".tiff"}, issues)
            rgb = _by_stem(group / "rgb", {".png"}, issues)
            for name in sorted(xyz.keys() ^ rgb.keys()):
                issues.append(f"Missing counterpart for {group / name}")
            for name in sorted(xyz.keys() & rgb.keys()):
                scans.append(ScanRef(category, split, group.name, xyz[name], rgb[name]))
    return scans, issues


def _by_stem(directory: Path, extensions: set[str], issues: list[str]) -> dict[str, Path]:
    paths = {}
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                if path.stem in paths:
                    issues.append(f"Duplicate sample stem: {path}")
                else:
                    paths[path.stem] = path
    if not paths:
        issues.append(f"No input files: {directory}")
    return paths


def extract_foreground_mask(
    xyz_m: np.ndarray,
    valid: np.ndarray,
    plane_thresh_m: float = 0.0025,
    border_erode_px: int = 1,
    jump_thresh_m: float = 0.003,
    seed: int = 0,
) -> np.ndarray:
    """Remove tabletop plane, border clutter, and silhouette flying pixels without using GT."""
    pts = xyz_m[valid]
    if len(pts) < 200:
        return valid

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
        nrm = nrm / ln
        d = -float(nrm @ a)
        cnt = int((np.abs(sub @ nrm + d) < plane_thresh_m).sum())
        if cnt > best_cnt:
            best_cnt, best_nrm, best_d = cnt, nrm, d

    if best_nrm is None or best_cnt < len(sub) * 0.15:
        return valid

    # Least-squares SVD refinement on RANSAC plane inliers to remove tilt residual.
    inliers = np.abs(pts @ best_nrm + best_d) < plane_thresh_m
    if int(inliers.sum()) < 30:
        return valid
    pts_in = pts[inliers]
    center = pts_in.mean(axis=0)
    diff = (pts_in - center).astype(np.float64)
    _, evecs = np.linalg.eigh(diff.T @ diff)
    nrm = evecs[:, 0]
    if float(np.dot(nrm, -center)) < 0.0:
        nrm = -nrm
    above = ((pts - center) @ nrm) >= plane_thresh_m

    fg = np.zeros(valid.shape, dtype=bool)
    fg.flat[np.flatnonzero(valid)[above]] = True
    labeled, n_cc = ndimage.label(fg, structure=np.ones((3, 3), dtype=int))
    if n_cc == 0:
        return valid
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    max_sz = int(sizes.max())
    if max_sz < 64:
        return valid

    # Keep genuine foreground components while dropping tiny speckles and frame-border strips.
    cand_labels = np.flatnonzero(sizes >= max(64, int(0.01 * max_sz)))
    border_mask = np.zeros(valid.shape, dtype=bool)
    border_mask[:2, :] = border_mask[-2:, :] = border_mask[:, :2] = border_mask[:, -2:] = True
    border_labels = set(np.unique(labeled[border_mask]).tolist()) - {0}
    keep_labels = [
        lb for lb in cand_labels
        if lb == int(np.argmax(sizes)) or sizes[lb] >= 0.25 * max_sz or lb not in border_labels
    ]
    fg = np.isin(labeled, keep_labels)

    # Erode only the outer filled silhouette so internal holes/cuts/threads are preserved.
    if border_erode_px > 0:
        filled = ndimage.binary_fill_holes(fg)
        fg = fg & ndimage.binary_erosion(filled, iterations=border_erode_px)

    # Filter sensor flying pixels at steep 2D depth discontinuities.
    if jump_thresh_m > 0:
        nbr_ok = np.zeros(valid.shape, dtype=int)
        for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
            dist = np.linalg.norm(xyz_m[first] - xyz_m[second], axis=2)
            close = fg[first] & fg[second] & (dist < jump_thresh_m)
            nbr_ok[first] += close
            nbr_ok[second] += close
        fg = fg & (nbr_ok >= 2)

    return fg if int(fg.sum()) >= 64 else valid


def load_sample(
    scan: ScanRef,
    source_unit: str,
    foreground: bool = True,
    plane_thresh_m: float = 0.0025,
    border_erode_px: int = 1,
    jump_thresh_m: float = 0.003,
) -> Sample:
    """Flatten in row-major order; preserve each point's original pixel index."""
    if source_unit not in UNIT_TO_METERS:
        raise ValueError("Confirm the source XYZ unit and specify 'm' or 'mm'")
    xyz = imread(scan.xyz_path)
    with Image.open(scan.rgb_path) as image:
        rgb = np.array(image.convert("RGB"))
    if xyz.shape != rgb.shape or not np.issubdtype(xyz.dtype, np.floating):
        raise ValueError(f"Expected aligned floating-point H×W×3 XYZ and RGB: "
                         f"{scan.xyz_path} has {xyz.shape}/{xyz.dtype}, RGB has {rgb.shape}")

    raw_valid = np.isfinite(xyz).all(axis=2) & np.any(xyz != 0, axis=2)
    scale = UNIT_TO_METERS[source_unit]
    xyz_m = np.where(raw_valid[:, :, None], xyz * scale, 0.0).astype(np.float32)

    if foreground:
        valid = extract_foreground_mask(
            xyz_m, raw_valid,
            plane_thresh_m=plane_thresh_m,
            border_erode_px=border_erode_px,
            jump_thresh_m=jump_thresh_m,
        )
        preprocess_id = (
            f"mvtec-v2-fg-{source_unit}-to-m-"
            f"p{plane_thresh_m*1000:g}-e{border_erode_px}-j{jump_thresh_m*1000:g}"
        )
    else:
        valid = raw_valid
        preprocess_id = f"mvtec-v1-{source_unit}-to-m"

    pixel_index = np.flatnonzero(valid)
    points = xyz_m[valid].astype(np.float32)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"No usable point cloud after scaling: {scan.xyz_path}")
    return Sample(scan.sample_id, scan.category, rgb, points, pixel_index, valid.shape, valid,
                  preprocess_id)
