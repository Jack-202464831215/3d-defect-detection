from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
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


def load_sample(scan: ScanRef, source_unit: str) -> Sample:
    """Flatten in row-major order; preserve each point's original pixel index."""
    if source_unit not in UNIT_TO_METERS:
        raise ValueError("Confirm the source XYZ unit and specify 'm' or 'mm'")
    xyz = imread(scan.xyz_path)
    with Image.open(scan.rgb_path) as image:
        rgb = np.array(image.convert("RGB"))
    if xyz.shape != rgb.shape or not np.issubdtype(xyz.dtype, np.floating):
        raise ValueError(f"Expected aligned floating-point H×W×3 XYZ and RGB: "
                         f"{scan.xyz_path} has {xyz.shape}/{xyz.dtype}, RGB has {rgb.shape}")

    valid = np.isfinite(xyz).all(axis=2) & np.any(xyz != 0, axis=2)
    pixel_index = np.flatnonzero(valid)
    points = (xyz[valid] * UNIT_TO_METERS[source_unit]).astype(np.float32)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"No usable point cloud after scaling: {scan.xyz_path}")
    return Sample(scan.sample_id, scan.category, rgb, points, pixel_index, valid.shape, valid,
                  f"mvtec-v1-{source_unit}-to-m")
