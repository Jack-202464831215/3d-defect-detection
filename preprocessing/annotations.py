"""Ground truth for E and D only; this is not used by load_sample or B."""
import numpy as np
from PIL import Image

from .mvtec import ScanRef


def load_test_ground_truth(scan: ScanRef, image_shape: tuple[int, int]) -> np.ndarray:
    if scan.split != "test":
        raise ValueError("Only test scans have evaluation ground truth")
    if scan.group == "good":
        return np.zeros(image_shape, dtype=bool)
    path = scan.xyz_path.parent.parent / "gt" / f"{scan.xyz_path.stem}.png"
    with Image.open(path) as image:
        mask = np.array(image.convert("L")) != 0
    if mask.shape != image_shape:
        raise ValueError(f"Ground truth size mismatch: {path}")
    return mask
