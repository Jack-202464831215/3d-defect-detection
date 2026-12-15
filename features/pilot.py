"""Compare neighborhood sizes without reading defects or test samples."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from preprocessing.mvtec import ScanRef, load_sample
from .descriptors import FeatureConfig, extract_features


def _spacing(points: np.ndarray) -> float:
    if len(points) < 2:
        raise ValueError("Need at least two points to estimate spacing")
    ids = np.linspace(0, len(points) - 1, min(len(points), 8192), dtype=int)
    distances, _ = cKDTree(points).query(points[ids], k=min(8, len(points)))
    nearest = np.min(np.where((distances > 0) & np.isfinite(distances),
                              distances, np.inf), axis=1)
    nearest = nearest[np.isfinite(nearest)]
    if not len(nearest):
        raise ValueError("Cannot estimate spacing from coincident points")
    return float(np.median(nearest))


def run_pilot(scans: list[ScanRef], unit: str, limit: int = 3, foreground: bool = True) -> dict:
    if limit < 1:
        raise ValueError("limit must be positive")
    train = [s for s in scans if s.split == "train" and s.group == "good"][:limit]
    validation = [s for s in scans if s.split == "validation" and s.group == "good"][:limit]
    if not train or not validation:
        raise ValueError("Need both normal training and normal validation scans")
    train_samples = [load_sample(s, unit, foreground=foreground) for s in train]
    spacing = float(np.median([_spacing(s.points) for s in train_samples]))
    samples = [load_sample(s, unit, foreground=foreground) for s in validation]
    import open3d

    if not foreground:
        configs = [FeatureConfig("fpfh", 3 * spacing, m * spacing) for m in (4, 6, 8)]
    else:
        # Trial 0: single-scale sharp structural FPFH (D=33)
        # Trial 1 (Main): coordinate-conditioned multi-scale sharp+coarse FPFH (D=69)
        # Trial 2: pure multi-scale sharp+coarse FPFH without spatial coordinate conditioning (D=66)
        configs = [
            FeatureConfig("fpfh", 0.0022, 0.0055, voxel_size_m=0.0008, smooth_px=0, l2_normalize=True),
            FeatureConfig("fpfh", 0.0016, 0.0032, voxel_size_m=0.0006, smooth_px=0, l2_normalize=True,
                          extra_fpfh_radius_m=0.0095, pos_weight=6.0),
            FeatureConfig("fpfh", 0.0016, 0.0032, voxel_size_m=0.0006, smooth_px=0, l2_normalize=True,
                          extra_fpfh_radius_m=0.0095, pos_weight=0.0),
        ]

    trials = []
    for config in configs:
        frames = []
        for sample in samples:
            start = perf_counter()
            result = extract_features(sample, config)
            elapsed = perf_counter() - start
            frames.append(dict(sample_id=sample.sample_id, points=len(sample.points),
                               valid_fraction=float(result.feature_valid_mask.mean()),
                               seconds=elapsed))
        trials.append(dict(config=asdict(config), feature_id=config.feature_id,
                           dimension=config.dimension,
                           median_seconds=float(np.median([r["seconds"] for r in frames])),
                           mean_coverage=float(np.mean([r["valid_fraction"] for r in frames])),
                           frames=frames))
    return dict(spacing_m=spacing, foreground=foreground,
                preprocess_id=samples[0].preprocess_id,
                training_sample_ids=[s.sample_id for s in train],
                open3d_version=open3d.__version__, trials=trials,
                note="Coverage and runtime only; no anomaly scores or test labels used.")
