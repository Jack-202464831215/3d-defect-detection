from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math

import numpy as np
from scipy.spatial import cKDTree

from preprocessing.mvtec import Sample


@dataclass(frozen=True)
class FeatureConfig:
    method: str
    normal_radius_m: float | None = None
    fpfh_radius_m: float | None = None
    normal_max_nn: int = 30
    fpfh_max_nn: int = 100
    min_neighbors: int = 5  # Excludes the point itself.
    viewpoint_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if self.method == "xyz":
            return
        if self.method != "fpfh":
            raise ValueError(f"Unknown feature method: {self.method}")
        radii = (self.normal_radius_m, self.fpfh_radius_m)
        if not all(r is not None and math.isfinite(r) and r > 0 for r in radii):
            raise ValueError("FPFH requires two positive finite radii in meters")
        if self.min_neighbors < 3 or self.min_neighbors >= min(
            self.normal_max_nn, self.fpfh_max_nn
        ):
            raise ValueError("max_nn must allow the query point and min_neighbors")
        if len(self.viewpoint_m) != 3 or not all(map(math.isfinite, self.viewpoint_m)):
            raise ValueError("viewpoint_m must contain three finite coordinates")

    @property
    def feature_id(self) -> str:
        if self.method == "xyz":
            return "xyz-v1"
        import open3d
        import scipy

        identity = dict(config=asdict(self), open3d=open3d.__version__,
                        numpy=np.__version__, scipy=scipy.__version__)
        token = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        return f"fpfh-v1-{token}"


@dataclass(frozen=True)
class FeatureResult:
    features: np.ndarray
    feature_valid_mask: np.ndarray
    feature_id: str
    sample_id: str
    preprocess_id: str


def estimate_normals(points: np.ndarray, config: FeatureConfig):
    """Fit a local plane by PCA. Return oriented normals and usable rows."""
    normals = np.zeros_like(points, dtype=np.float32)
    valid = np.zeros(len(points), dtype=bool)
    if len(points) <= config.min_neighbors:
        return normals, valid
    tree = cKDTree(points)
    camera = np.asarray(config.viewpoint_m)
    k = min(config.normal_max_nn, len(points))
    for start in range(0, len(points), 4096):
        sl = slice(start, start + 4096)
        center = points[sl]
        distances, ids = tree.query(center, k=k, distance_upper_bound=config.normal_radius_m)
        # cKDTree uses len(points) as the index for missing neighbors.
        neighbors = np.isfinite(distances) & (distances > 0)
        count = neighbors.sum(axis=1)
        offsets = points[np.where(neighbors, ids, 0)].astype(np.float64) - center[:, None, :]
        offsets[~neighbors] = 0
        means = offsets.sum(axis=1) / np.maximum(count, 1)[:, None]
        offsets = (offsets - means[:, None, :]) * neighbors[:, :, None]
        eigenvalues, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
        # A line (or coincident points) doesn't define a unique plane.
        ok = (count >= config.min_neighbors) & (eigenvalues[:, 2] > 0) & (
            eigenvalues[:, 1] > 1e-6 * eigenvalues[:, 2]
        )
        normal = axes[:, :, 0]
        towards_camera = np.einsum("ij,ij->i", normal, camera - center)
        dominant = normal[np.arange(len(normal)), np.argmax(np.abs(normal), axis=1)]
        flip = (towards_camera < 0) | ((towards_camera == 0) & (dominant < 0))
        normal[flip] *= -1
        normals[sl] = np.where(ok[:, None], normal, 0)
        valid[sl] = ok
    return normals, valid


def _fpfh(points: np.ndarray, config: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    result = np.zeros((len(points), 33), dtype=np.float32)
    valid = np.zeros(len(points), dtype=bool)
    normals, normal_valid = estimate_normals(points, config)
    rows = np.flatnonzero(normal_valid)
    if len(rows) <= config.min_neighbors:
        return result, valid

    # Invalid normals must not describe the neighborhood of any other point.
    # The slice is internal only; the public result is scattered to original rows.
    support = points[rows]
    cloud = o3d.t.geometry.PointCloud(o3d.core.Tensor(support))
    cloud.point.normals = o3d.core.Tensor(normals[rows])
    data = o3d.t.pipelines.registration.compute_fpfh_feature(
        cloud, max_nn=min(config.fpfh_max_nn, len(rows)), radius=config.fpfh_radius_m,
    ).numpy()
    tree = cKDTree(support)
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        distances, _ = tree.query(support[sl], k=config.min_neighbors + 1,
                                  distance_upper_bound=config.fpfh_radius_m)
        count = (np.isfinite(distances) & (distances > 0)).sum(axis=1)
        chunk = data[sl]
        ok = (count >= config.min_neighbors) & np.isfinite(chunk).all(axis=1)
        ok &= np.any(chunk != 0, axis=1)
        valid_rows = rows[sl][ok]
        result[valid_rows] = chunk[ok]
        valid[valid_rows] = True
    return result, valid


def extract_features(sample: Sample, config: FeatureConfig) -> FeatureResult:
    points = sample.points
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype != np.float32
            or not np.isfinite(points).all()):
        raise ValueError("Expected finite N×3 float32 points from preprocessing")
    if config.method == "xyz":
        data, valid = points.copy(), np.ones(len(points), dtype=bool)
    else:
        data, valid = _fpfh(points, config)
    return FeatureResult(data, valid, config.feature_id, sample.sample_id, sample.preprocess_id)
