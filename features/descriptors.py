from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from preprocessing.mvtec import Sample


def canonical_coordinates(points: np.ndarray) -> np.ndarray:
    """Rigidly align foreground point cloud to its intrinsic SO(3) PCA frame."""
    if len(points) < 4:
        return (points - points.mean(axis=0, keepdims=True)).astype(np.float32)
    c = points.mean(axis=0)
    p0 = (points - c).astype(np.float64)
    _, evecs = np.linalg.eigh((p0.T @ p0) / len(p0))
    v_min, v_mid, v_maj = evecs[:, 0], evecs[:, 1], evecs[:, 2]
    if float(np.dot(v_min, -c)) < 0.0:
        v_min = -v_min
    u = p0 @ v_maj
    v = p0 @ v_mid
    w = p0 @ v_min
    pos_mask = u >= 0
    neg_mask = ~pos_mask
    if np.any(pos_mask) and np.any(neg_mask):
        s_pos = float(np.mean(v[pos_mask] ** 2 + w[pos_mask] ** 2))
        s_neg = float(np.mean(v[neg_mask] ** 2 + w[neg_mask] ** 2))
        if s_pos < s_neg:
            v_maj = -v_maj
    v_mid = np.cross(v_min, v_maj)
    rot = np.column_stack([v_maj, v_mid, v_min])
    return (p0 @ rot).astype(np.float32)


@dataclass(frozen=True)
class FeatureConfig:
    method: str
    normal_radius_m: float | None = None
    fpfh_radius_m: float | None = None
    normal_max_nn: int = 30
    fpfh_max_nn: int = 100
    min_neighbors: int = 5  # Excludes the point itself.
    viewpoint_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_xyz: bool = False
    canonical_xyz: bool = False
    voxel_size_m: float | None = None
    smooth_px: int = 0
    l2_normalize: bool = False
    extra_fpfh_radius_m: float | None = None
    pos_weight: float = 0.0

    def __post_init__(self):
        if self.method == "xyz":
            return
        if self.method != "fpfh":
            raise ValueError(f"Unknown feature method: {self.method}")
        radii = (self.normal_radius_m, self.fpfh_radius_m)
        if not all(r is not None and math.isfinite(r) and r > 0 for r in radii):
            raise ValueError("FPFH requires two positive finite radii in meters")
        if self.voxel_size_m is not None and (
            not math.isfinite(self.voxel_size_m) or self.voxel_size_m <= 0
        ):
            raise ValueError("voxel_size_m must be positive and finite when set")
        if self.extra_fpfh_radius_m is not None and (
            not math.isfinite(self.extra_fpfh_radius_m) or self.extra_fpfh_radius_m <= 0
        ):
            raise ValueError("extra_fpfh_radius_m must be positive and finite when set")
        if self.smooth_px < 0 or self.pos_weight < 0 or not math.isfinite(self.pos_weight):
            raise ValueError("smooth_px and pos_weight must be finite and non-negative")
        if self.min_neighbors < 3 or self.min_neighbors >= min(
            self.normal_max_nn, self.fpfh_max_nn
        ):
            raise ValueError("max_nn must allow the query point and min_neighbors")
        if len(self.viewpoint_m) != 3 or not all(map(math.isfinite, self.viewpoint_m)):
            raise ValueError("viewpoint_m must contain three finite coordinates")

    @property
    def dimension(self) -> int:
        if self.method == "xyz":
            return 3
        base = 66 if self.extra_fpfh_radius_m is not None else 33
        return base + (3 if self.pos_weight > 0 else 0)

    @property
    def _is_v1_fpfh(self) -> bool:
        return (
            self.voxel_size_m is None
            and self.smooth_px == 0
            and not self.l2_normalize
            and self.extra_fpfh_radius_m is None
            and self.pos_weight == 0.0
        )

    @property
    def feature_id(self) -> str:
        if self.method == "xyz":
            if self.canonical_xyz:
                return "xyz-v2-canonical"
            return "xyz-v2-centered" if self.center_xyz else "xyz-v1"
        import open3d
        import scipy

        if self._is_v1_fpfh:
            legacy_cfg = {
                "method": self.method,
                "normal_radius_m": self.normal_radius_m,
                "fpfh_radius_m": self.fpfh_radius_m,
                "normal_max_nn": self.normal_max_nn,
                "fpfh_max_nn": self.fpfh_max_nn,
                "min_neighbors": self.min_neighbors,
                "viewpoint_m": self.viewpoint_m,
            }
            identity = dict(config=legacy_cfg, open3d=open3d.__version__,
                            numpy=np.__version__, scipy=scipy.__version__)
            token = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            return f"fpfh-v1-{token}"

        identity = dict(config=asdict(self), open3d=open3d.__version__,
                        numpy=np.__version__.split(".")[0], scipy=scipy.__version__.split(".")[0])
        token = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        return f"fpfh-v2-{token}"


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
        neighbors = np.isfinite(distances) & (distances > 0)
        count = neighbors.sum(axis=1)
        offsets = points[np.where(neighbors, ids, 0)].astype(np.float64) - center[:, None, :]
        offsets[~neighbors] = 0
        means = offsets.sum(axis=1) / np.maximum(count, 1)[:, None]
        offsets = (offsets - means[:, None, :]) * neighbors[:, :, None]
        eigenvalues, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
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


def _fpfh_dense(points: np.ndarray, config: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    result = np.zeros((len(points), 33), dtype=np.float32)
    valid = np.zeros(len(points), dtype=bool)
    normals, normal_valid = estimate_normals(points, config)
    rows = np.flatnonzero(normal_valid)
    if len(rows) <= config.min_neighbors:
        return result, valid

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


def _fpfh_voxel_single(
    points: np.ndarray,
    voxel_m: float,
    normal_radius_m: float,
    fpfh_radius_m: float,
    config: FeatureConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FPFH on denoised voxel centroids and interpolate back to all original points."""
    import open3d as o3d

    origin = points.min(axis=0)
    ijk = np.floor((points - origin) / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
    if len(counts) <= config.min_neighbors:
        return _fpfh_dense(points, replace(config, normal_radius_m=normal_radius_m, fpfh_radius_m=fpfh_radius_m))

    support = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(support, inv, points)
    support = (support / counts[:, None]).astype(np.float32)

    sup_cfg = replace(
        config,
        normal_radius_m=normal_radius_m,
        fpfh_radius_m=fpfh_radius_m,
        normal_max_nn=max(config.normal_max_nn, 64),
        fpfh_max_nn=max(config.fpfh_max_nn, 220),
    )
    normals, normal_valid = estimate_normals(support, sup_cfg)
    rows = np.flatnonzero(normal_valid)
    if len(rows) <= config.min_neighbors:
        return np.zeros((len(points), 33), dtype=np.float32), np.zeros(len(points), dtype=bool)

    sup_ok = support[rows]
    cloud = o3d.t.geometry.PointCloud(o3d.core.Tensor(sup_ok))
    cloud.point.normals = o3d.core.Tensor(normals[rows])
    fpfh_sup = o3d.t.pipelines.registration.compute_fpfh_feature(
        cloud, max_nn=min(sup_cfg.fpfh_max_nn, len(sup_ok)), radius=fpfh_radius_m
    ).numpy().astype(np.float32)

    sup_tree = cKDTree(sup_ok)
    sup_dists, _ = sup_tree.query(sup_ok, k=min(config.min_neighbors + 1, len(sup_ok)),
                                  distance_upper_bound=fpfh_radius_m)
    sup_cnt = (np.isfinite(sup_dists) & (sup_dists > 0)).sum(axis=1)
    norms = np.linalg.norm(fpfh_sup, axis=1, keepdims=True)
    good_f = (sup_cnt >= config.min_neighbors) & (norms[:, 0] > 1e-6) & np.isfinite(fpfh_sup).all(axis=1)
    if not np.any(good_f):
        return np.zeros((len(points), 33), dtype=np.float32), np.zeros(len(points), dtype=bool)

    if config.l2_normalize or config.extra_fpfh_radius_m is not None:
        fpfh_sup[good_f] /= norms[good_f]

    sup_final = sup_ok[good_f]
    fpfh_final = fpfh_sup[good_f]
    qtree = cKDTree(sup_final)
    k_interp = min(3, len(sup_final))
    qd, qi = qtree.query(points, k=k_interp, distance_upper_bound=max(normal_radius_m, 2.5 * voxel_m))
    if k_interp == 1:
        qd = qd[:, None]
        qi = qi[:, None]
    qok = np.isfinite(qd[:, 0])
    w = np.where(np.isfinite(qd), 1.0 / np.maximum(qd, 1e-4), 0.0).astype(np.float32)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    feat = (fpfh_final[np.where(np.isfinite(qd), qi, 0)] * w[:, :, None]).sum(axis=1)
    feat[~qok] = 0.0
    return feat.astype(np.float32), qok


def _smooth_2d_features(
    data: np.ndarray,
    valid: np.ndarray,
    pixel_index: np.ndarray,
    image_shape: tuple[int, int],
    smooth_px: int,
) -> np.ndarray:
    if smooth_px <= 1 or not np.any(valid):
        return data
    h, w = int(image_shape[0]), int(image_shape[1])
    dim = data.shape[1]
    fmap = np.zeros((h * w, dim), dtype=np.float32)
    wmap = np.zeros(h * w, dtype=np.float32)
    v_pix = pixel_index[valid]
    fmap[v_pix] = data[valid]
    wmap[v_pix] = 1.0
    fmap_s = ndimage.uniform_filter(fmap.reshape(h, w, dim), size=(smooth_px, smooth_px, 1), mode="constant")
    wmap_s = ndimage.uniform_filter(wmap.reshape(h, w), size=smooth_px, mode="constant")
    out = data.copy()
    out[valid] = fmap_s.reshape(-1, dim)[v_pix] / np.maximum(wmap_s.ravel()[v_pix, None], 1e-8)
    return out


def _fpfh(sample: Sample, config: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    points = sample.points
    if config.voxel_size_m is None:
        data, valid = _fpfh_dense(points, config)
    else:
        data, valid = _fpfh_voxel_single(
            points, config.voxel_size_m, config.normal_radius_m, config.fpfh_radius_m, config
        )
        if config.extra_fpfh_radius_m is not None:
            coarse_r = config.extra_fpfh_radius_m
            coarse_n = max(config.normal_radius_m, 0.4 * coarse_r)
            coarse_v = max(config.voxel_size_m * 2.0, 0.0012)
            data2, valid2 = _fpfh_voxel_single(points, coarse_v, coarse_n, coarse_r, config)
            valid = valid & valid2
            scale = float(1.0 / math.sqrt(2.0))
            data = np.concatenate([data * scale, data2 * scale], axis=1).astype(np.float32)
            data[~valid] = 0.0

    if config.smooth_px > 1:
        data = _smooth_2d_features(data, valid, sample.pixel_index, sample.image_shape, config.smooth_px)

    if config.l2_normalize and np.any(valid):
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        valid = valid & (norms[:, 0] > 1e-6)
        data[valid] /= norms[valid]
        data[~valid] = 0.0

    if config.pos_weight > 0:
        canon = canonical_coordinates(points) * float(config.pos_weight)
        canon[~valid] = 0.0
        data = np.concatenate([data, canon], axis=1).astype(np.float32)
    return data, valid


def extract_features(sample: Sample, config: FeatureConfig) -> FeatureResult:
    points = sample.points
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype != np.float32
            or not np.isfinite(points).all()):
        raise ValueError("Expected finite N×3 float32 points from preprocessing")
    if config.method == "xyz":
        if config.canonical_xyz:
            pts = canonical_coordinates(points)
        elif config.center_xyz:
            pts = (points - points.mean(axis=0, keepdims=True)).astype(np.float32)
        else:
            pts = points.copy()
        data, valid = pts, np.ones(len(points), dtype=bool)
    else:
        data, valid = _fpfh(sample, config)
    return FeatureResult(data, valid, config.feature_id, sample.sample_id, sample.preprocess_id)
