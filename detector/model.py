from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from features.descriptors import FeatureResult
from preprocessing.mvtec import Sample

VALID_SAMPLINGS = ("uniform-random-priority-v1", "greedy-coreset-v1")


def signature(sample: Sample, result: FeatureResult):
    features = result.features
    valid = result.feature_valid_mask
    if sample.sample_id != result.sample_id or sample.preprocess_id != result.preprocess_id:
        raise ValueError("Feature sample or preprocessing ID mismatch")
    if (features.ndim != 2 or features.shape[0] != len(sample.points)
            or features.dtype != np.float32 or valid.dtype != bool
            or valid.shape != (len(features),) or not np.isfinite(features[valid]).all()):
        raise ValueError("Invalid feature array or validity mask")
    return dict(category=sample.category, preprocess_id=sample.preprocess_id,
                feature_id=result.feature_id, dimension=features.shape[1])


def _greedy_coreset(pool: np.ndarray, capacity: int, seed: int) -> np.ndarray:
    """Deterministic greedy k-center coreset selection in feature space."""
    if len(pool) <= capacity:
        return pool.astype(np.float32, copy=True)
    rng = np.random.default_rng(seed)
    z = np.ascontiguousarray(pool, dtype=np.float32)
    z_norm2 = np.sum(z * z, axis=1)
    selected = np.empty(capacity, dtype=np.int64)
    idx = int(rng.integers(len(z)))
    selected[0] = idx
    min_d2 = z_norm2 + z_norm2[idx] - 2.0 * (z @ z[idx])
    min_d2[idx] = -1.0
    for i in range(1, capacity):
        idx = int(np.argmax(min_d2))
        selected[i] = idx
        d2 = z_norm2 + z_norm2[idx] - 2.0 * (z @ z[idx])
        np.minimum(min_d2, d2, out=min_d2)
        min_d2[idx] = -1.0
    return z[selected].copy()


def _aggregate_scores(valid_scores: np.ndarray, aggregation: str) -> float:
    if not len(valid_scores):
        return float("nan")
    if aggregation == "max-valid":
        return float(valid_scores.max())
    if aggregation == "mean-valid":
        return float(valid_scores.mean())
    if aggregation.startswith("p") and aggregation.endswith("-valid"):
        q = float(aggregation[1:-6])
        return float(np.percentile(valid_scores, q))
    if aggregation.startswith("top") and aggregation.endswith("-mean"):
        k_top = int(aggregation[3:-5])
        if k_top < 1:
            raise ValueError(f"Invalid top-K aggregation: {aggregation}")
        k_eff = min(k_top, len(valid_scores))
        part = np.partition(valid_scores, len(valid_scores) - k_eff)[-k_eff:]
        return float(part.mean())
    raise ValueError(f"Unsupported aggregation mode: {aggregation}")


class Detector:
    def __init__(self, bank, metadata, agg_margin_px: int = 0):
        if agg_margin_px < 0:
            raise ValueError("agg_margin_px must be nonnegative")
        if agg_margin_px:
            metadata = dict(metadata, agg_margin_px=agg_margin_px)
        self.agg_margin_px = metadata.get("agg_margin_px", 0)
        if self.agg_margin_px < 0:
            raise ValueError("agg_margin_px must be nonnegative")
        if (bank.dtype != np.float32 or bank.ndim != 2 or not len(bank)
                or bank.shape[1] != metadata["dimension"]):
            raise ValueError("Invalid model bank")
        self.bank = bank
        self.metadata = metadata
        self.k_neighbors = int(metadata.get("k_neighbors", 1))
        self.score_smooth_px = int(metadata.get("score_smooth_px", 0))
        self.aggregation = str(metadata.get("aggregation", "max-valid"))
        self.local_scale_norm = bool(metadata.get("local_scale_norm", False))
        self.inpaint_holes = bool(metadata.get("inpaint_holes", False))
        if self.k_neighbors < 1 or self.score_smooth_px < 0:
            raise ValueError("Invalid detector hyperparameters in metadata")
        _aggregate_scores(np.zeros(1, dtype=np.float32), self.aggregation)

        k_eff = min(self.k_neighbors, len(bank))
        self._nn = None
        self.tree = None
        if bank.shape[1] > 8 and len(bank) >= 256:
            try:
                from sklearn.neighbors import NearestNeighbors
                self._nn = NearestNeighbors(
                    n_neighbors=max(k_eff, 6 if self.local_scale_norm else k_eff),
                    algorithm="brute", metric="euclidean", n_jobs=4,
                ).fit(bank)
            except ImportError:
                self.tree = cKDTree(bank)
        else:
            self.tree = cKDTree(bank)

        self._bank_scale = None
        self._scale_floor = 1.0
        if self.local_scale_norm and len(bank) > 2:
            k_self = min(max(k_eff, 5) + 1, len(bank))
            if self._nn is not None:
                sd, _ = self._nn.kneighbors(bank, n_neighbors=k_self)
            else:
                sd, _ = self.tree.query(bank, k=k_self)
            self._bank_scale = sd[:, 1:].mean(axis=1).astype(np.float32)
            self._scale_floor = max(float(np.percentile(self._bank_scale, 50)), 1e-6)

        digest = sha256(json.dumps(metadata, sort_keys=True).encode())
        digest.update(bank.tobytes())
        self.model_id = digest.hexdigest()[:24]

    @classmethod
    def fit(
        cls,
        normal_frames,
        capacity: int = 20000,
        seed: int = 42,
        sampling: str = "uniform-random-priority-v1",
        k_neighbors: int = 1,
        score_smooth_px: int = 0,
        aggregation: str = "max-valid",
        local_scale_norm: bool = False,
        inpaint_holes: bool = False,
        pool_per_frame: int = 600,
        agg_margin_px: int = 0,
    ):
        """Stream pairs (Sample, FeatureResult) from train/good only."""
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if sampling not in VALID_SAMPLINGS:
            raise ValueError(f"Unsupported sampling mode: {sampling}")
        if k_neighbors < 1 or score_smooth_px < 0:
            raise ValueError("Invalid k_neighbors or score_smooth_px")
        if agg_margin_px < 0:
            raise ValueError("agg_margin_px must be nonnegative")
        _aggregate_scores(np.zeros(1, dtype=np.float32), aggregation)

        rng = np.random.default_rng(seed)
        config = None
        train_ids = []

        if sampling == "uniform-random-priority-v1":
            keys = np.empty(0)
            bank = None
            for sample, result in normal_frames:
                current = signature(sample, result)
                if config is None:
                    config = current
                if current != config:
                    raise ValueError("Mixed feature configurations in training set")
                train_ids.append(sample.sample_id)
                rows = result.features[result.feature_valid_mask]
                keys = np.concatenate((keys, rng.random(len(rows))))
                bank = rows if bank is None else np.concatenate((bank, rows))
                if len(keys) > capacity:
                    keep = np.argpartition(keys, capacity - 1)[:capacity]
                    keys, bank = keys[keep], bank[keep]
        else:
            pool_chunks = []
            for sample, result in normal_frames:
                current = signature(sample, result)
                if config is None:
                    config = current
                if current != config:
                    raise ValueError("Mixed feature configurations in training set")
                train_ids.append(sample.sample_id)
                rows = result.features[result.feature_valid_mask]
                if len(rows) > pool_per_frame > 0:
                    take = rng.choice(len(rows), pool_per_frame, replace=False)
                    rows = rows[take]
                if len(rows):
                    pool_chunks.append(rows)
            bank = _greedy_coreset(np.concatenate(pool_chunks, axis=0), capacity, seed) if pool_chunks else None

        if bank is None or not len(bank):
            raise ValueError("No valid normal training features")

        is_legacy = (
            sampling == "uniform-random-priority-v1"
            and k_neighbors == 1
            and score_smooth_px == 0
            and aggregation == "max-valid"
            and not local_scale_norm
            and not inpaint_holes and not agg_margin_px
        )
        if is_legacy:
            meta = dict(
                **config, capacity=capacity, seed=seed, train_ids=train_ids,
                sampling=sampling, distance="euclidean-1nn",
                aggregation=aggregation, invalid_fill="nan",
            )
        else:
            meta = dict(
                **config, capacity=capacity, seed=seed, train_ids=train_ids,
                sampling=sampling,
                distance=(
                    f"studentized-{k_neighbors}nn"
                    if local_scale_norm else f"euclidean-{k_neighbors}nn-mean"
                ),
                k_neighbors=k_neighbors,
                score_smooth_px=score_smooth_px,
                aggregation=aggregation,
                local_scale_norm=local_scale_norm,
                inpaint_holes=inpaint_holes,
                invalid_fill="nan",
            )
        return cls(bank, meta, agg_margin_px=agg_margin_px)

    def _query_distances(self, queries: np.ndarray, batch_size: int) -> np.ndarray:
        k_eff = min(self.k_neighbors, len(self.bank))
        if self._nn is not None:
            dists, ids = self._nn.kneighbors(queries, n_neighbors=k_eff)
            raw = dists.mean(axis=1).astype(np.float32)
            if self._bank_scale is not None:
                loc = np.maximum(self._bank_scale[ids].mean(axis=1), self._scale_floor)
                return (raw / loc).astype(np.float32)
            return raw

        out = np.empty(len(queries), dtype=np.float32)
        for offset in range(0, len(queries), batch_size):
            sl = slice(offset, offset + batch_size)
            d, ids = self.tree.query(queries[sl], k=k_eff)
            if k_eff == 1:
                raw = d.astype(np.float32)
                ids_2d = ids[:, None]
            else:
                raw = d.mean(axis=1).astype(np.float32)
                ids_2d = ids
            if self._bank_scale is not None:
                loc = np.maximum(self._bank_scale[ids_2d].mean(axis=1), self._scale_floor)
                out[sl] = (raw / loc).astype(np.float32)
            else:
                out[sl] = raw
        return out

    def predict(self, sample, result, batch_size=8192):
        start = perf_counter()
        config = signature(sample, result)
        if any(self.metadata[k] != v for k, v in config.items()):
            raise ValueError("Model and query feature configurations differ")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        pixels = sample.pixel_index
        if not np.array_equal(pixels, np.flatnonzero(sample.input_valid_mask)) or (
                sample.input_valid_mask.shape != sample.image_shape or len(pixels) != len(sample.points)):
            raise ValueError("Invalid point-to-pixel mapping")

        rows = np.flatnonzero(result.feature_valid_mask)
        scores = np.full(len(pixels), np.nan, dtype=np.float32)
        if len(rows):
            scores[rows] = self._query_distances(result.features[rows], batch_size)
            if self.score_smooth_px > 1:
                h, w = int(sample.image_shape[0]), int(sample.image_shape[1])
                smap = np.zeros(h * w, dtype=np.float32)
                wmap = np.zeros(h * w, dtype=np.float32)
                v_pix = pixels[rows]
                smap[v_pix] = scores[rows]
                wmap[v_pix] = 1.0
                smap_s = ndimage.uniform_filter(smap.reshape(h, w), size=self.score_smooth_px, mode="constant")
                wmap_s = ndimage.uniform_filter(wmap.reshape(h, w), size=self.score_smooth_px, mode="constant")
                scores[rows] = (smap_s.ravel()[v_pix] / np.maximum(wmap_s.ravel()[v_pix], 1e-8)).astype(np.float32)

        score_map = np.full(sample.image_shape, np.nan, dtype=np.float32)
        score_map.flat[pixels] = scores

        # Propagate rim anomaly scores into missing-depth interior voids inside the silhouette
        if self.inpaint_holes and len(rows):
            valid_2d = np.isfinite(score_map)
            filled = ndimage.binary_fill_holes(valid_2d)
            voids = filled & (~valid_2d)
            # Exclude sample.pixel_index positions where feature_valid_mask was False so
            # score_map.ravel()[sample.pixel_index] == point_scores always holds strictly.
            input_mask_2d = sample.input_valid_mask
            voids = voids & (~input_mask_2d)
            if np.any(voids):
                _, nearest_idx = ndimage.distance_transform_edt(~valid_2d, return_indices=True)
                score_map[voids] = score_map[nearest_idx[0][voids], nearest_idx[1][voids]]

        agg_rows = rows
        if self.agg_margin_px and len(rows):
            dist = ndimage.distance_transform_edt(sample.input_valid_mask)
            interior = rows[dist.ravel()[pixels[rows]] > self.agg_margin_px]
            if len(interior) >= 32:
                agg_rows = interior
        image_score = _aggregate_scores(scores[agg_rows], self.aggregation) if len(rows) else np.nan
        return dict(point_scores=scores, score_map=score_map,
                    image_score=image_score,
                    prediction_valid_mask=np.isfinite(score_map), model_id=self.model_id,
                    sample_id=sample.sample_id, timing={"predict_seconds": perf_counter() - start},
                    status="ok" if len(rows) else "no_valid_features")

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, bank=self.bank, metadata=json.dumps(self.metadata))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(saved["bank"], json.loads(saved["metadata"].item()))
