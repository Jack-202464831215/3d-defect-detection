from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from features.descriptors import FeatureResult
from preprocessing.mvtec import Sample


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


class Detector:
    def __init__(self, bank, metadata):
        if (bank.dtype != np.float32 or bank.ndim != 2 or not len(bank)
                or bank.shape[1] != metadata["dimension"]):
            raise ValueError("Invalid model bank")
        self.bank = bank
        self.metadata = metadata
        self.tree = cKDTree(bank)
        digest = sha256(json.dumps(metadata, sort_keys=True).encode())
        digest.update(bank.tobytes())
        self.model_id = digest.hexdigest()[:24]

    @classmethod
    def fit(cls, normal_frames, capacity=20000, seed=42):
        """Stream pairs (Sample, FeatureResult) from train/good only."""
        if capacity < 1:
            raise ValueError("capacity must be positive")
        rng = np.random.default_rng(seed)
        keys = np.empty(0)
        bank = None
        config = None
        train_ids = []
        for sample, result in normal_frames:
            current = signature(sample, result)
            if config is None:
                config = current
            if current != config:
                raise ValueError("Mixed feature configurations in training set")
            train_ids.append(sample.sample_id)
            rows = result.features[result.feature_valid_mask]
            # Keeping the smallest independent random keys samples uniformly
            # across all valid training points, even when frame sizes differ.
            keys = np.concatenate((keys, rng.random(len(rows))))
            bank = rows if bank is None else np.concatenate((bank, rows))
            if len(keys) > capacity:
                keep = np.argpartition(keys, capacity - 1)[:capacity]
                keys, bank = keys[keep], bank[keep]
        if bank is None or not len(bank):
            raise ValueError("No valid normal training features")
        return cls(bank, dict(**config, capacity=capacity, seed=seed, train_ids=train_ids,
                              sampling="uniform-random-priority-v1", distance="euclidean-1nn",
                              aggregation="max-valid", invalid_fill="nan"))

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
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            scores[batch] = self.tree.query(result.features[batch], k=1)[0]
        score_map = np.full(sample.image_shape, np.nan, dtype=np.float32)
        score_map.flat[pixels] = scores
        return dict(point_scores=scores, score_map=score_map,
                    image_score=float(scores[rows].max()) if len(rows) else np.nan,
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
