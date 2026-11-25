from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from preprocessing.mvtec import Sample
from .descriptors import FeatureConfig, FeatureResult, extract_features


def cached_features(sample: Sample, config: FeatureConfig,
                    cache_dir: Path) -> tuple[FeatureResult, bool]:
    """Cache only features, not anomaly scores or ground truth."""
    identity = (sample.sample_id, sample.preprocess_id, config.feature_id)
    # Sample IDs are stable across extractions; content also protects against
    # stale results when a raw scan is replaced without changing its filename.
    key = sha256(repr(identity).encode())
    key.update(np.ascontiguousarray(sample.points).tobytes())
    cache_path = cache_dir / f"{key.hexdigest()}.npz"
    try:
        with np.load(cache_path, allow_pickle=False) as saved:
            data, mask = saved["features"], saved["feature_valid_mask"]
            dim = 3 if config.method == "xyz" else 33
            if (data.shape == (len(sample.points), dim) and data.dtype == np.float32 and
                mask.shape == (len(sample.points),) and mask.dtype == bool and
                np.isfinite(data).all()):
                return FeatureResult(data, mask, identity[2], identity[0], identity[1]), True
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass  # Missing or damaged entries are recomputed.

    result = extract_features(sample, config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as pending:
        temp_path = Path(pending.name)
    try:
        np.savez_compressed(temp_path, features=result.features,
                            feature_valid_mask=result.feature_valid_mask)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return result, False
