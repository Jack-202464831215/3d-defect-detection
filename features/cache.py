from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from preprocessing.mvtec import Sample
from .rgb_backbone import RGBConfig, extract_rgb
from .descriptors import FeatureConfig, FeatureResult, extract_features


def cached_features(sample: Sample, config: FeatureConfig | RGBConfig,
                    cache_dir: Path) -> tuple[FeatureResult, bool]:
    """Cache only features, not anomaly scores or ground truth."""
    identity = (sample.sample_id, sample.preprocess_id, config.feature_id)
    # Sample IDs are stable across extractions; content also protects against
    # stale results when a raw scan is replaced without changing its filename.
    key = sha256(repr(identity).encode())
    key.update(np.ascontiguousarray(sample.points).tobytes())
    if config.method == "rgb":
        key.update(np.ascontiguousarray(sample.rgb))
        key.update(np.ascontiguousarray(sample.input_valid_mask))
    cache_path = cache_dir / f"{key.hexdigest()}.npz"
    try:
        with np.load(cache_path, allow_pickle=False) as saved:
            data, mask = saved["features"], saved["feature_valid_mask"]
            dim = config.dimension
            if (data.shape == (len(sample.points), dim) and data.dtype == np.float32 and
                mask.shape == (len(sample.points),) and mask.dtype == bool and
                np.isfinite(data).all()):
                return FeatureResult(data, mask, identity[2], identity[0], identity[1]), True
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass  # Missing or damaged entries are recomputed.

    if config.method == "rgb":
        result = extract_rgb(sample)
    else:
        result = extract_features(sample, config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as pending:
        temp_path = Path(pending.name)
    try:
        save = np.savez if config.method == "rgb" else np.savez_compressed
        save(temp_path, features=result.features,
                            feature_valid_mask=result.feature_valid_mask)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return result, False
