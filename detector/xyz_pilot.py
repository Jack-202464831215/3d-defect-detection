"""Run from project root with python -m detector.xyz_pilot."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from detector.model import Detector
from features.descriptors import FeatureConfig, extract_features
from preprocessing.mvtec import discover_scans, load_sample


def frame(ref):
    sample = load_sample(ref, "m")
    return sample, extract_features(sample, FeatureConfig("xyz"))


def main():
    scans, issues = discover_scans(Path("data/raw"), "cable_gland")
    if issues:
        raise ValueError("\n".join(issues))
    train = [ref for ref in scans if ref.split == "train" and ref.group == "good"][:5]
    val = next(ref for ref in scans if ref.split == "validation" and ref.group == "good")
    out = Path("outputs/c/xyz_pilot")
    start = perf_counter()
    detector = Detector.fit(frame(ref) for ref in train)
    fit_seconds = perf_counter() - start
    detector.save(out / "model.npz")
    sample, result = frame(val)
    prediction = Detector.load(out / "model.npz").predict(sample, result)
    original = detector.predict(sample, result)
    for key in ("score_map", "point_scores", "image_score", "prediction_valid_mask", "model_id"):
        np.testing.assert_equal(prediction[key], original[key])
    np.testing.assert_equal(prediction["score_map"].ravel()[sample.pixel_index], prediction["point_scores"])
    np.savez_compressed(out / "prediction.npz", **{**prediction, "timing": json.dumps(prediction["timing"])})
    # Fixed preview scale for XYZ: black = missing, blue = 0 m, red = 0.005 m or above.
    valid = prediction["prediction_valid_mask"]
    level = np.clip(prediction["score_map"][valid] / 0.005, 0, 1)
    rgb = np.zeros((*sample.image_shape, 3), dtype=np.uint8)
    rgb[valid, 0] = np.rint(255 * level)
    rgb[valid, 2] = np.rint(255 * (1 - level))
    Image.fromarray(rgb).save(out / "heatmap.png")
    info = dict(train_frames=[str(r.xyz_path) for r in train], validation=str(val.xyz_path),
                bank_size=len(detector.bank), valid_points=int(valid.sum()), shape=sample.image_shape,
                image_score_m=prediction["image_score"], fit_seconds=fit_seconds,
                **prediction["timing"], model_id=detector.model_id)
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
