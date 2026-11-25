"""Build a cable_gland bank and score the 23 normal validation scans."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector.model import Detector
from features.cache import cached_features
from features.descriptors import FeatureConfig, extract_features
from preprocessing.mvtec import discover_scans, load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("xyz", "fpfh"), required=True)
    args = parser.parse_args()
    if args.method == "fpfh":
        pilot = Path("outputs/ab/reports/cable_gland_pilot.json")
        config = FeatureConfig(**json.loads(pilot.read_text())["trials"][1]["config"])
    else:
        config = FeatureConfig("xyz")
    refs, issues = discover_scans(Path("data/raw"), "cable_gland")
    if issues:
        raise ValueError("\n".join(issues))
    train = [r for r in refs if r.split == "train" and r.group == "good"]
    validation = [r for r in refs if r.split == "validation" and r.group == "good"]
    if (len(train), len(validation)) != (223, 23):
        raise ValueError("Expected all 223 training and 23 validation frames")
    cache = Path("outputs/ab/cache")
    if args.method == "fpfh":
        first = load_sample(train[0], "m")
        result, _ = cached_features(first, config, cache)
        repeat, hit = cached_features(first, config, cache)
        if not hit or not result.feature_valid_mask.any():
            raise ValueError("First frame failed FPFH/cache check")
        np.testing.assert_array_equal(result.features, repeat.features)
        np.testing.assert_array_equal(result.feature_valid_mask, repeat.feature_valid_mask)
        print("First-frame FPFH and cache verified:", result.features.shape, flush=True)

    def pair(ref):
        sample = load_sample(ref, "m")
        if args.method == "xyz":
            result = extract_features(sample, config)
        else:
            result, _ = cached_features(sample, config, cache)
        return sample, result

    start = perf_counter()
    detector = Detector.fit(map(pair, train), capacity=20000, seed=42)
    fit_seconds = perf_counter() - start
    out = Path("outputs/c") / (args.method + "_full")
    detector.save(out / "model.npz")
    restored = Detector.load(out / "model.npz")
    if restored.model_id != detector.model_id:
        raise ValueError("Restored model ID differs")
    rows = []
    for ref in validation:
        sample, features = pair(ref)
        pred = restored.predict(sample, features)
        if pred["status"] != "ok":
            raise ValueError(f"No valid prediction for {sample.sample_id}")
        np.testing.assert_equal(pred["score_map"].ravel()[sample.pixel_index], pred["point_scores"])
        rows.append(dict(sample_id=sample.sample_id, image_score=pred["image_score"],
                         valid_points=int(pred["prediction_valid_mask"].sum()), **pred["timing"]))
    report = dict(model_id=restored.model_id, feature_id=config.feature_id,
                  train_frames=len(train), bank_size=len(restored.bank),
                  fit_seconds=fit_seconds, validation=rows)
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out, "fit_seconds", fit_seconds, "validation frames", len(rows))


if __name__ == "__main__":
    main()
