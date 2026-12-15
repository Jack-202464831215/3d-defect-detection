"""Build a normal feature bank and score normal validation scans."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector.model import Detector
from features.cache import cached_features
from features.descriptors import FeatureConfig, extract_features
from features.pilot import run_pilot
from preprocessing.mvtec import discover_scans, load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--category", default="cable_gland")
    parser.add_argument("--method", choices=("xyz", "fpfh"), required=True)
    parser.add_argument("--version", choices=("v2", "v1"), default="v2")
    parser.add_argument("--trial-index", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/ab/cache"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    foreground = args.version == "v2"
    refs, issues = discover_scans(args.root, args.category)
    if issues:
        raise ValueError("\n".join(issues))
    train = [r for r in refs if r.split == "train" and r.group == "good"]
    validation = [r for r in refs if r.split == "validation" and r.group == "good"]
    if not train or not validation:
        raise ValueError("Missing normal training or validation frames")

    if args.method == "fpfh":
        pilot_path = Path("models") / ("fpfh_v2_pilot.json" if foreground else "fpfh_pilot.json")
        if not pilot_path.exists():
            pilot_report = run_pilot(refs, "m", limit=3, foreground=foreground)
            pilot_path.parent.mkdir(parents=True, exist_ok=True)
            pilot_path.write_text(json.dumps(pilot_report, indent=2) + "\n", encoding="utf-8")
        pilot_data = json.loads(pilot_path.read_text(encoding="utf-8"))
        cfg_dict = dict(pilot_data["trials"][args.trial_index]["config"])
        if "viewpoint_m" in cfg_dict and isinstance(cfg_dict["viewpoint_m"], list):
            cfg_dict["viewpoint_m"] = tuple(cfg_dict["viewpoint_m"])
        config = FeatureConfig(**cfg_dict)
    else:
        config = FeatureConfig("xyz", canonical_xyz=foreground)

    def pair(ref):
        sample = load_sample(ref, "m", foreground=foreground)
        if args.method == "xyz":
            result = extract_features(sample, config)
        else:
            result, _ = cached_features(sample, config, args.cache_dir)
        return sample, result

    start = perf_counter()
    if foreground:
        detector = Detector.fit(
            map(pair, train),
            capacity=args.capacity,
            seed=args.seed,
            sampling="greedy-coreset-v1",
            k_neighbors=5,
            score_smooth_px=3,
            aggregation="top64-mean", agg_margin_px=2,
            local_scale_norm=True,
            inpaint_holes=True,
        )
    else:
        detector = Detector.fit(map(pair, train), capacity=args.capacity, seed=args.seed)
    fit_seconds = perf_counter() - start

    model_path = args.out or (Path("models") / f"{args.method}_{args.version}_model.npz")
    detector.save(model_path)
    restored = Detector.load(model_path)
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

    val_scores = [r["image_score"] for r in rows]
    report = dict(
        category=args.category,
        version=args.version,
        model_id=restored.model_id,
        preprocess_id=restored.metadata["preprocess_id"],
        feature_id=config.feature_id,
        dimension=config.dimension,
        train_frames=len(train),
        bank_size=len(restored.bank),
        fit_seconds=fit_seconds,
        validation_summary=dict(
            mean=float(np.mean(val_scores)),
            std=float(np.std(val_scores)),
            min=float(np.min(val_scores)),
            max=float(np.max(val_scores)),
            p95=float(np.percentile(val_scores, 95)),
        ),
        validation=rows,
    )
    val_path = model_path.with_name(model_path.stem.replace("_model", "") + "_validation.json")
    val_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {model_path} ({detector.model_id}) | fit={fit_seconds:.1f}s | val={val_path}")


if __name__ == "__main__":
    main()
