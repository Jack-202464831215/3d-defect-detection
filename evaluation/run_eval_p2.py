"""Four predeclared P2 comparisons, with normal-only fitting and calibration."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from detector.model import Detector
from detector.multimodal import MultimodalDetector, validation_stats
from evaluation.metrics import compute_image_metrics, compute_pixel_metrics
from evaluation.threshold import calibrate_thresholds, evaluate_threshold_decisions
from features.cache import cached_features
from features.rgb_backbone import RGBConfig, backbone
from modules.b import make_config, pilot_config
from preprocessing.mvtec import discover_scans, load_sample
from preprocessing.annotations import load_test_ground_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="cable_gland")
    args = parser.parse_args()
    started = perf_counter()
    refs, issues = discover_scans(Path("data/raw"), args.category)
    if issues:
        raise ValueError(issues)
    train = [r for r in refs if r.split == "train" and r.group == "good"]
    val = [r for r in refs if r.split == "validation" and r.group == "good"]
    test = [r for r in refs if r.split == "test"]
    cache = Path("outputs/ab/cache")
    models = Path("models")
    rgb_cfg = RGBConfig()
    geo_cfg = make_config(**pilot_config("fpfh", version="v2"))

    def train_pairs(cfg):
        for r in train:
            s = load_sample(r, "m")
            yield s, cached_features(s, cfg, cache)[0]

    fit = dict(
        sampling="greedy-coreset-v1",
        k_neighbors=5,
        local_scale_norm=True,
        inpaint_holes=True,
        aggregation="top64-mean",
        agg_margin_px=2,
    )
    geo = Detector.fit(train_pairs(geo_cfg), capacity=25000, score_smooth_px=3, **fit)
    geo.save(models / "fpfh_v2_model.npz")
    print("Geometry bank ready", flush=True)
    rgb = Detector.fit(
        train_pairs(rgb_cfg),
        capacity=8000,
        pool_per_frame=400,
        score_smooth_px=5,
        **fit,
    )
    rgb.save(models / "rgb_v2_model.npz")
    print("RGB bank ready", flush=True)

    def branches(ref):
        t = perf_counter()
        s = load_sample(ref, "m")
        loaded = perf_counter()
        g = geo.predict(s, cached_features(s, geo_cfg, cache)[0])
        middle = perf_counter()
        b = rgb.predict(s, cached_features(s, rgb_cfg, cache)[0])
        end = perf_counter()
        return s, g, b, [middle - t, (loaded - t) + (end - middle), end - t]

    validation = [branches(r)[:3] for r in val]
    stats = {
        key: validation_stats([v[i] for v in validation])
        for key, i in (("geometry", 1), ("rgb", 2))
    }
    mean = MultimodalDetector(geo, rgb, stats, "mean")
    maximum = MultimodalDetector(geo, rgb, stats, "max")
    maximum.save(models / "rgbd_v2_model.npz")

    def outputs(s, g, b):
        return [g, b, mean.fuse(s, g, b), maximum.fuse(s, g, b)]

    vals = [outputs(*v) for v in validation]
    methods = ["FPFH-v2.1", "RGB-2B", "RGBD-2B-Mean", "RGBD-2B-Max"]
    thresholds = []
    for i, (model, filename) in enumerate(
        zip([geo, rgb, mean, maximum], ["fpfh", "rgb", None, "rgbd"])
    ):
        thr = calibrate_thresholds([v[i] for v in vals], model.model_id, args.category)
        thresholds.append(thr)
        if filename:
            (models / f"thresholds_{filename}_v2.json").write_text(
                json.dumps(thr, indent=2) + "\n"
            )
    del validation, vals
    maps = [[] for _ in methods]
    scores = [[] for _ in methods]
    masks, truth, counts, times = [], [], [], []
    for ref in test:
        s, g, b, ms = branches(ref)
        t = perf_counter()
        preds = outputs(s, g, b)
        fusion = (perf_counter() - t) / 2
        times.append(ms[:2] + [ms[2] + fusion] * 2)
        for i, p in enumerate(preds):
            maps[i].append(p["score_map"])
            scores[i].append(p["image_score"])
        gt = load_test_ground_truth(ref, s.image_shape)
        truth.append(gt)
        masks.append(load_sample(ref, "m", jump_thresh_m=0).input_valid_mask | gt)
        counts.append(len(s.points))
    groups = np.array([r.group for r in test])
    y = groups != "good"
    results = {}
    for i, name in enumerate(methods):
        sc = np.array(scores[i])
        thr = thresholds[i]["image_threshold"]
        defects = {}
        for group in sorted(set(groups) - {"good"}):
            sel = (groups == group) | ~y
            defects[group] = dict(
                auroc=compute_image_metrics(y[sel], sc[sel])["i_auroc"],
                hits=int(np.sum((groups == group) & (sc > thr))),
                n=int(np.sum(groups == group)),
            )
        results[name] = dict(
            image=compute_image_metrics(y, sc, np.array(counts)),
            pixel=compute_pixel_metrics(maps[i], truth, eval_masks=masks),
            threshold=thresholds[i],
            decisions=evaluate_threshold_decisions(y, sc, thr),
            per_defect=defects,
            mean_ms=float(np.mean(times, axis=0)[i] * 1000),
        )
    report = dict(
        category=args.category,
        device=str(next(backbone()[0].parameters()).device),
        seconds=perf_counter() - started,
        main="RGBD-2B-Max",
        results=results,
    )
    Path("docs/results/formal_eval_p2.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
