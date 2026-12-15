"""Frozen branch detectors with normal-validation score calibration."""

from hashlib import sha256
import json
import numpy as np
from detector.model import Detector
from features.descriptors import FeatureResult


def validation_stats(predictions):
    stats = {}
    for key in ("point_scores", "image_score"):
        values = np.concatenate([np.atleast_1d(p[key]) for p in predictions])
        values = values[np.isfinite(values)].astype(np.float64)
        if not values.size:
            raise ValueError("No finite validation scores")
        stats[key] = [float(values.mean()), float(values.std())]
    return stats


class MultimodalDetector:
    def __init__(self, geometry, rgb, stats, mode="max"):
        if mode not in ("mean", "max"):
            raise ValueError("Unknown fusion mode")
        for key in ("preprocess_id", "category"):
            if geometry.metadata[key] != rgb.metadata[key]:
                raise ValueError(f"Incompatible branch {key}")
        self.geometry, self.rgb = geometry, rgb
        self.stats, self.mode = stats, mode
        self.metadata = dict(preprocess_id=geometry.metadata["preprocess_id"])
        identity = [geometry.model_id, rgb.model_id, stats, mode, "mean-pixels-v1"]
        self.model_id = sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:24]

    def fuse(self, sample, a, b):
        def standardized(branch, pred, key):
            mu, std = self.stats[branch][
                "image_score" if key == "image_score" else "point_scores"
            ]
            return (pred[key] - mu) / max(std, 1e-6)

        heat = (
            standardized("geometry", a, "score_map")
            + standardized("rgb", b, "score_map")
        ) * 0.5
        x, y = (
            standardized("geometry", a, "image_score"),
            standardized("rgb", b, "image_score"),
        )
        return dict(
            sample_id=sample.sample_id,
            model_id=self.model_id,
            point_scores=heat.ravel()[sample.pixel_index],
            score_map=heat,
            prediction_valid_mask=np.isfinite(heat),
            timing={},
            image_score=float(max(x, y) if self.mode == "max" else (x + y) * 0.5),
            status="ok" if a["status"] == b["status"] == "ok" else "no_valid_features",
        )

    def predict(self, sample, bundle):
        g, r = self.geometry.metadata, self.rgb.metadata
        if bundle.feature_id != g["feature_id"] + "+" + r["feature_id"]:
            raise ValueError("RGBD feature identity mismatch")
        cut = g["dimension"]

        def part(data, valid, fid):
            return FeatureResult(
                data, valid, fid, bundle.sample_id, bundle.preprocess_id
            )

        a = self.geometry.predict(
            sample,
            part(bundle.features[:, :cut], bundle.feature_valid_mask, g["feature_id"]),
        )
        b = self.rgb.predict(
            sample,
            part(
                bundle.features[:, cut:],
                np.ones(len(bundle.features), bool),
                r["feature_id"],
            ),
        )
        return self.fuse(sample, a, b)

    def save(self, path):
        np.savez_compressed(
            path,
            geometry=self.geometry.bank,
            rgb=self.rgb.bank,
            meta=json.dumps(
                [self.geometry.metadata, self.rgb.metadata, self.stats, self.mode]
            ),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            g, r, stats, mode = json.loads(data["meta"].item())
            return cls(
                Detector(data["geometry"], g), Detector(data["rgb"], r), stats, mode
            )
