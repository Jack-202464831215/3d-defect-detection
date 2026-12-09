from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from detector.model import Detector
from features.descriptors import FeatureResult
from preprocessing.mvtec import Sample


def fixture(values, valid):
    points = np.zeros((3, 3), np.float32)
    pixels = np.array([1, 3, 5])
    mask = np.zeros((2, 3), bool)
    mask.flat[pixels] = True
    sample = Sample("demo", "toy", np.zeros((2, 3, 3), np.uint8), points, pixels,
                    mask.shape, mask, "toy-v1")
    data = np.asarray(values, dtype=np.float32).reshape(3, -1)
    return sample, FeatureResult(data, np.array(valid, dtype=bool), "toy", "demo", "toy-v1")


class DetectorTest(unittest.TestCase):
    def test_distance_scatter_and_reload(self):
        for dim in (3, 33):
            bank = np.zeros((3, dim))
            bank[:, 0] = [0, 4, 99]
            model = Detector.fit([fixture(bank, [True, True, False])])
            query = bank.copy()
            query[:, 0] = [1, 100, 9]
            sample, features = fixture(query, [True, False, True])
            with TemporaryDirectory() as d:
                path = Path(d) / "model.npz"
                model.save(path)
                restored = Detector.load(path)
                self.assertEqual(model.model_id, restored.model_id)
                pred = restored.predict(sample, features, batch_size=1)
            np.testing.assert_equal(pred["point_scores"], [1, np.nan, 5])
            np.testing.assert_equal(pred["score_map"], [[np.nan, 1, np.nan], [np.nan, np.nan, 5]])
            np.testing.assert_equal(pred["prediction_valid_mask"], [[False, True, False], [False, False, True]])
            self.assertEqual(pred["image_score"], 5)
            with self.assertRaises(ValueError):
                model.predict(sample, replace(features, feature_id="other"))
            empty = model.predict(sample, replace(features, feature_valid_mask=np.zeros(3, bool)))
            self.assertEqual(empty["status"], "no_valid_features")
            self.assertFalse(empty["prediction_valid_mask"].any())

    def test_margin_only_affects_image_score(self):
        frame = fixture([0, 0, 0], [True] * 3)
        mask = np.zeros((14, 14), bool)
        mask[1:-1, 1:-1] = True
        pixels = np.flatnonzero(mask)
        sample = replace(frame[0], points=np.zeros((len(pixels), 3), np.float32),
                         pixel_index=pixels, image_shape=mask.shape, input_valid_mask=mask)
        values = np.ones(mask.shape, np.float32)
        values[1] = 100
        features = replace(frame[1], features=values.ravel()[pixels, None],
                           feature_valid_mask=np.ones(len(pixels), bool))
        model = Detector.fit([frame], agg_margin_px=2, aggregation="top32-mean")
        with TemporaryDirectory() as d:
            path = Path(d) / "margin.npz"
            model.save(path)
            restored = Detector.load(path)
            self.assertEqual(restored.model_id, model.model_id)
            pred = restored.predict(sample, features)
        self.assertEqual(pred["image_score"], 1)
        np.testing.assert_equal(pred["point_scores"], values.ravel()[pixels])
        np.testing.assert_equal(pred["score_map"].ravel()[pixels], pred["point_scores"])
        with self.assertRaises(ValueError):
            Detector.fit([frame], agg_margin_px=-1)

    def test_fusion_roundtrip(self):
        from detector.multimodal import MultimodalDetector, validation_stats
        from app.contracts import Prediction
        from app.pipeline import as_sample
        sample, feat = fixture([0, 1, 2], [True]*3)
        branch = Detector.fit([(sample, feat)])
        query = replace(feat, features=feat.features + 1)
        pred = branch.predict(sample, query)
        stats = validation_stats([pred])
        fusion = MultimodalDetector(branch, branch, {"geometry": stats, "rgb": stats})
        bundle = replace(query, features=np.concatenate([query.features]*2,axis=1),
                         feature_id="toy+toy")
        with TemporaryDirectory() as d:
            path = Path(d)/"fusion.npz"
            fusion.save(path)
            restored = MultimodalDetector.load(path)
            self.assertEqual(restored.model_id, fusion.model_id)
            result = Prediction(**restored.predict(sample,bundle))
            result.validate(as_sample(sample))
            np.testing.assert_equal(result.score_map.ravel()[sample.pixel_index],result.point_scores)
            np.testing.assert_equal(result.score_map, fusion.predict(sample,bundle)["score_map"])

    def test_compression(self):
        frames = [fixture([k, k + 1, k + 2], [True, True, True]) for k in range(5)]
        first = Detector.fit(frames, capacity=4)
        self.assertEqual(len(first.bank), 4)
        np.testing.assert_equal(first.bank, Detector.fit(frames, capacity=4).bank)

    def test_coreset_knn_smoothing_and_topk(self):
        for dim in (3, 33, 66):
            frames = [fixture(np.full((3, dim), float(k)), [True, True, True]) for k in range(6)]
            model = Detector.fit(
                frames, capacity=4, seed=7,
                sampling="greedy-coreset-v1",
                k_neighbors=2, score_smooth_px=3, aggregation="top2-mean",
            )
            self.assertEqual(model.bank.shape, (4, dim))
            sample, features = frames[-1]
            with TemporaryDirectory() as d:
                path = Path(d) / "v2.npz"
                model.save(path)
                restored = Detector.load(path)
                self.assertEqual(model.model_id, restored.model_id)
                pred = restored.predict(sample, features)
            self.assertEqual(pred["status"], "ok")
            self.assertTrue(np.isfinite(pred["image_score"]))
            np.testing.assert_equal(pred["score_map"].ravel()[sample.pixel_index], pred["point_scores"])


if __name__ == "__main__":
    unittest.main()
