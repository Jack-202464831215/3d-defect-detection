"""Fixed-station pipeline tests on synthetic scenes (no camera, no CNN weights needed).

Run: python -m unittest detector.test_station
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from detector.station import StationConfig, StationModel
from preprocessing.station import Background, SegConfig, build_frame, segment_with_background

H = W = 200
FX = 1000.0          # 0.25 m / 1000 px -> 0.25 mm per pixel, same as the station canvas
Z_TABLE = 0.25
PART_H = 0.015
BG_RGB = np.array([40, 52, 84], np.uint8)
PART_RGB = np.array([232, 200, 44], np.uint8)


def rays():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.stack([(xx - W / 2) / FX, (yy - H / 2) / FX, np.ones_like(xx)], axis=2)


def part_mask(angle=0.0, shift=(0, 0), cut_teeth=False):
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (60, 80), (130, 120), 1, -1)            # body
    cv2.rectangle(m, (70, 74), (110, 126), 1, -1)            # hex flange
    for i, y in enumerate(range(82, 120, 6)):                # comb of teeth
        if cut_teeth and i in (2, 3, 4):
            continue
        cv2.rectangle(m, (131, y), (146, y + 3), 1, -1)
    rot = cv2.getRotationMatrix2D((100, 100), angle, 1.0)
    rot[:, 2] += shift
    return cv2.warpAffine(m, rot, (W, H), flags=cv2.INTER_NEAREST).astype(bool)


def scene(mask, rng, shadow=True):
    rgb = np.broadcast_to(BG_RGB, (H, W, 3)).astype(np.float32).copy()
    if shadow:  # darker table area next to the part: must NOT be segmented
        sh = np.roll(mask, (12, 10), axis=(0, 1)) & ~mask
        rgb[sh] *= 0.55
    rgb[mask] = PART_RGB
    rgb = np.clip(rgb + rng.normal(0, 2, rgb.shape), 0, 255).astype(np.uint8)
    z = np.full((H, W), Z_TABLE, np.float32)
    z[mask] -= PART_H
    z += rng.normal(0, 0.0003, z.shape).astype(np.float32)
    return rgb, rays() * z[..., None]


def background():
    rgb = np.broadcast_to(BG_RGB, (H, W, 3)).copy()
    xyz = rays() * np.float32(Z_TABLE)
    return Background("bg-test", rgb, xyz, xyz[..., 2].copy())


class SegmentationTest(unittest.TestCase):
    def test_background_difference_ignores_shadow(self):
        rng = np.random.default_rng(0)
        truth = part_mask(7, (4, -3))
        rgb, xyz = scene(truth, rng)
        mask, info = segment_with_background(rgb, xyz, background(), SegConfig(min_area_px=50))
        iou = (mask & truth).sum() / (mask | truth).sum()
        self.assertGreater(iou, 0.95, info)
        shadow = np.roll(truth, (12, 10), axis=(0, 1)) & ~truth
        self.assertLess((mask & shadow).sum(), 0.02 * shadow.sum())

    def test_frame_contract(self):
        rng = np.random.default_rng(1)
        rgb, xyz = scene(part_mask(), rng)
        xyz[90:93, 90:93] = 0  # depth hole inside the part: still a point, but not "measured"
        f = build_frame("s0", "toy", rgb, xyz, background(), SegConfig(min_area_px=50))
        s = f.sample
        self.assertEqual(len(s.points), len(s.pixel_index))
        np.testing.assert_array_equal(s.pixel_index, np.flatnonzero(s.input_valid_mask))
        self.assertTrue(np.isfinite(s.points).all())
        self.assertFalse(f.depth_valid[91, 91])
        self.assertTrue(np.isnan(f.height_m[91, 91]))
        self.assertAlmostEqual(f.spacing_m, 0.25e-3 * (Z_TABLE - PART_H) / 0.25, delta=2e-5)
        self.assertAlmostEqual(float(np.nanmedian(f.height_m[s.input_valid_mask])), PART_H, delta=0.001)
        with self.assertRaises(ValueError):
            build_frame("s1", "toy", rgb, xyz, None)  # no background and not legacy


class StationModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2)
        bg = background()
        cfg = SegConfig(min_area_px=50)

        def frame(i, **kw):
            m = part_mask(rng.uniform(-4, 4), rng.uniform(-6, 6, 2), **kw)
            rgb, xyz = scene(m, rng)
            return build_frame(f"f{i}", "toy", rgb, xyz, bg, cfg)

        cls.train = [frame(i) for i in range(12)]
        cls.val = [frame(100 + i) for i in range(6)]
        cls.good = [frame(200 + i) for i in range(4)]
        cls.bad = [frame(300 + i, cut_teeth=True) for i in range(3)]
        cls.model = StationModel.fit(cls.train, StationConfig(station="side", branches=("silhouette", "height")),
                                     log=lambda *_: None)
        cls.val_preds = cls.model.calibrate(cls.val)

    def test_missing_teeth_scores_higher_than_normals(self):
        good = [self.model.predict(f)["image_score"] for f in self.good]
        bad = [self.model.predict(f) for f in self.bad]
        self.assertGreater(min(p["image_score"] for p in bad), max(good) + 3.0)
        self.assertTrue(all(p["missing_mask"].any() for p in bad))

    def test_output_contract(self):
        f = self.good[0]
        p = self.model.predict(f)
        s = f.sample
        self.assertEqual(p["point_scores"].shape, (len(s.points),))
        self.assertEqual(p["score_map"].shape, s.image_shape)
        np.testing.assert_array_equal(p["prediction_valid_mask"], np.isfinite(p["score_map"]))
        np.testing.assert_array_equal(p["point_scores"], p["score_map"].ravel()[s.pixel_index])
        self.assertGreater(np.isfinite(p["point_scores"]).mean(), 0.95)
        self.assertFalse(np.isfinite(p["score_map"][~s.input_valid_mask]).any())
        self.assertEqual(p["status"], "ok")
        self.assertEqual(set(p["branch_scores"]), {"silhouette", "height"})

    def test_validation_standardisation(self):
        z = np.array([p["image_score"] for p in self.val_preds])
        self.assertLess(abs(np.mean([p["branch_scores"]["silhouette"] for p in self.val_preds])), 1e-6 + 0.5)
        self.assertTrue(np.isfinite(z).all())

    def test_save_load_roundtrip_and_version_check(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "station_model.npz"
            self.model.save(path)
            back = StationModel.load(path)
        self.assertEqual(back.model_id, self.model.model_id)
        a = self.model.predict(self.good[1])["image_score"]
        b = back.predict(self.good[1])["image_score"]
        self.assertAlmostEqual(a, b, places=5)
        from dataclasses import replace
        wrong = replace(self.good[1], sample=replace(self.good[1].sample, preprocess_id="other"))
        with self.assertRaises(ValueError):
            back.predict(wrong)


class CaptureGuardTest(unittest.TestCase):
    def test_rejects_overexposure_and_distance_drift(self):
        from scripts.capture_gemini2 import check_capture_quality

        ok = dict(touches_edge=False, valid_ratio=0.9, fg_points=20000, fg_ratio=0.15, median_z_mm=230.0,
                  fg_saturated=0.05, depth_valid_in_part=0.9)
        self.assertIsNone(check_capture_quality(ok, station_z_mm=232.0))
        self.assertIn("Over-exposed", check_capture_quality(dict(ok, fg_saturated=0.52)))
        self.assertIn("station", check_capture_quality(dict(ok, median_z_mm=280.0), station_z_mm=232.0))


if __name__ == "__main__":
    unittest.main()
