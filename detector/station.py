"""Fixed-station anomaly detector (Module C, v4 — plan A).

Every frame is first brought into a canonical, metric canvas (fixed mm/px, part centred,
in-plane rotation found by registration). The physical station removes the remaining pose
freedom, so three simple, explainable branches become reliable:

  rgb        PatchCore-style nearest-neighbour distance of WRN50 cells to a bank built from
             train/good canvases (local appearance: holes, scratches, deformed teeth).
  silhouette per-pixel occupancy probability p(x) learned from aligned train/good masks;
             score = -log p where material is present, -log(1-p) where it is missing
             (catches *missing* structure — cut teeth, hex notches — that patch-NN cannot).
  height     per-pixel mean/std of measured height above the empty station; |z| map
             (coarse geometry only: the depth sensor cannot resolve 1 mm teeth).

Each branch is standardised with validation/good statistics (no test data), fused by max.
Output follows the C->D/E contract: point_scores aligned with sample.pixel_index, score_map
on the original image grid, image_score, prediction_valid_mask, model_id, timing, status.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import cv2
import numpy as np
from scipy import ndimage

from features.rgb_backbone import GRID_FEATURE_ID, GRID_STRIDE, rgb_feature_grid
from preprocessing.station import StationFrame

BRANCHES = ("rgb", "silhouette", "height")


@dataclass(frozen=True)
class StationConfig:
    station: str = "side"            # side | top | free
    work_spacing_m: float = 0.00025  # canvas resolution (~native RGB at 22-25 cm)
    canvas_px: int = 0               # 0 = derive from training extents
    coarse_factor: int = 4
    top_step_deg: float = 4.0        # top/free: full 360 deg search
    side_span_deg: float = 14.0      # side: +-span around the PCA axis (and +180 deg)
    side_step_deg: float = 2.0
    fine_span_deg: float = 3.0
    fine_step_deg: float = 0.75
    max_shift_mm: float = 10.0
    align_iterations: int = 2
    occ_blur_px: float = 1.0
    occ_clip: float = 0.01
    sil_smooth_px: int = 5
    h_sigma_floor_m: float = 0.0008
    h_min_count_frac: float = 0.6
    h_smooth_px: int = 5
    rgb_capacity: int = 60000
    rgb_min_cover: float = 0.3
    rgb_sigma_px: float = 4.0
    topk: int = 48
    branches: tuple[str, ...] = BRANCHES

    def __post_init__(self):
        if self.station not in ("side", "top", "free"):
            raise ValueError(f"Unknown station: {self.station}")
        if not set(self.branches) <= set(BRANCHES) or not self.branches:
            raise ValueError(f"branches must be a non-empty subset of {BRANCHES}")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _centroid(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()], dtype=np.float64)


def _pca_angle_deg(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    c = np.cov(np.stack([xs, ys]).astype(np.float64))
    w, v = np.linalg.eigh(c)
    vx, vy = v[:, 1]
    return math.degrees(math.atan2(vy, vx))


def _affine(scale: float, angle_deg: float, flip: bool, src_c, dst_c, shift=(0.0, 0.0)) -> np.ndarray:
    """2x3 forward map src(x, y) -> canvas: R(angle) @ diag(1, +-1) @ (p - src_c) * scale + dst_c + shift."""
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    lin = scale * rot @ np.diag([1.0, -1.0 if flip else 1.0])
    t = np.asarray(dst_c, float) + np.asarray(shift, float) - lin @ np.asarray(src_c, float)
    return np.hstack([lin, t[:, None]]).astype(np.float64)


def _warp(img: np.ndarray, m: np.ndarray, size: int, interp=cv2.INTER_LINEAR) -> np.ndarray:
    return cv2.warpAffine(img, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _warp_nan(values: np.ndarray, m: np.ndarray, size: int) -> np.ndarray:
    ok = np.isfinite(values)
    v = _warp(np.where(ok, values, 0).astype(np.float32), m, size)
    w = _warp(ok.astype(np.float32), m, size)
    out = np.full(v.shape, np.nan, np.float32)
    good = w > 0.5
    out[good] = v[good] / w[good]
    return out


def _box_nan(values: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return values
    ok = np.isfinite(values)
    s = ndimage.uniform_filter(np.where(ok, values, 0).astype(np.float32), size, mode="constant")
    w = ndimage.uniform_filter(ok.astype(np.float32), size, mode="constant")
    out = np.where(ok, s / np.maximum(w, 1e-6), np.nan)
    return out.astype(np.float32)


def _topk_mean(values: np.ndarray, k: int) -> float:
    v = values[np.isfinite(values)]
    if not len(v):
        return float("nan")
    k = min(k, len(v))
    return float(np.partition(v, len(v) - k)[-k:].mean())


def _shift_window(n: int, max_shift: int) -> np.ndarray:
    d = np.arange(n)
    d = np.where(d > n // 2, d - n, d)
    return np.abs(d) <= max_shift


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class StationModel:
    def __init__(self, arrays: dict[str, np.ndarray], metadata: dict):
        self.meta = metadata
        self.cfg = StationConfig(**{**metadata["config"], "branches": tuple(metadata["config"]["branches"])})
        self.canvas = int(metadata["canvas_px"])
        self.occ = arrays["occ"].astype(np.float32)
        self.h_mu = arrays["h_mu"].astype(np.float32)
        self.h_sig = arrays["h_sig"].astype(np.float32)
        self.h_cnt = arrays["h_cnt"].astype(np.float32)
        self.bank = arrays["bank"].astype(np.float32)
        self._prepare()
        digest = sha256(json.dumps(metadata, sort_keys=True).encode())
        for key in ("occ", "h_mu", "h_sig", "h_cnt", "bank"):
            digest.update(np.ascontiguousarray(arrays[key]).tobytes())
        self.model_id = digest.hexdigest()[:24]

    # -- derived quantities ---------------------------------------------------
    def _prepare(self) -> None:
        clip = self.cfg.occ_clip
        p = np.clip(self.occ, clip, 1.0 - clip)
        self._nlp1 = (-np.log(p)).astype(np.float32)          # cost of material where p small
        self._nlp0 = (-np.log(1.0 - p)).astype(np.float32)    # cost of no material where p large
        self._logit = np.log(p / (1.0 - p)).astype(np.float32)
        f = self.cfg.coarse_factor
        self._logit_coarse = cv2.resize(self._logit, (self.canvas // f, self.canvas // f), interpolation=cv2.INTER_AREA)
        self._bank_sq = (self.bank ** 2).sum(axis=1) if len(self.bank) else np.zeros(0, np.float32)

    # -- registration -----------------------------------------------------------
    @staticmethod
    def _angles(cfg: StationConfig, mask: np.ndarray) -> tuple[list[float], list[bool]]:
        if cfg.station == "side":
            base = -_pca_angle_deg(mask)
            offs = np.arange(-cfg.side_span_deg, cfg.side_span_deg + 1e-6, cfg.side_step_deg)
            return [base + o + b for b in (0.0, 180.0) for o in offs], [False, True]
        angles = list(np.arange(0.0, 360.0, cfg.top_step_deg))
        return angles, ([False] if cfg.station == "top" else [False, True])

    @staticmethod
    def _register(mask, spacing, logit_full, logit_coarse, cfg: StationConfig, canvas: int):
        """Find flip/angle/shift maximising sum(mask_canvas * logit(p)) (Bernoulli log-likelihood)."""
        f = cfg.coarse_factor
        k = spacing / cfg.work_spacing_m
        src_c = _centroid(mask)
        mf = mask.astype(np.float32)
        cc = canvas // f
        fw = np.fft.rfft2(logit_coarse)
        win_c = _shift_window(cc, int(math.ceil(cfg.max_shift_mm / 1000 / cfg.work_spacing_m / f)))
        win_c2 = win_c[:, None] & win_c[None, :]
        angles, flips = StationModel._angles(cfg, mask)
        cands = []
        for flip in flips:
            for ang in angles:
                q = _warp(mf, _affine(k / f, ang, flip, src_c, (cc / 2, cc / 2)), cc)
                corr = np.fft.irfft2(fw * np.conj(np.fft.rfft2(q)), s=(cc, cc))
                corr = np.where(win_c2, corr, -np.inf)
                iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
                dy = iy - cc if iy > cc // 2 else iy
                dx = ix - cc if ix > cc // 2 else ix
                cands.append((float(corr[iy, ix]), flip, float(ang), dx * f, dy * f))
        cands.sort(key=lambda c: -c[0])

        fw_full = np.fft.rfft2(logit_full)
        best = None
        local = _shift_window(canvas, f + 2)
        for _, flip, ang0, dx0, dy0 in cands[:3]:
            for ang in np.arange(ang0 - cfg.fine_span_deg, ang0 + cfg.fine_span_deg + 1e-6, cfg.fine_step_deg):
                m = _affine(k, ang, flip, src_c, (canvas / 2, canvas / 2), (dx0, dy0))
                q = _warp(mf, m, canvas)
                corr = np.fft.irfft2(fw_full * np.conj(np.fft.rfft2(q)), s=(canvas, canvas))
                corr = np.where(local[:, None] & local[None, :], corr, -np.inf)
                iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
                dy = iy - canvas if iy > canvas // 2 else iy
                dx = ix - canvas if ix > canvas // 2 else ix
                score = float(corr[iy, ix])
                if best is None or score > best[0]:
                    best = (score, flip, float(ang), dx0 + dx, dy0 + dy)
        _, flip, ang, dx, dy = best
        return _affine(k, ang, flip, src_c, (canvas / 2, canvas / 2), (dx, dy)), dict(
            flip=bool(flip), angle_deg=round(ang, 2), shift_px=(int(dx), int(dy)), loglik=round(best[0], 2))

    # -- canonical canvases ------------------------------------------------------
    @staticmethod
    def _canvases(frame: StationFrame, m: np.ndarray, canvas: int) -> dict:
        s = frame.sample
        mask = s.input_valid_mask
        q = _warp(mask.astype(np.float32), m, canvas) > 0.5
        rgb = _warp(s.rgb, m, canvas)
        height = _warp_nan(np.where(frame.depth_valid & mask, frame.height_m, np.nan), m, canvas)
        return dict(q=q, rgb=rgb, height=height)

    # -- training ------------------------------------------------------------------
    @classmethod
    def fit(cls, train_frames: list[StationFrame], cfg: StationConfig = StationConfig(), log=print) -> "StationModel":
        if len(train_frames) < 3:
            raise ValueError("Need at least 3 train/good frames")
        pre_ids = {f.sample.preprocess_id for f in train_frames}
        if len(pre_ids) != 1:
            raise ValueError(f"Mixed preprocessing versions in training set: {pre_ids}")
        canvas = cfg.canvas_px
        if not canvas:
            ext = 0.0
            for f in train_frames:
                ys, xs = np.nonzero(f.sample.input_valid_mask)
                ext = max(ext, math.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1) * f.spacing_m)
            need = ext / cfg.work_spacing_m * 1.15 + 2 * cfg.max_shift_mm / 1000 / cfg.work_spacing_m
            canvas = int(math.ceil(need / 32.0) * 32)
        log(f"[station] canvas {canvas}px @ {cfg.work_spacing_m*1000:.2f} mm/px, {len(train_frames)} train frames")

        # Reference: first frame in its canonical orientation, then iterate align -> occupancy.
        f0 = train_frames[0]
        ang0 = -_pca_angle_deg(f0.sample.input_valid_mask) if cfg.station == "side" else 0.0
        m0 = _affine(f0.spacing_m / cfg.work_spacing_m, ang0, False, _centroid(f0.sample.input_valid_mask),
                     (canvas / 2, canvas / 2))
        occ = ndimage.gaussian_filter(_warp(f0.sample.input_valid_mask.astype(np.float32), m0, canvas), 1.5)
        transforms = []
        for it in range(cfg.align_iterations + 1):
            model = cls._bare(occ, canvas, cfg)
            transforms = [cls._register(f.sample.input_valid_mask, f.spacing_m, model._logit,
                                        model._logit_coarse, cfg, canvas)[0] for f in train_frames]
            stack = np.stack([_warp(f.sample.input_valid_mask.astype(np.float32), m, canvas) > 0.5
                              for f, m in zip(train_frames, transforms)]).astype(np.float32)
            occ = (stack.sum(axis=0) + 0.5) / (len(stack) + 1.0)
            if cfg.occ_blur_px > 0:
                occ = ndimage.gaussian_filter(occ, cfg.occ_blur_px)
            iou = [float((s > 0.5).sum()) for s in stack]
            log(f"[station] alignment pass {it}: mean area {np.mean(iou):.0f}px, "
                f"core(p>0.95)={(occ > 0.95).sum()}px, envelope(p>0.05)={(occ > 0.05).sum()}px")

        canv = [cls._canvases(f, m, canvas) for f, m in zip(train_frames, transforms)]

        # Height statistics (measured depth only).
        hs = np.stack([c["height"] for c in canv])
        cnt = np.isfinite(hs).sum(axis=0).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            h_mu = np.where(cnt > 0, np.nanmean(np.where(cnt > 0, hs, 0.0), axis=0), np.nan)
            h_sd = np.where(cnt > 1, np.nanstd(np.where(cnt > 0, hs, 0.0), axis=0), np.nan)
        h_sig = np.sqrt(np.nan_to_num(h_sd, nan=0.0) ** 2 + cfg.h_sigma_floor_m ** 2)

        # RGB patch bank on the native 1/8 grid.
        rows = []
        if "rgb" in cfg.branches:
            for c in canv:
                grid, cover = cls._rgb_grid(c, cfg)
                rows.append(grid[cover >= cfg.rgb_min_cover])
            bank = np.concatenate(rows).astype(np.float32)
            if len(bank) > cfg.rgb_capacity:
                sel = np.random.default_rng(42).choice(len(bank), cfg.rgb_capacity, replace=False)
                bank = bank[np.sort(sel)]
        else:
            bank = np.zeros((0, 128), np.float32)
        log(f"[station] rgb bank {len(bank)} cells")

        meta = dict(
            kind="station-v1",
            config={**asdict(cfg), "branches": list(cfg.branches), "canvas_px": canvas},
            canvas_px=canvas,
            category=train_frames[0].sample.category,
            preprocess_id=train_frames[0].sample.preprocess_id,
            rgb_feature_id=GRID_FEATURE_ID,
            train_ids=[f.sample.sample_id for f in train_frames],
            stats=None,
        )
        arrays = dict(occ=occ.astype(np.float32), h_mu=np.nan_to_num(h_mu, nan=0.0).astype(np.float32),
                      h_sig=h_sig.astype(np.float32), h_cnt=cnt, bank=bank)
        return cls(arrays, meta)

    @classmethod
    def _bare(cls, occ: np.ndarray, canvas: int, cfg: StationConfig) -> "StationModel":
        z = np.zeros((canvas, canvas), np.float32)
        meta = dict(config={**asdict(cfg), "branches": list(cfg.branches)}, canvas_px=canvas)
        return cls(dict(occ=occ.astype(np.float32), h_mu=z, h_sig=z + 1, h_cnt=z,
                        bank=np.zeros((0, 128), np.float32)), meta)

    @staticmethod
    def _rgb_grid(c: dict, cfg: StationConfig) -> tuple[np.ndarray, np.ndarray]:
        grid = rgb_feature_grid(c["rgb"], c["q"])
        gh, gw = grid.shape[:2]
        cover = cv2.resize(c["q"].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        return grid, cover

    # -- validation calibration ------------------------------------------------------
    def calibrate(self, val_frames: list[StationFrame]) -> list[dict]:
        """Store per-branch validation/good statistics used for standardisation (no test data)."""
        raws = [self._raw(f) for f in val_frames]
        stats = {}
        for b in self.cfg.branches:
            img = np.array([r["image"][b] for r in raws], np.float64)
            px = np.concatenate([r["maps"][b][np.isfinite(r["maps"][b])] for r in raws]).astype(np.float64)
            img = img[np.isfinite(img)]
            if not len(img) or not len(px):
                raise ValueError(f"No finite validation scores for branch {b}")
            stats[b] = dict(image=[float(img.mean()), float(max(img.std(), 1e-6))],
                            pixel=[float(px.mean()), float(max(px.std(), 1e-6))])
        if "silhouette" in self.cfg.branches:
            # Red "missing material" overlay: blobs must exceed 1.5x the largest one seen on
            # validation/good (registration slivers, pose spread), and at least 6 canvas px.
            biggest = [float(e.max()) if len(e) else 0.0 for e in
                       (self._missing_blobs(r, stats)[1] for r in raws)]
            stats["missing_min_px"] = float(max(6.0, 1.5 * max(biggest)))
        self.meta = dict(self.meta, stats=stats, val_ids=[f.sample.sample_id for f in val_frames])
        self.__init__(self._arrays(), self.meta)
        return [self._finish(f, r, perf_counter()) for f, r in zip(val_frames, raws)]

    def _missing_blobs(self, raw: dict, stats: dict) -> tuple[np.ndarray, np.ndarray]:
        """Candidate missing-material blobs on the canvas: material normal parts usually have
        (p > 0.4), absent here, with strong silhouette evidence. Returns labels and each blob's
        expected material (sum of p, in canvas px)."""
        pmu, psd = stats["silhouette"]["pixel"]
        z_sil = np.nan_to_num((raw["maps"]["silhouette"] - pmu) / psd, nan=0.0)
        c = (~raw["q"]) & (self.occ > 0.4) & (z_sil > 2.0)
        c = ndimage.binary_opening(c, structure=ndimage.generate_binary_structure(2, 1))
        lbl, n = ndimage.label(c)
        expected = ndimage.sum(self.occ, lbl, index=np.arange(1, n + 1)) if n else np.zeros(0)
        return lbl, np.asarray(expected, np.float64)

    # -- scoring ----------------------------------------------------------------------
    def _raw(self, frame: StationFrame) -> dict:
        t0 = perf_counter()
        cfg = self.cfg
        m, reg = self._register(frame.sample.input_valid_mask, frame.spacing_m, self._logit,
                                self._logit_coarse, cfg, self.canvas)
        c = self._canvases(frame, m, self.canvas)
        q = c["q"]
        t_reg = perf_counter() - t0
        maps, regions = {}, {}

        if "silhouette" in cfg.branches:
            sil = np.where(q, self._nlp1, self._nlp0)
            sil = ndimage.uniform_filter(sil, cfg.sil_smooth_px, mode="constant")
            region = ndimage.binary_dilation(q | (self.occ > 0.5), iterations=3)
            maps["silhouette"] = np.where(region, sil, np.nan).astype(np.float32)

        if "height" in cfg.branches:
            n_train = len(self.meta.get("train_ids", [])) or 1
            ok = q & np.isfinite(c["height"]) & (self.h_cnt >= cfg.h_min_count_frac * n_train)
            ok &= ndimage.binary_erosion(q, iterations=2)
            hz = np.where(ok, np.abs(c["height"] - self.h_mu) / self.h_sig, np.nan)
            maps["height"] = _box_nan(hz.astype(np.float32), cfg.h_smooth_px)

        if "rgb" in cfg.branches:
            grid, cover = self._rgb_grid(c, cfg)
            gh, gw = grid.shape[:2]
            cells = cover >= cfg.rgb_min_cover
            dist = np.zeros((gh, gw), np.float32)
            feats = grid[cells]
            if len(feats) and len(self.bank):
                d2 = (feats ** 2).sum(1)[:, None] + self._bank_sq[None, :] - 2.0 * feats @ self.bank.T
                dist[cells] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
            up = cv2.resize(dist, (self.canvas, self.canvas), interpolation=cv2.INTER_LINEAR)
            up = ndimage.gaussian_filter(up, cfg.rgb_sigma_px)
            maps["rgb"] = np.where(q, up, np.nan).astype(np.float32)

        image = {b: _topk_mean(maps[b], cfg.topk) for b in cfg.branches}
        return dict(maps=maps, image=image, transform=m, registration=reg, q=q,
                    timing=dict(register=t_reg, total=perf_counter() - t0))

    def _finish(self, frame: StationFrame, raw: dict, t0: float) -> dict:
        stats = self.meta.get("stats")
        if not stats:
            raise ValueError("Model is not calibrated on validation/good yet")
        s = frame.sample
        h, w = s.image_shape
        branch_z, zmaps = {}, []
        for b in self.cfg.branches:
            mu, sd = stats[b]["image"]
            branch_z[b] = float((raw["image"][b] - mu) / sd)
            pmu, psd = stats[b]["pixel"]
            zmaps.append((raw["maps"][b] - pmu) / psd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fused = np.nanmax(np.stack(zmaps), axis=0)
        finite = np.isfinite(fused)
        low = float(np.nanmin(fused)) if finite.any() else 0.0
        inv = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        back = cv2.warpAffine(np.where(finite, fused, low).astype(np.float32), raw["transform"], (w, h), flags=inv)
        back_ok = cv2.warpAffine(finite.astype(np.float32), raw["transform"], (w, h), flags=inv) > 0.5
        score_map = np.where(back_ok & s.input_valid_mask, back, np.nan).astype(np.float32)

        missing = np.zeros((h, w), bool)
        if "silhouette" in self.cfg.branches:
            lbl, expected = self._missing_blobs(raw, stats)
            if len(expected):
                min_px = float(stats.get("missing_min_px", 6.0))
                miss_c = np.isin(lbl, np.flatnonzero(expected >= min_px) + 1)
                missing = cv2.warpAffine(miss_c.astype(np.float32), raw["transform"], (w, h), flags=inv) > 0.5
                missing &= ~s.input_valid_mask

        image_score = max(branch_z.values())
        return dict(
            point_scores=score_map.ravel()[s.pixel_index],
            score_map=score_map,
            image_score=float(image_score),
            prediction_valid_mask=np.isfinite(score_map),
            model_id=self.model_id,
            sample_id=s.sample_id,
            timing=dict(predict_seconds=perf_counter() - t0, **{f"{k}_seconds": v for k, v in raw["timing"].items()}),
            status="ok" if np.isfinite(image_score) else "no_valid_features",
            branch_scores=branch_z,
            branch_raw={b: float(raw["image"][b]) for b in self.cfg.branches},
            missing_mask=missing,
            registration=raw["registration"],
        )

    def predict(self, frame: StationFrame) -> dict:
        if frame.sample.preprocess_id != self.meta["preprocess_id"]:
            raise ValueError(f"Preprocessing mismatch: frame {frame.sample.preprocess_id} vs model {self.meta['preprocess_id']}")
        t0 = perf_counter()
        return self._finish(frame, self._raw(frame), t0)

    # -- persistence ---------------------------------------------------------------------
    def _arrays(self) -> dict[str, np.ndarray]:
        return dict(occ=self.occ, h_mu=self.h_mu, h_sig=self.h_sig, h_cnt=self.h_cnt, bank=self.bank)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, metadata=json.dumps(self.meta), **self._arrays())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "StationModel":
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d["metadata"].item())
            return cls({k: d[k] for k in ("occ", "h_mu", "h_sig", "h_cnt", "bank")}, meta)

    def with_branches(self, branches: tuple[str, ...]) -> "StationModel":
        """Ablation helper: same arrays, subset of branches (stats must already exist for them)."""
        cfg = replace(self.cfg, branches=tuple(branches))
        meta = dict(self.meta, config={**self.meta["config"], "branches": list(branches)})
        out = StationModel(self._arrays(), meta)
        out.cfg = cfg
        return out
