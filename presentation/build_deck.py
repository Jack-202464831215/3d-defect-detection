"""Build a 13-slide publication-grade HTML presentation for the RGBD-2B multimodal 3D defect detection system.

Embeds:
- Slide 3: pure-vector SVG dual-branch architecture diagram from `presentation/arch_diagram.py`
- Slide 13: interactive live-demo & 5-stage 3D point-cloud reconstruction / anomaly-heatmap stage
- Real intermediate visualizations, 3D vs 2D modality complementarity plates, 108-frame ROC & score plots,
  and 5-class specimen matrix computed directly from the locked models.

Run from project root:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python presentation/build_deck.py
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from tifffile import imread

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import render as app_render                                            # noqa: E402
from app.contracts import Prediction as ContractPred                            # noqa: E402
from app.live_server import (                                                  # noqa: E402
    _crop_bbox as live_crop_bbox,
    pack_demo_payload,
    render_heatmap_overlay,
)
from app.pipeline import as_sample                                              # noqa: E402
from detector.model import Detector                                             # noqa: E402
from detector.multimodal import MultimodalDetector                              # noqa: E402
from features.descriptors import FeatureConfig, estimate_normals, extract_features  # noqa: E402
from features.rgb_backbone import extract_rgb                                   # noqa: E402
from presentation.arch_diagram import build_arch_svg, render_arch_assets        # noqa: E402
from preprocessing.annotations import load_test_ground_truth                    # noqa: E402
from preprocessing.mvtec import discover_scans, load_sample                     # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "PingFang SC", "Hiragino Sans GB", "Heiti SC", "STHeiti",
    "Microsoft YaHei", "SimHei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

PAPER_HEX = "#F7F5F0"
PAPER_RGB = np.array([247, 245, 240], dtype=np.float32)

C_INDIGO = "#1D3557"
C_BLUE = "#3A6EA5"
C_TEAL = "#2A9D8F"
C_AMBER = "#D9822B"
C_CRIMSON = "#D1493B"
C_PLUM = "#6D597A"
C_SLATE = "#5C677D"
C_INK = "#1F1E1B"


def _fig_to_b64(fig, dpi: int = 160, fmt: str = "png") -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor=PAPER_HEX)
    plt.close(fig)
    raw = buf.getvalue()
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _arr_to_b64(rgb_arr: np.ndarray, size: tuple[int, int] | None = None, fmt: str = "jpeg", quality: int = 90) -> str:
    im = Image.fromarray(rgb_arr.astype(np.uint8))
    if size is not None and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    if fmt == "jpeg":
        im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _keep_largest_cc_mask(mask: np.ndarray) -> np.ndarray:
    labeled, n_cc = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n_cc <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == int(np.argmax(sizes))


def _crop_bbox(mask: np.ndarray, pad: int = 16) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    h, w = mask.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, min(h - side, cy - side // 2))
    x0 = max(0, min(w - side, cx - side // 2))
    return slice(y0, min(h, y0 + side)), slice(x0, min(w, x0 + side))


def _render_fg_rgb(sample, crop: tuple[slice, slice] | None = None) -> np.ndarray:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    out = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    alpha = np.clip(ndimage.uniform_filter(clean_m.astype(np.float32), size=2)[..., None] * 1.15, 0.0, 1.0)
    out = out * (1.0 - alpha) + sample.rgb.astype(np.float32) * alpha
    res = np.clip(out, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_normal_rgb(sample, radius_m: float = 0.0028, crop: tuple[slice, slice] | None = None) -> np.ndarray:
    cfg = FeatureConfig("fpfh", normal_radius_m=radius_m, fpfh_radius_m=radius_m * 2, normal_max_nn=50)
    normals, valid = estimate_normals(sample.points, cfg)
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    nmap = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    n_rgb = np.zeros_like(normals)
    n_rgb[:, 0] = (normals[:, 0] * 0.5 + 0.5) * 235 + 10
    n_rgb[:, 1] = (-normals[:, 1] * 0.5 + 0.5) * 225 + 15
    n_rgb[:, 2] = (np.clip(normals[:, 2], 0, 1) * 0.75 + 0.25) * 245
    pix = sample.pixel_index[valid]
    keep_pix = clean_m.ravel()[pix]
    nmap.reshape(-1, 3)[pix[keep_pix]] = n_rgb[valid][keep_pix]
    res = np.clip(nmap, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_fpfh_pca_rgb(sample, feat_arr: np.ndarray, valid_mask: np.ndarray,
                         crop: tuple[slice, slice] | None = None) -> np.ndarray:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    out = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    rows = np.flatnonzero(valid_mask)
    proj = PCA(n_components=3, random_state=0).fit_transform(feat_arr[rows][:, :66])
    lo = np.percentile(proj, 3, axis=0)
    hi = np.percentile(proj, 97, axis=0)
    rgb_v = np.clip((proj - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0) * 225.0 + 18.0
    pix = sample.pixel_index[rows]
    keep_pix = clean_m.ravel()[pix]
    out.reshape(-1, 3)[pix[keep_pix]] = rgb_v[keep_pix]
    res = np.clip(out, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_heatmap_rich(
    sample,
    score_map: np.ndarray,
    gt_mask: np.ndarray | None = None,
    vmin: float = 0.85,
    vmax: float = 1.95,
    crop: tuple[slice, slice] | None = None,
    inpaint_display: bool = True,
) -> np.ndarray:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    filled = ndimage.binary_fill_holes(clean_m)
    show = filled if inpaint_display else (clean_m & np.isfinite(score_map))

    smap = score_map.copy()
    if inpaint_display:
        valid_s = np.isfinite(smap) & clean_m
        if np.any(valid_s) and np.any(filled & (~valid_s)):
            _, idx = ndimage.distance_transform_edt(~valid_s, return_indices=True)
            smap[filled & (~valid_s)] = smap[idx[0][filled & (~valid_s)], idx[1][filled & (~valid_s)]]

    t = np.clip((np.nan_to_num(smap, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    heat_rgb = plt.get_cmap("turbo")(0.08 + 0.86 * t)[..., :3] * 255.0
    lum = sample.rgb.astype(np.float32).mean(axis=2, keepdims=True) / 255.0
    blended = heat_rgb * (0.78 + 0.28 * lum)

    canvas = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    canvas[show] = np.clip(blended[show], 0, 255)

    if gt_mask is not None and np.any(gt_mask):
        dil = ndimage.binary_dilation(gt_mask, iterations=2)
        ero = ndimage.binary_erosion(gt_mask, iterations=1)
        ring = dil & (~ero)
        halo = ndimage.binary_dilation(ring, iterations=1) & (~ring)
        canvas[halo] = np.array([255, 255, 255], dtype=np.float32)
        canvas[ring] = np.array([15, 25, 35], dtype=np.float32)

    res = np.clip(canvas, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_dense_3d_cloud(sample, point_scores: np.ndarray, vmin: float = -0.3, vmax: float = 5.5) -> str:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    keep = clean_m.ravel()[sample.pixel_index]
    pts = sample.points[keep]
    sc = np.nan_to_num(point_scores[keep], nan=vmin)

    fig = plt.figure(figsize=(3.3, 3.0), dpi=150, facecolor=PAPER_HEX)
    ax = fig.add_subplot(111, projection="3d", facecolor=PAPER_HEX)
    order = np.argsort(sc)
    pts_o = pts[order] - pts.mean(axis=0, keepdims=True)
    sc_o = np.clip((sc[order] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    colors = plt.get_cmap("turbo")(0.08 + 0.86 * sc_o)
    ax.scatter(pts_o[:, 0], pts_o[:, 1], -pts_o[:, 2], c=colors, s=2.2, linewidths=0, alpha=0.92)
    ax.view_init(elev=34, azim=-52)
    span = np.ptp(pts_o, axis=0)
    span = np.maximum(span, span.max() * 0.18)
    ax.set_box_aspect(tuple(span / span.max()))
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _fig_to_b64(fig, dpi=145)


def _pack_dense_hero_cloud(sample, point_scores: np.ndarray, max_pts: int = 7500) -> list:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    keep = clean_m.ravel()[sample.pixel_index]
    pts = sample.points[keep]
    sc = np.nan_to_num(point_scores[keep], nan=0.0)
    pix = sample.pixel_index[keep]
    lum = sample.rgb.reshape(-1, 3)[pix].mean(axis=1) / 255.0

    rng = np.random.default_rng(11)
    if len(pts) > max_pts:
        idx = np.sort(rng.choice(len(pts), max_pts, replace=False))
        pts, sc, lum = pts[idx], sc[idx], lum[idx]
    pts = pts - pts.mean(axis=0, keepdims=True)
    span = float(np.max(np.ptp(pts, axis=0))) or 1.0
    pts = pts / (span * 0.52)
    return [
        [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3),
         round(float(s), 2), round(float(l), 2)]
        for p, s, l in zip(pts, sc, lum)
    ]


def _make_prep_3steps(scan_ref) -> tuple[str, str, str]:
    s_raw = load_sample(scan_ref, "m", foreground=False)
    z_map = np.full(s_raw.image_shape, np.nan, dtype=np.float32)
    z_map.flat[s_raw.pixel_index] = s_raw.points[:, 2]
    lo, hi = np.nanpercentile(z_map, 2), np.nanpercentile(z_map, 98)
    raw_vis = np.broadcast_to(PAPER_RGB, s_raw.rgb.shape).copy()
    v = np.isfinite(z_map)
    raw_vis[v] = plt.get_cmap("viridis")(np.clip((hi - z_map[v]) / max(hi - lo, 1e-6), 0, 1))[:, :3] * 255.0

    from app.reference.a_mvtec_reader import remove_background_plane
    keep_simple = remove_background_plane(s_raw.points, thresh=0.0015, seed=0)
    simple_vis = np.broadcast_to(PAPER_RGB, s_raw.rgb.shape).copy()
    pix_s = s_raw.pixel_index[keep_simple]
    simple_vis.reshape(-1, 3)[pix_s] = s_raw.rgb.reshape(-1, 3)[pix_s] * 0.75 + np.array([60, 20, 15]) * 0.25

    s_fg = load_sample(scan_ref, "m", foreground=True)
    clean_vis = _render_fg_rgb(s_fg)
    return _arr_to_b64(raw_vis, (240, 240)), _arr_to_b64(simple_vis, (240, 240)), _arr_to_b64(clean_vis, (240, 240))


def _make_point_count_chart(raw_eval_path: Path, test_scores: dict) -> str:
    raw_d = json.loads(raw_eval_path.read_text(encoding="utf-8"))
    raw_good = [r["n_points"] / 1000.0 for r in raw_d["rows"] if not r["is_anomaly"]]
    raw_anom = [r["n_points"] / 1000.0 for r in raw_d["rows"] if r["is_anomaly"]]

    y_t = test_scores["y"]
    n_t = test_scores["n_points"] / 1000.0
    fg_good = n_t[~y_t].tolist()
    fg_anom = n_t[y_t].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.05), dpi=160, facecolor=PAPER_HEX)
    for ax in (ax1, ax2):
        ax.set_facecolor(PAPER_HEX)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#99948A")
        ax.spines["bottom"].set_color("#99948A")
        ax.grid(axis="y", alpha=0.25, color="#B8B2A6")

    ax1.hist(raw_anom, bins=14, color=C_CRIMSON, alpha=0.72, label="异常样本")
    ax1.hist(raw_good, bins=10, color=C_INDIGO, alpha=0.78, label="合格样本")
    ax1.set_title("去背景前：桌面取景差异造成点数泄漏（AUROC 1.000）", fontsize=10, color=C_INK, pad=8)
    ax1.set_xlabel("单帧有效点数 / 千点", fontsize=9.2, color=C_INK)
    ax1.set_ylabel("测试集帧数", fontsize=9.2, color=C_INK)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.hist(fg_anom, bins=14, color=C_TEAL, alpha=0.72, label="异常样本")
    ax2.hist(fg_good, bins=10, color=C_INDIGO, alpha=0.78, label="合格样本")
    ax2.set_title("3×3 eigh 精修 + 3 mm 滤波后：点数重合（AUROC 0.471）", fontsize=10, color=C_INK, pad=8)
    ax2.set_xlabel("单帧前景点数 / 千点", fontsize=9.2, color=C_INK)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout(pad=1.1)
    return _fig_to_b64(fig, dpi=160)


def _make_lof_bank_chart(det: Detector) -> str:
    scales = det._bank_scale
    fig, ax = plt.subplots(figsize=(4.8, 2.5), dpi=160, facecolor=PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _, bins, patches = ax.hist(scales, bins=42, color=C_INDIGO, alpha=0.82, edgecolor=PAPER_HEX, linewidth=0.4)
    for b, p in zip(bins[:-1], patches):
        if b > 0.20:
            p.set_facecolor(C_AMBER)
        if b > 0.27:
            p.set_facecolor(C_CRIMSON)
    ax.axvline(det._scale_floor, color=C_TEAL, ls="--", lw=1.5, label=f"中位基准 {det._scale_floor:.3f}")
    ax.set_title("3D 正常特征库局部散度分布（25,000 条 Coreset）", fontsize=9.8, color=C_INK, pad=6)
    ax.set_xlabel("库内 5-NN 平均距离（左端平坦盖面 · 右端复杂螺纹）", fontsize=8.4, color=C_INK)
    ax.set_ylabel("库特征条数", fontsize=8.4, color=C_INK)
    ax.legend(frameon=False, fontsize=8.2)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout(pad=0.6)
    return _fig_to_b64(fig, dpi=160)


def _make_roc_and_scatter_charts(p2_eval: dict, raw_eval_path: Path, test_scores: dict) -> tuple[str, str]:
    raw_d = json.loads(raw_eval_path.read_text(encoding="utf-8"))
    y_old = np.array([r["is_anomaly"] for r in raw_d["rows"]], dtype=bool)
    s_old = np.array([r["score_fpfh"] for r in raw_d["rows"]], dtype=float)

    y_t = test_scores["y"]
    s_mean = test_scores["rgbd_mean"]
    s_max = test_scores["rgbd_max"]
    s_rgb = test_scores["rgb"]
    s_3d = test_scores["fpfh"]
    s_x = test_scores["xyz"]
    s_n = -test_scores["n_points"]
    xyz_auroc = float(roc_auc_score(y_t, s_x))

    fig1, ax1 = plt.subplots(figsize=(4.8, 3.35), dpi=160, facecolor=PAPER_HEX)
    ax1.set_facecolor(PAPER_HEX)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for y_arr, s_arr, label, col, lw, ls in [
        (y_t, s_mean, f"RGBD-2B 均值融合  {p2_eval['results']['RGBD-2B-Mean']['image']['i_auroc']:.3f}", C_CRIMSON, 2.4, "-"),
        (y_t, s_max,  f"RGBD-2B 取大融合  {p2_eval['results']['RGBD-2B-Max']['image']['i_auroc']:.3f}", "#D96B27", 2.0, "--"),
        (y_t, s_rgb,  f"RGB-2B 冻结外观  {p2_eval['results']['RGB-2B']['image']['i_auroc']:.3f}", C_TEAL, 1.8, "-"),
        (y_t, s_3d,   f"FPFH-v2.1 纯三维  {p2_eval['results']['FPFH-v2.1']['image']['i_auroc']:.3f}", C_INDIGO, 1.9, "-"),
        (y_t, s_x,    f"XYZ-v2 坐标基线  {xyz_auroc:.3f}", C_SLATE, 1.3, "-."),
        (y_old, s_old, "v1 含背景基线  0.495", C_PLUM, 1.2, ":"),
        (y_t, s_n,    "去背景点数基线  0.471", "#8C867B", 1.2, ":"),
    ]:
        fpr, tpr, _ = roc_curve(y_arr, s_arr)
        ax1.plot(fpr, tpr, label=label, color=col, lw=lw, ls=ls)
    ax1.plot([0, 1], [0, 1], color="#B0AAA0", lw=0.8, ls="--")
    ax1.set_title("测试集整件异常检测 ROC 曲线对比（108 帧实测）", fontsize=10.2, color=C_INK, pad=8)
    ax1.set_xlabel("假阳性率 FPR", fontsize=9.2)
    ax1.set_ylabel("真阳性率 TPR", fontsize=9.2)
    ax1.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax1.grid(alpha=0.25)
    fig1.tight_layout(pad=0.8)

    val_thr = p2_eval["results"]["RGBD-2B-Max"]["threshold"]["image_threshold"]
    groups = ["good", "bent", "cut", "hole", "thread"]
    labels_zh = ["测试合格\n(21)", "整体弯曲\n(21)", "局部切口\n(22)", "表面孔洞\n(22)", "螺纹损伤\n(22)"]
    colors_g = [C_TEAL, C_CRIMSON, "#D96B27", C_AMBER, C_PLUM]

    fig2, ax2 = plt.subplots(figsize=(5.3, 3.35), dpi=160, facecolor=PAPER_HEX)
    ax2.set_facecolor(PAPER_HEX)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    rng = np.random.default_rng(3)
    defects = test_scores["defects"]
    data_g = [s_max[defects == g] for g in groups]
    bp = ax2.boxplot(data_g, positions=range(len(groups)), widths=0.42, patch_artist=True,
                     showfliers=False, medianprops=dict(color=C_INK, lw=1.6))
    for patch, col in zip(bp["boxes"], colors_g):
        patch.set_facecolor(col)
        patch.set_alpha(0.30)
        patch.set_edgecolor(col)
    for i, (vals, col) in enumerate(zip(data_g, colors_g)):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=col, s=22, alpha=0.88,
                    edgecolors="white", linewidths=0.4, zorder=3)

    ax2.axhline(val_thr, color=C_INDIGO, ls="--", lw=1.6,
                label=f"验证集 p95 阈值 {val_thr:.3f}（精确率 97.4% · 召回率 85.1%）")
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels(labels_zh, fontsize=8.8)
    ax2.set_ylabel("RGBD-2B-Max 整件异常得分", fontsize=9.2)
    ax2.set_title("多模态五类样本得分分布与单边验证集阈值线", fontsize=10.2, color=C_INK, pad=8)
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout(pad=0.8)
    return _fig_to_b64(fig1, dpi=160), _fig_to_b64(fig2, dpi=160)


def _make_ablation_bar_chart(p2_eval: dict) -> str:
    p2 = p2_eval["results"]
    stages = [
        ("v1 含背景\n微尺度", 0.4948, 0.5810, 0.2500),
        ("v2 基线\n多尺度+LOF", 0.7526, 0.8196, 0.6234),
        ("P1 纯三维\n+2px边界抑制", p2["FPFH-v2.1"]["image"]["i_auroc"],
         p2["FPFH-v2.1"]["pixel"]["p_auroc_fg"], p2["FPFH-v2.1"]["pixel"]["aupro_30_fg"]),
        ("P2 纯二维\n冻结WRN50-2", p2["RGB-2B"]["image"]["i_auroc"],
         p2["RGB-2B"]["pixel"]["p_auroc_fg"], p2["RGB-2B"]["pixel"]["aupro_30_fg"]),
        ("P2 多模态\nRGBD-Max", p2["RGBD-2B-Max"]["image"]["i_auroc"],
         p2["RGBD-2B-Max"]["pixel"]["p_auroc_fg"], p2["RGBD-2B-Max"]["pixel"]["aupro_30_fg"]),
        ("P2 多模态\nRGBD-Mean", p2["RGBD-2B-Mean"]["image"]["i_auroc"],
         p2["RGBD-2B-Mean"]["pixel"]["p_auroc_fg"], p2["RGBD-2B-Mean"]["pixel"]["aupro_30_fg"]),
    ]

    x = np.arange(len(stages))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.05), dpi=160, facecolor=PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    b1 = ax.bar(x - w, [s[1] for s in stages], width=w, color=C_INDIGO, label="整件 I-AUROC")
    b2 = ax.bar(x,     [s[2] for s in stages], width=w, color=C_TEAL,   label="前景像素 P-AUROC")
    b3 = ax.bar(x + w, [s[3] for s in stages], width=w, color=C_CRIMSON, label="区域重叠 AUPRO@0.30")
    ax.axhline(0.5, color="#99948A", ls=":", lw=1.0)
    ax.set_ylim(0.15, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.2)
    ax.set_ylabel("指标得分", fontsize=9.2)
    ax.set_title("v1 → v2 → P1 纯三维 → P2 多模态三项核心指标递进跃升", fontsize=10.2, color=C_INK, pad=8)
    ax.legend(frameon=False, ncol=3, fontsize=8.3, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    for bars in (b1, b2, b3):
        rect = bars[-1]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_INK)
    fig.tight_layout(pad=0.7)
    return _fig_to_b64(fig, dpi=160)


def main() -> int:
    scans, issues = discover_scans(ROOT / "data" / "raw", "cable_gland")
    if issues:
        raise ValueError("\n".join(issues))

    p2_eval = json.loads((ROOT / "docs" / "results" / "formal_eval_p2.json").read_text(encoding="utf-8"))
    raw_eval_path = ROOT / "docs" / "results" / "cable_gland_eval.json"

    pilot = json.loads((ROOT / "models" / "fpfh_v2_pilot.json").read_text(encoding="utf-8"))
    cfg_dict = dict(pilot["trials"][1]["config"])
    if isinstance(cfg_dict.get("viewpoint_m"), list):
        cfg_dict["viewpoint_m"] = tuple(cfg_dict["viewpoint_m"])
    fpfh_cfg = FeatureConfig(**cfg_dict)
    xyz_cfg = FeatureConfig("xyz", canonical_xyz=True)

    det_3d = Detector.load(ROOT / "models" / "fpfh_v2_model.npz")
    det_xyz = Detector.load(ROOT / "models" / "xyz_v2_model.npz")
    det_rgbd_max = MultimodalDetector.load(ROOT / "models" / "rgbd_v2_model.npz")
    det_rgbd_mean = MultimodalDetector(det_rgbd_max.geometry, det_rgbd_max.rgb, det_rgbd_max.stats, mode="mean")
    det_nolof = Detector(det_3d.bank, {**det_3d.metadata, "local_scale_norm": False})
    det_no_inpaint = Detector(det_3d.bank, {**det_3d.metadata, "inpaint_holes": False})

    def _predict_rgbd(sample):
        f_3d = extract_features(sample, fpfh_cfg)
        f_2d = extract_rgb(sample)
        p_3d = det_rgbd_max.geometry.predict(sample, f_3d)
        p_2d = det_rgbd_max.rgb.predict(sample, f_2d)
        p_max = det_rgbd_max.fuse(sample, p_3d, p_2d)
        p_mean = det_rgbd_mean.fuse(sample, p_3d, p_2d)
        return f_3d, p_3d, p_2d, p_max, p_mean

    # 1. Slide 3: Embed publication-grade vector SVG dual-branch architecture diagram from arch_diagram.py
    print("Building Slide 3 vector architecture diagram (arch_diagram.py)...", flush=True)
    arch_images, arch_meta = render_arch_assets(sample_group="thread", sample_stem="000", out_dir=None)
    arch_svg = build_arch_svg(arch_images, arch_meta)

    # 2. Slide 4: Preprocessing 3 steps
    train0_ref = next(r for r in scans if r.split == "train" and r.group == "good" and r.xyz_path.stem == "000")
    prep1, prep2, prep3 = _make_prep_3steps(train0_ref)

    # 3. Slide 1 + Slide 5 + Slide 7: bent/013 (3D strong vs 2D weak!)
    bent_ref = next(r for r in scans if r.split == "test" and r.group == "bent" and r.xyz_path.stem == "013")
    s_bent = load_sample(bent_ref, "m", foreground=True)
    bent_crop = _crop_bbox(_keep_largest_cc_mask(s_bent.input_valid_mask), pad=16)
    f_bent, p_bent_3d, p_bent_2d, p_bent_rgbd, _ = _predict_rgbd(s_bent)
    gt_bent = load_test_ground_truth(bent_ref, s_bent.image_shape)
    hero_cloud = _pack_dense_hero_cloud(s_bent, p_bent_rgbd["point_scores"], max_pts=7500)

    bent_rgb_b64 = _arr_to_b64(_render_fg_rgb(s_bent, bent_crop), (210, 210))
    bent_norm_b64 = _arr_to_b64(_render_normal_rgb(s_bent, 0.0028, bent_crop), (210, 210))
    bent_pca_b64 = _arr_to_b64(_render_fpfh_pca_rgb(s_bent, f_bent.features, f_bent.feature_valid_mask, bent_crop), (210, 210))
    bent_heat_rgbd_b64 = _arr_to_b64(_render_heatmap_rich(s_bent, p_bent_rgbd["score_map"], gt_bent, vmin=-0.3, vmax=5.5, crop=bent_crop), (210, 210))
    bent_heat_3d_b64 = _arr_to_b64(_render_heatmap_rich(s_bent, p_bent_3d["score_map"], gt_bent, vmin=0.80, vmax=2.10, crop=bent_crop), (210, 210))
    bent_heat_2d_b64 = _arr_to_b64(_render_heatmap_rich(s_bent, p_bent_2d["score_map"], gt_bent, vmin=0.80, vmax=1.85, crop=bent_crop), (210, 210))

    # 4. Slide 5 & Slide 6: hole/021 (LOF before/after + Hole Inpainting before/after)
    hole21_ref = next(r for r in scans if r.split == "test" and r.group == "hole" and r.xyz_path.stem == "021")
    s_h21 = load_sample(hole21_ref, "m", foreground=True)
    h21_crop = _crop_bbox(_keep_largest_cc_mask(s_h21.input_valid_mask), pad=16)
    f_h21 = extract_features(s_h21, fpfh_cfg)
    gt_h21 = load_test_ground_truth(hole21_ref, s_h21.image_shape)
    p_h21_nolof = det_nolof.predict(s_h21, f_h21)
    p_h21_lof = det_3d.predict(s_h21, f_h21)
    p_h21_noinp = det_no_inpaint.predict(s_h21, f_h21)

    h21_nolof_b64 = _arr_to_b64(
        _render_heatmap_rich(s_h21, p_h21_nolof["score_map"], gt_h21,
                             vmin=float(np.nanpercentile(p_h21_nolof["score_map"], 10)),
                             vmax=float(np.nanpercentile(p_h21_nolof["score_map"], 99.2)),
                             crop=h21_crop),
        (210, 210),
    )
    h21_lof_b64 = _arr_to_b64(
        _render_heatmap_rich(s_h21, p_h21_lof["score_map"], gt_h21, vmin=0.85, vmax=1.88, crop=h21_crop),
        (210, 210),
    )
    h21_noinp_b64 = _arr_to_b64(
        _render_heatmap_rich(s_h21, p_h21_noinp["score_map"], gt_h21, vmin=0.85, vmax=1.88,
                             crop=h21_crop, inpaint_display=False),
        (210, 210),
    )
    chart_lof_bank = _make_lof_bank_chart(det_3d)

    # 5. Slide 7 & Slide 8: thread/000 (3D blind vs 2D bullseye + native 4-panel diagnostic figure)
    thread0_ref = next(r for r in scans if r.split == "test" and r.group == "thread" and r.xyz_path.stem == "000")
    s_th0 = load_sample(thread0_ref, "m", foreground=True)
    th0_crop = _crop_bbox(_keep_largest_cc_mask(s_th0.input_valid_mask), pad=16)
    gt_th0 = load_test_ground_truth(thread0_ref, s_th0.image_shape)
    _, p_th0_3d, p_th0_2d, p_th0_rgbd, _ = _predict_rgbd(s_th0)

    th0_heat_3d_b64 = _arr_to_b64(_render_heatmap_rich(s_th0, p_th0_3d["score_map"], gt_th0, vmin=0.80, vmax=1.80, crop=th0_crop), (210, 210))
    th0_heat_2d_b64 = _arr_to_b64(_render_heatmap_rich(s_th0, p_th0_2d["score_map"], gt_th0, vmin=0.80, vmax=1.80, crop=th0_crop), (210, 210))

    c_pred = ContractPred(**p_th0_rgbd)
    sys_fig = app_render.make_figure(
        as_sample(s_th0), c_pred, vmin=0.51, vmax=6.01,
        threshold=p2_eval["results"]["RGBD-2B-Max"]["threshold"]["pixel_threshold"],
        gt_mask=gt_th0, title_suffix="RGBD-2B · 螺纹擦伤精准检出",
    )
    sys_4panel_b64 = _fig_to_b64(sys_fig, dpi=135)

    # 6. Collect real 108-frame test scores for Slide 4 & Slide 9 charts
    test_refs = [r for r in scans if r.split == "test"]
    xyz_jump = 0.0 if det_xyz.metadata.get("preprocess_id", "").endswith("-j0") else 0.003
    t_y, t_def, t_n, t_3d, t_2d, t_max, t_mean, t_xyz = [], [], [], [], [], [], [], []
    print(f"Scoring {len(test_refs)} test scans for ROC, point-count & score plots...", flush=True)
    for r in test_refs:
        s = load_sample(r, "m", foreground=True)
        _, p3, p2, pmx, pmn = _predict_rgbd(s)
        s_xyz = s if xyz_jump == 0.003 else load_sample(r, "m", foreground=True, jump_thresh_m=xyz_jump)
        px = det_xyz.predict(s_xyz, extract_features(s_xyz, xyz_cfg))
        t_y.append(r.group != "good")
        t_def.append(r.group)
        t_n.append(len(s.points))
        t_3d.append(p3["image_score"])
        t_2d.append(p2["image_score"])
        t_max.append(pmx["image_score"])
        t_mean.append(pmn["image_score"])
        t_xyz.append(px["image_score"])
    test_scores = {
        "y": np.array(t_y, dtype=bool),
        "defects": np.array(t_def),
        "n_points": np.array(t_n, dtype=float),
        "fpfh": np.array(t_3d, dtype=float),
        "rgb": np.array(t_2d, dtype=float),
        "rgbd_max": np.array(t_max, dtype=float),
        "rgbd_mean": np.array(t_mean, dtype=float),
        "xyz": np.array(t_xyz, dtype=float),
    }

    chart_pt_count = _make_point_count_chart(raw_eval_path, test_scores)
    chart_roc, chart_box = _make_roc_and_scatter_charts(p2_eval, raw_eval_path, test_scores)
    chart_ablation = _make_ablation_bar_chart(p2_eval)

    # 7. Slide 11: Full 5-class specimen matrix with dominant-branch tags
    rgbd_thr = p2_eval["results"]["RGBD-2B-Max"]["threshold"]["image_threshold"]
    matrix_targets = [
        ("good", "000", "合格样本", "双分支平稳", "全表面平稳低温，零误报通过"),
        ("bent", "013", "整体弯曲", "3D 几何主导", "主轴偏移 + 大尺度 FPFH 精准告警"),
        ("cut", "004", "局部切口", "3D+2D 协同", "切槽缺口与深色真值轮廓严密重合"),
        ("hole", "000", "表面孔洞", "3D+2D 协同", "微小孔洞呈现亮黄靶心，压过边缘底噪"),
        ("thread", "000", "螺纹损伤", "2D 外观主导", "冻结 WRN50-2 补齐纯 3D 盲区（IoU 0.498）"),
    ]
    matrix_cols = []
    for group, stem, name_zh, branch_zh, desc_zh in matrix_targets:
        ref = next(r for r in scans if r.split == "test" and r.group == group and r.xyz_path.stem == stem)
        s = load_sample(ref, "m", foreground=True)
        crp = _crop_bbox(_keep_largest_cc_mask(s.input_valid_mask), pad=14)
        _, _, _, p_r, _ = _predict_rgbd(s)
        gt_r = load_test_ground_truth(ref, s.image_shape)
        is_anom_pred = p_r["image_score"] > rgbd_thr
        matrix_cols.append({
            "name": name_zh,
            "branch": branch_zh,
            "score": f"{p_r['image_score']:.2f}",
            "verdict": "判定异常" if is_anom_pred else ("合格通过" if group == "good" else "漏检边界"),
            "verdict_cls": "tag-anom" if is_anom_pred else ("tag-ok" if group == "good" else "tag-warn"),
            "desc": desc_zh,
            "rgb": _arr_to_b64(_render_fg_rgb(s, crp), (185, 185)),
            "cloud3d": _render_dense_3d_cloud(s, p_r["point_scores"], vmin=-0.3, vmax=5.5),
            "heat": _arr_to_b64(_render_heatmap_rich(s, p_r["score_map"], gt_r if group != "good" else None,
                                                     vmin=-0.3, vmax=5.5, crop=crp), (185, 185)),
        })

    matrix_html = "".join(
        f"""
        <div class="m-col">
          <div class="m-head">
            <strong>{c['name']}</strong>
            <span class="m-badge {c['verdict_cls']}">{c['score']} · {c['verdict']}</span>
          </div>
          <div class="m-branch">{c['branch']}</div>
          <img src="{c['rgb']}" alt="{c['name']}原图">
          <img src="{c['cloud3d']}" alt="{c['name']}三维点云">
          <img src="{c['heat']}" alt="{c['name']}热力图">
          <p class="m-cap">{c['desc']}</p>
        </div>"""
        for c in matrix_cols
    )

    # 8. Slide 13: Pack 4 real test-set interactive reconstruction payloads (with raw tabletop background!)
    print("Packing 4 real test-set payloads for Slide 13 live reconstruction stage...", flush=True)
    live_preset_specs = [
        ("thread", "000", "thread/000 · 螺纹损伤", "2D 外观主导命中 · 融合检出"),
        ("bent",   "013", "bent/013 · 整体弯曲",   "3D 几何主导命中 · 融合检出"),
        ("hole",   "000", "hole/000 · 表面孔洞",   "3D+2D 双分支协同定位"),
        ("good",   "000", "good/000 · 合格样本",   "双分支平稳低温 · 零误报通过"),
    ]
    live_presets = []
    for group, stem, label_zh, sub_zh in live_preset_specs:
        ref = next(r for r in scans if r.split == "test" and r.group == group and r.xyz_path.stem == stem)
        xyz_raw = np.asarray(imread(ref.xyz_path), dtype=np.float32)
        rgb_raw = np.asarray(Image.open(ref.rgb_path).convert("RGB"), dtype=np.uint8)
        raw_valid = np.isfinite(xyz_raw).all(axis=2) & ~np.all(xyz_raw == 0.0, axis=2)

        s = load_sample(ref, "m", foreground=True)
        _, p3, p2, p_r, _ = _predict_rgbd(s)
        gt_r = load_test_ground_truth(ref, s.image_shape) if group != "good" else None

        fg_mask = s.input_valid_mask
        bg_mask = raw_valid & ~fg_mask
        crp = live_crop_bbox(_keep_largest_cc_mask(fg_mask), pad=18)
        y0, y1, x0, x1 = crp
        rgb_clean = np.broadcast_to(PAPER_RGB.astype(np.uint8), rgb_raw.shape).copy()
        rgb_clean[fg_mask] = rgb_raw[fg_mask]
        heat_img = render_heatmap_overlay(rgb_raw, fg_mask, p_r["score_map"], vmin=-0.30, vmax=5.50, gt_mask=gt_r, crop=crp)

        live_presets.append(pack_demo_payload(
            name=label_zh,
            subtitle=sub_zh,
            mode="RGBD-2B",
            fg_xyz=s.points,
            fg_rgb=rgb_raw.reshape(-1, 3)[s.pixel_index],
            fg_scores=p_r["point_scores"],
            bg_xyz=xyz_raw[bg_mask],
            bg_rgb=rgb_raw[bg_mask],
            rgb_preview=rgb_clean[y0:y1, x0:x1],
            heat_preview=heat_img,
            score_fused=float(p_r["image_score"]),
            score_3d=float(p3["image_score"]),
            score_2d=float(p2["image_score"]),
            threshold=float(rgbd_thr),
            vmin=-0.30,
            vmax=5.50,
            n_raw=int(raw_valid.sum()),
            n_fg=int(len(s.points)),
            timing_ms=926.6,
            max_fg_pts=6200,
            max_bg_pts=2000,
        ))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>基于三维几何与二维外观双分支融合的无监督工业零件缺陷检测</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Noto+Serif+SC:wght@500;600&family=Noto+Sans+SC:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --paper: #F7F5F0;
    --card: #EFECE4;
    --ink: #1F1E1B;
    --body: #3D3A35;
    --muted: #706B62;
    --rule: #D6D1C6;
    --indigo: #1D3557;
    --teal: #2A9D8F;
    --amber: #D9822B;
    --crimson: #D1493B;
    --plum: #6D597A;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    background: var(--paper);
    color: var(--ink);
    font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", 'Noto Sans SC', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }}

  .deck {{ position: relative; width: 100%; height: 100%; }}

  .slide {{
    position: absolute;
    inset: 0;
    padding: 4.0vh 5.0vw 4.8vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    opacity: 0;
    transform: translateY(8px);
    pointer-events: none;
    transition: opacity 0.42s var(--ease), transform 0.42s var(--ease);
  }}
  .slide.active {{
    opacity: 1;
    transform: translateY(0);
    pointer-events: auto;
  }}

  .wrap {{
    width: 100%;
    max-width: 1380px;
    margin: 0 auto;
  }}

  .sec-tag {{
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: var(--teal);
    margin-bottom: 5px;
    display: block;
  }}
  h1, h2 {{
    font-family: 'Noto Serif SC', "Songti SC", "Source Han Serif SC", serif;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  h1 {{ font-size: clamp(24px, 2.35vw, 35px); line-height: 1.30; margin-bottom: 16px; }}
  h2 {{ font-size: clamp(22px, 2.05vw, 30px); line-height: 1.28; margin-bottom: 14px; }}

  p.lead {{
    font-size: clamp(14.5px, 1.1vw, 16.8px);
    line-height: 1.72;
    color: var(--body);
    margin-bottom: 16px;
  }}

  /* KPI Strip */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-top: 20px;
  }}
  .kpi-box {{
    border-top: 2.5px solid var(--indigo);
    padding-top: 10px;
  }}
  .kpi-box.accent {{ border-top-color: var(--crimson); }}
  .kpi-box.teal {{ border-top-color: var(--teal); }}
  .kpi-val {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 30px;
    font-weight: 500;
    color: var(--ink);
    line-height: 1.1;
  }}
  .kpi-lbl {{ font-size: 12px; color: var(--muted); margin-top: 4px; line-height: 1.35; }}

  /* Grid Helpers */
  .hero-grid {{ display: grid; grid-template-columns: 1.05fr 1.15fr; gap: 3.2vw; align-items: center; }}
  .split-2 {{ display: grid; grid-template-columns: 1fr 1.12fr; gap: 3.0vw; align-items: center; }}
  .split-even {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2.4vw; align-items: start; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; align-items: stretch; margin-top: 14px; }}

  /* Academic Tables */
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 2px solid var(--indigo);
    border-bottom: 2px solid var(--indigo);
    font-size: 13.4px;
    font-variant-numeric: tabular-nums;
  }}
  .data-table th {{
    text-align: left;
    padding: 8px 9px;
    color: var(--indigo);
    font-weight: 600;
    border-bottom: 1px solid var(--indigo);
    background: rgba(29, 53, 87, 0.045);
  }}
  .data-table td {{
    padding: 7.5px 9px;
    color: var(--body);
    border-bottom: 1px solid var(--rule);
    line-height: 1.45;
  }}
  .data-table tr:last-child td {{ border-bottom: none; }}
  .data-table tr.hi td {{
    background: rgba(209, 73, 59, 0.08);
    color: var(--ink);
    font-weight: 600;
  }}
  .data-table tr.hi-teal td {{
    background: rgba(42, 157, 143, 0.09);
    color: var(--ink);
    font-weight: 600;
  }}
  .data-table .num {{ text-align: right; font-family: 'Newsreader', Georgia, serif; font-size: 15px; }}

  /* Slide 1 Hero Visual */
  .hero-visual {{
    display: grid;
    grid-template-columns: 1.35fr 0.65fr;
    gap: 14px;
    align-items: center;
  }}
  canvas#heroCloud {{
    width: 100%;
    height: 390px;
    display: block;
    cursor: grab;
  }}
  canvas#heroCloud:active {{ cursor: grabbing; }}
  .hero-thumbs {{ display: grid; gap: 10px; }}
  .hero-thumbs figure {{ text-align: center; }}
  .hero-thumbs img {{ width: 100%; max-width: 155px; border-radius: 4px; display: block; margin: 0 auto; }}
  .hero-thumbs figcaption {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}

  /* Slide 3 Architecture SVG Container */
  .arch-frame {{
    width: 100%;
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 8px 10px 4px;
    background: var(--paper);
  }}
  .arch-frame svg {{
    width: 100%;
    max-height: 68vh;
    height: auto;
    display: block;
    margin: 0 auto;
  }}

  /* Plates & Captions */
  .plate-row-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; text-align: center; }}
  .plate-row-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; text-align: center; }}
  .plate-row-3 img, .plate-row-2 img {{ width: 100%; border-radius: 4px; display: block; }}
  .cap {{ font-size: 12.2px; color: var(--muted); margin-top: 5px; line-height: 1.45; }}
  .cap strong {{ color: var(--ink); }}

  /* Lists */
  .clean-list {{ list-style: none; display: grid; gap: 11px; }}
  .clean-list li {{
    padding-left: 13px;
    border-left: 2.5px solid var(--teal);
    font-size: 14px;
    line-height: 1.62;
    color: var(--body);
  }}
  .clean-list li strong {{ color: var(--ink); }}
  .clean-list li.crimson {{ border-left-color: var(--crimson); }}
  .clean-list li.indigo {{ border-left-color: var(--indigo); }}
  .clean-list li.amber {{ border-left-color: var(--amber); }}

  /* Highlight Callout Bar (Slide 9 Anti-Overfitting) */
  .defense-bar {{
    margin-top: 12px;
    padding: 11px 16px;
    background: rgba(29, 53, 87, 0.055);
    border-left: 3.5px solid var(--indigo);
    border-radius: 0 6px 6px 0;
    font-size: 13.2px;
    line-height: 1.62;
    color: var(--body);
  }}
  .defense-bar strong {{ color: var(--indigo); }}

  /* Slide 7 Complementarity 2x2 Card */
  .comp-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px 16px;
  }}
  .comp-card {{
    background: rgba(239, 236, 228, 0.65);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 8px;
    text-align: center;
  }}
  .comp-card.win {{ border-color: var(--crimson); background: rgba(209, 73, 59, 0.055); }}
  .comp-card.win-teal {{ border-color: var(--teal); background: rgba(42, 157, 143, 0.065); }}
  .comp-card img {{ width: 100%; max-width: 195px; border-radius: 4px; display: block; margin: 0 auto; }}
  .comp-lbl {{ font-size: 12.2px; margin-top: 5px; color: var(--body); line-height: 1.4; }}

  /* Slide 11 Matrix */
  .matrix-5 {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 15px;
    margin-top: 8px;
  }}
  .m-col {{
    border-top: 2.5px solid var(--indigo);
    padding-top: 7px;
    text-align: center;
  }}
  .m-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 3px;
    font-size: 13.2px;
  }}
  .m-branch {{
    font-size: 11.2px;
    color: var(--indigo);
    background: rgba(29, 53, 87, 0.07);
    border-radius: 3px;
    padding: 1px 6px;
    display: inline-block;
    margin-bottom: 6px;
    font-weight: 500;
  }}
  .m-badge {{
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 3px;
    font-weight: 600;
  }}
  .tag-ok {{ background: rgba(42, 157, 143, 0.16); color: #1B6E64; }}
  .tag-anom {{ background: rgba(209, 73, 59, 0.15); color: #B33225; }}
  .tag-warn {{ background: rgba(217, 130, 43, 0.18); color: #9C5714; }}
  .m-col img {{
    width: 100%;
    max-height: 132px;
    object-fit: contain;
    display: block;
    margin: 0 auto 4px;
  }}
  .m-cap {{ font-size: 11.8px; color: var(--muted); line-height: 1.42; margin-top: 4px; }}

  /* Slide 12 Cards */
  .end-card {{
    background: rgba(239, 236, 228, 0.55);
    border-top: 3px solid var(--indigo);
    border-radius: 0 0 6px 6px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .end-card.teal {{ border-top-color: var(--teal); }}
  .end-card h3 {{ font-size: 18px; color: var(--ink); font-family: 'Noto Serif SC', serif; }}
  .next-demo-banner {{
    margin-top: 18px;
    padding: 13px 18px;
    border: 1px solid rgba(42, 157, 143, 0.35);
    background: rgba(42, 157, 143, 0.07);
    border-radius: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 13.6px;
    color: var(--body);
  }}
  .next-demo-banner button {{
    background: var(--indigo);
    color: #fff;
    border: none;
    border-radius: 5px;
    padding: 7px 15px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  .next-demo-banner button:hover {{ background: #264875; }}

  /* Slide 13 Live Interactive Demo Stage */
  .live-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }}
  .live-actions {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .srv-pill {{
    font-size: 12px;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid var(--rule);
    background: var(--card);
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .srv-dot {{
    width: 7px; height: 7px; border-radius: 50%; background: #A39D91; display: inline-block;
  }}
  .srv-pill.online {{ border-color: rgba(42, 157, 143, 0.45); background: rgba(42, 157, 143, 0.10); color: #1B6E64; }}
  .srv-pill.online .srv-dot {{ background: var(--teal); }}
  .btn-upload {{
    background: var(--indigo);
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .btn-upload:hover {{ background: #264875; }}
  .btn-soft {{
    background: var(--card);
    color: var(--ink);
    border: 1px solid var(--rule);
    border-radius: 5px;
    padding: 5px 11px;
    font-size: 12.2px;
    font-weight: 500;
    cursor: pointer;
  }}
  .btn-soft:hover {{ border-color: var(--indigo); color: var(--indigo); }}
  .btn-soft.active {{ background: var(--indigo); color: #fff; border-color: var(--indigo); }}

  .live-grid {{
    display: grid;
    grid-template-columns: 1.52fr 0.88fr;
    gap: 20px;
    align-items: stretch;
  }}
  .stage-card {{
    position: relative;
    background: #F1EEE7;
    border: 1.5px solid var(--rule);
    border-radius: 9px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .stage-card.dragover {{
    border-color: var(--teal);
    box-shadow: 0 0 0 3px rgba(42, 157, 143, 0.2);
  }}
  .stage-canvas-wrap {{
    position: relative;
    width: 100%;
    height: 418px;
  }}
  canvas#liveStage {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  canvas#liveStage:active {{ cursor: grabbing; }}
  .stage-badge {{
    position: absolute;
    left: 12px;
    top: 10px;
    background: rgba(247, 245, 240, 0.92);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 12.4px;
    font-weight: 600;
    color: var(--indigo);
    pointer-events: none;
  }}
  .stage-hint {{
    position: absolute;
    left: 12px;
    bottom: 8px;
    font-size: 11.4px;
    color: var(--muted);
    background: rgba(247, 245, 240, 0.84);
    padding: 2px 8px;
    border-radius: 4px;
    pointer-events: none;
  }}
  .stage-busy {{
    position: absolute;
    inset: 0;
    background: rgba(247, 245, 240, 0.88);
    display: none;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    font-weight: 600;
    color: var(--indigo);
    z-index: 5;
  }}
  .stage-busy.show {{ display: flex; }}

  .stage-controls {{
    background: var(--paper);
    border-top: 1px solid var(--rule);
    padding: 9px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .stage-steps {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
  }}
  .step-pill {{
    border: 1px solid var(--rule);
    background: #fff;
    border-radius: 5px;
    padding: 5px 4px;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--muted);
    cursor: pointer;
    text-align: center;
    transition: all 0.2s;
  }}
  .step-pill.done {{ border-color: rgba(42, 157, 143, 0.45); color: #1B6E64; background: rgba(42, 157, 143, 0.07); }}
  .step-pill.now {{ border-color: var(--indigo); background: var(--indigo); color: #fff; font-weight: 600; }}
  .stage-bar-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .preset-row {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}

  .live-panel {{
    background: rgba(239, 236, 228, 0.62);
    border: 1px solid var(--rule);
    border-radius: 9px;
    padding: 13px 15px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
  }}
  .panel-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 9px;
  }}
  .panel-title {{ font-size: 15.5px; font-weight: 600; color: var(--ink); font-family: 'Noto Serif SC', serif; }}
  .panel-sub {{ font-size: 11.8px; color: var(--muted); margin-top: 2px; }}
  .verdict-pill {{
    font-size: 12.5px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 5px;
    white-space: nowrap;
    transition: all 0.3s;
  }}
  .verdict-wait {{ background: rgba(112, 107, 98, 0.14); color: var(--muted); }}
  .verdict-ng {{ background: rgba(209, 73, 59, 0.16); color: #B33225; border: 1px solid rgba(209, 73, 59, 0.4); }}
  .verdict-ok {{ background: rgba(42, 157, 143, 0.16); color: #1B6E64; border: 1px solid rgba(42, 157, 143, 0.4); }}

  .gauge-box {{ display: flex; flex-direction: column; gap: 5px; }}
  .gauge-head {{ display: flex; justify-content: space-between; font-size: 12.2px; color: var(--body); }}
  .gauge-head strong {{ font-family: 'Newsreader', Georgia, serif; font-size: 16px; color: var(--ink); }}
  .gauge-track {{
    position: relative;
    height: 10px;
    background: #E2DDD2;
    border-radius: 5px;
    overflow: visible;
  }}
  .gauge-fill {{
    height: 100%;
    border-radius: 5px;
    background: var(--teal);
    width: 0%;
    transition: width 0.35s var(--ease), background 0.3s;
  }}
  .gauge-thr {{
    position: absolute;
    top: -3px;
    bottom: -3px;
    width: 2px;
    background: var(--indigo);
  }}
  .kv-mini {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px 10px;
    font-size: 12px;
    color: var(--muted);
  }}
  .kv-mini div {{
    background: rgba(247, 245, 240, 0.78);
    border: 1px solid var(--rule);
    border-radius: 5px;
    padding: 5px 8px;
    display: flex;
    justify-content: space-between;
  }}
  .kv-mini strong {{ color: var(--ink); font-family: 'Newsreader', Georgia, serif; font-size: 13.5px; }}

  .panel-imgs {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    text-align: center;
  }}
  .panel-imgs figure {{
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 6px;
  }}
  .panel-imgs img {{
    width: 100%;
    max-height: 135px;
    object-fit: contain;
    border-radius: 4px;
    display: block;
    margin: 0 auto;
    transition: opacity 0.45s var(--ease), filter 0.45s var(--ease);
  }}
  .panel-imgs figcaption {{ font-size: 11.4px; color: var(--muted); margin-top: 4px; }}
  .panel-note {{
    font-size: 11.3px;
    color: var(--muted);
    line-height: 1.5;
    border-top: 1px solid var(--rule);
    padding-top: 7px;
  }}
  .live-toast {{
    font-size: 11.8px;
    color: #9C5714;
    background: rgba(217, 130, 43, 0.14);
    border: 1px solid rgba(217, 130, 43, 0.35);
    border-radius: 5px;
    padding: 5px 8px;
    display: none;
    line-height: 1.45;
  }}
  .live-toast.show {{ display: block; }}

  .chart-img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}

  /* Corner Pager */
  .corner-nav {{
    position: fixed;
    right: 3vw;
    bottom: 2.0vh;
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 13px;
    color: var(--muted);
    opacity: 0.65;
    transition: opacity 0.25s;
    z-index: 20;
  }}
  .corner-nav:hover {{ opacity: 1; }}
  .corner-nav button {{
    background: none; border: none; color: inherit; font: inherit; cursor: pointer; padding: 2px 5px;
  }}
  .corner-nav button:hover {{ color: var(--ink); }}

  @media print {{
    @page {{ size: 16in 9in; margin: 0; }}
    html, body {{ overflow: visible; height: auto; }}
    .slide {{
      position: relative; opacity: 1 !important; transform: none !important;
      pointer-events: auto; page-break-after: always; height: 9in; width: 16in;
    }}
    .corner-nav {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck" id="deck">

  <!-- ==================== SLIDE 1: COVER ==================== -->
  <section class="slide active">
    <div class="wrap hero-grid">
      <div>
        <span class="sec-tag">《3D 视觉智能技术》课程项目汇报</span>
        <h1>基于三维几何与二维外观双分支融合的<br>无监督工业零件表面缺陷检测</h1>
        <p class="lead">面向工业质检“合格件充足、缺陷形态未知”的真实场景，设计并实现从桌面前景净化、69 维多尺度三维几何特征、冻结 2D 视觉外观表征到无泄漏验证集双分支融合的完整无监督检测系统，在 MVTec 3D-AD 电缆接头上完成全量评测。</p>
        <div class="kpi-row">
          <div class="kpi-box accent">
            <div class="kpi-val">0.952</div>
            <div class="kpi-lbl">多模态整件 I-AUROC<br>（纯 3D 基线 0.817）</div>
          </div>
          <div class="kpi-box teal">
            <div class="kpi-val">0.924</div>
            <div class="kpi-lbl">前景定位 P-AUROC<br>（全图定位 0.936）</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-val">0.827</div>
            <div class="kpi-lbl">区域重叠 AUPRO@0.30<br>（细小缺陷覆盖能力）</div>
          </div>
          <div class="kpi-box teal">
            <div class="kpi-val">0.908</div>
            <div class="kpi-lbl">验证集阈值 F1<br>（精确率 97.4% · 召回 85.1%）</div>
          </div>
        </div>
      </div>
      <div class="hero-visual">
        <div>
          <canvas id="heroCloud"></canvas>
          <div class="cap">实测弯曲样本多模态三维异常点云（支持鼠标拖拽旋转）</div>
        </div>
        <div class="hero-thumbs">
          <figure><img src="{bent_rgb_b64}" alt="前景图像"><figcaption>前景彩色输入</figcaption></figure>
          <figure><img src="{bent_norm_b64}" alt="表面法线"><figcaption>三维表面法线场</figcaption></figure>
          <figure><img src="{bent_heat_rgbd_b64}" alt="多模态定位"><figcaption>RGBD-2B 定位热力图</figcaption></figure>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2: TASK & MODULES ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">01 · 任务定义与系统边界</span>
        <h2>无监督单类设定、防泄漏约束与五模块架构</h2>
        <p class="lead">训练阶段仅使用无缺陷样本构建正常特征记忆库，推理阶段同时输出整件异常得分与原图分辨率逐像素热力图。全系统严格按五个独立模块解耦，模块交接处由自动契约校验器把关。</p>
        <ul class="clean-list">
          <li class="indigo"><strong>坐标与像素严格一一对应</strong>：<code>points[i] ↔ pixel_index[i] ↔ features[i]</code> 逐行绑定，下游禁止擅自删点或重排。</li>
          <li><strong>真值标注物理隔离</strong>：测试集缺陷掩码（GT）走独立接口，仅用于最终指标计算与轮廓核对，绝不进入推理管道。</li>
          <li class="crimson"><strong>全程零训练 + 单边验证集定标</strong>：所有模型权重零微调，融合 Z-score 统计量与 p95 判别阈值严格仅由 23 帧正常验证集标定。</li>
        </ul>
      </div>
      <div>
        <table class="data-table" style="margin-bottom:16px">
          <thead>
            <tr><th>数据集划分</th><th>样本构成</th><th class="num">帧数</th><th>用途与规格说明</th></tr>
          </thead>
          <tbody>
            <tr><td>训练集 train</td><td>全部为合格件</td><td class="num">223</td><td>400×400 对齐 RGB+XYZ（米制），仅用于构建记忆库</td></tr>
            <tr><td>验证集 validation</td><td>全部为合格件</td><td class="num">23</td><td>用于参数预实验、双分支 Z-score 标定与 p95 阈值设定</td></tr>
            <tr class="hi"><td>测试集 test</td><td>合格 21 + 缺陷 87</td><td class="num">108</td><td>涵盖弯曲 bent / 切口 cut / 孔洞 hole / 螺纹 thread</td></tr>
          </tbody>
        </table>
        <table class="data-table">
          <thead>
            <tr><th>模块</th><th>代码目录</th><th>现行职责与接口契约</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>A 预处理</strong></td><td>preprocessing/</td><td>RGB+XYZ 配对、3×3 eigh 去桌面、3 mm 飞点滤波 → Sample</td></tr>
            <tr><td style="white-space:nowrap"><strong>B 双模态特征</strong></td><td>features/</td><td>69 维多尺度 FPFH+主轴坐标 + 128 维冻结 WRN50-2 → FeatureResult</td></tr>
            <tr><td><strong>C 异常检测</strong></td><td>detector/</td><td>Coreset 建库、LOF-5NN、2 px 边界抑制与双分支融合 → Prediction</td></tr>
            <tr><td><strong>D 系统集成</strong></td><td>app/ · modules/</td><td>契约校验、xyz/fpfh/rgb/rgbd 四模式 CLI、统一色标四联图与离线网页</td></tr>
            <tr><td><strong>E 正式评测</strong></td><td>evaluation/</td><td>I-AUROC / P-AUROC / AUPRO、验证集 p95 阈值、消融与泄漏核查</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 3: VECTOR DUAL-BRANCH ARCHITECTURE ==================== -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">02 · 系统整体架构</span>
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:16px;margin-bottom:8px;flex-wrap:wrap">
        <h2 style="margin-bottom:0">RGBD-2B 双分支无监督多模态缺陷检测总架构图</h2>
        <span style="font-size:12.5px;color:var(--muted)">实测样例 {arch_meta['sample_label']} · 3D 漏检 ({arch_meta['score_3d']:.2f}) + 2D 命中 ({arch_meta['score_2d']:.2f}) → 融合检出 ({arch_meta['score_fused']:.2f} &gt; {arch_meta['thr_fused']:.2f})</span>
      </div>
      <div class="arch-frame">
        {arch_svg}
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 4: MODULE A PREPROCESSING ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">03 · 模块 A · 数据泄漏核查与前景净化</span>
        <h2>消除 72% 桌面背景泄漏与深度飞点滤波</h2>
        <p class="lead">基线核查发现：未去背景时合格帧平均含 98,839 点、缺陷帧仅 87,880 点，仅凭有效点数即可拿到 1.000 虚假满分；常规三点 RANSAC 在视场边缘仍有桌面倾角残留。</p>
        <ul class="clean-list">
          <li class="indigo"><strong>RANSAC + 3×3 协方差特征分解（eigh）</strong>：定位桌面内点后以 3×3 协方差最小特征向量精修平面，与全矩阵 SVD 实现 354 帧零像素差异，同时消除多线程卡顿至 ~35 ms/帧。</li>
          <li><strong>保护性外轮廓腐蚀 + 3 mm 深度跳变滤波</strong>：仅对外轮廓包络腐蚀 1 px 保留内部切槽/孔洞，并修复边界环绕隐患后开启 3 mm 跳变滤波去除孤立飞点。</li>
          <li class="crimson"><strong>零泄漏铁证</strong>：净化后正常与异常帧均稳定在 ~2.35 万前景点，点数基线 AUROC 回落至 <strong>0.471</strong>（随机水平）。</li>
        </ul>
      </div>
      <div>
        <div class="plate-row-3" style="margin-bottom:12px">
          <div><img src="{prep1}" alt="原始深度"><div class="cap"><strong>原始有效深度</strong><br>桌面占 72% 点数</div></div>
          <div><img src="{prep2}" alt="初筛残留"><div class="cap"><strong>简易三点 RANSAC</strong><br>边角残留桌面噪点</div></div>
          <div><img src="{prep3}" alt="精修前景"><div class="cap"><strong>3×3 eigh + 3 mm 滤波</strong><br>仅保留纯净零件主体</div></div>
        </div>
        <img class="chart-img" src="{chart_pt_count}" alt="点数分布实测对比">
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 5: 3D GEOMETRY BRANCH ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">04 · 模块 B/C（上支路）· 三维多尺度几何表征与 LOF 评分</span>
        <h2>69 维多尺度几何特征与局部散度记忆库</h2>
        <p class="lead">针对零件 ~8 cm 宏观尺度与毫米级局部缺损并存的特点，放弃早期易受噪声干扰的 1.5 mm 单尺度方案，构建“双尺度局部曲率 + 内禀主轴位置 + LOF 自适应距离”的完整纯三维支路。</p>
        <table class="data-table" style="margin-bottom:14px">
          <thead>
            <tr><th>3D 支路核心组件</th><th class="num">维数 / 规模</th><th>物理作用与设计动机</th></tr>
          </thead>
          <tbody>
            <tr><td>体素支撑云法线 + 反距离插值</td><td class="num">0.6 / 1.2 mm</td><td>体素重心降噪、提速 4 倍，同时严守零删点契约</td></tr>
            <tr><td>细尺度 FPFH（3.2 mm）</td><td class="num">33 维</td><td>捕获局部切口、孔洞边缘的锐利法线曲率跳变</td></tr>
            <tr><td>粗尺度 FPFH（9.5 mm）</td><td class="num">33 维</td><td>感知大范围结构弯曲（bent）与整体形态偏折</td></tr>
            <tr><td>SO(3) 主轴规范坐标（权重 6.0）</td><td class="num">3 维</td><td>约束同类部位互比，防止盖面缺损误匹配正常螺纹</td></tr>
            <tr class="hi-teal"><td>贪心 Coreset + LOF-5NN</td><td class="num">25,000 条</td><td>除以库内 5-NN 局部散度，消除正常螺纹高基线掩盖</td></tr>
          </tbody>
        </table>
        <div class="cap">注：69 维特征经 L2 归一化，在 223 帧正常训练集上流式采样后用最远点贪心算法压缩建库。</div>
      </div>
      <div>
        <div class="plate-row-2">
          <div><img src="{bent_norm_b64}" alt="法线场"><div class="cap"><strong>PCA 定向三维表面法线场</strong><br>弯曲样本 bent/013</div></div>
          <div><img src="{bent_pca_b64}" alt="多尺度FPFH"><div class="cap"><strong>66 维双尺度 FPFH 伪彩图</strong><br>螺纹、六角边与圆盖自然分层</div></div>
          <div><img src="{h21_nolof_b64}" alt="LOF前"><div class="cap"><strong>LOF 归一化前（原始 5-NN）</strong><br>正常螺纹发亮，掩盖右侧盖面孔洞</div></div>
          <div><img src="{h21_lof_b64}" alt="LOF后"><div class="cap"><strong>LOF 局部散度归一化后</strong><br>螺纹平复，孔洞精准命中真值圈</div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 6: P1 PURE-3D BREAKTHROUGH ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">05 · P1 纯三维核心突破 · 边界抑制与稳健阈值</span>
        <h2>2 px 遮挡边界抑制、空洞回填与 p95 阈值</h2>
        <p class="lead">严格仅在 23 帧 <code>validation/good</code> 上诊断发现：正常件 <strong>91.5%</strong> 的最高分误报集中在有效掩码边界 ≤2.5 px 内（内孔口与螺母密封缝处的单侧球邻域截断），拉高正常方差并淹没小孔洞。</p>
        <ul class="clean-list" style="margin-bottom:14px">
          <li class="indigo"><strong>汇总 2 px 边界截断抑制</strong>：仅在计算整件 <code>image_score</code>（Top-64 均值）时排除距无效区 ≤2 px 的边界带，<strong>完整保留全部逐点热力图与像素契约</strong>，正常验证集变异系数由 <code>0.098</code> 压至 <strong><code>0.056</code></strong>。</li>
          <li><strong>轮廓内缺测空洞回填</strong>：将孔洞四周高分通过距离变换回填至内部深度空腔，用于提升像素定位（不纳入整件分数以避免正常通孔误报）。</li>
          <li class="crimson"><strong>验证集 p95 阈值</strong>：取代易受单帧高尾影响的 <code>mean+2.5σ</code>，直接以正常验证集 5% 目标误报率定界，纯 3D <strong>I-AUROC 跃升至 0.817、F1 翻升至 0.767</strong>，<code>bent</code> 达成满分 <strong>1.000</strong>。</li>
        </ul>
        <table class="data-table">
          <thead>
            <tr><th>纯 3D 演进配置</th><th class="num">验证 CV</th><th class="num">I-AUROC</th><th class="num">hole 命中</th><th class="num">阈值 F1</th></tr>
          </thead>
          <tbody>
            <tr><td>v2 基线（无边界抑制 + 旧阈值）</td><td class="num">0.098</td><td class="num">0.753</td><td class="num">3 / 22</td><td class="num">0.525</td></tr>
            <tr><td>仅改验证集 p95 阈值</td><td class="num">0.098</td><td class="num">0.753</td><td class="num">7 / 22</td><td class="num">0.631</td></tr>
            <tr class="hi"><td>P1 锁定（3 mm + 2 px 边界 + Top64 + p95）</td><td class="num">0.056</td><td class="num">0.817</td><td class="num">15 / 22</td><td class="num">0.767</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <div class="plate-row-2" style="margin-bottom:12px">
          <div>
            <img src="{h21_noinp_b64}" alt="未回填热力图">
            <div class="cap"><strong>空洞回填前</strong><br>孔洞内部缺测导致热力图空心</div>
          </div>
          <div>
            <img src="{h21_lof_b64}" alt="回填后热力图">
            <div class="cap"><strong>边缘传播回填后</strong><br>高分平滑填满真值圈，保留已测点原值</div>
          </div>
        </div>
        <img class="chart-img" src="{chart_lof_bank}" alt="3D特征库局部散度分布">
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 7: P2 2D BRANCH & MULTIMODAL FUSION ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">06 · P2 多模态核心突破 · 冻结 2D 外观支路与双分支融合</span>
        <h2>为何引入 2D 支路？几何与外观物理互补</h2>
        <p class="lead">纯 3D 在空间弯曲（<code>bent</code>）已达满分 <strong>1.000</strong>，但在螺纹擦伤（<code>thread</code>）上仅 <code>0.615</code>——因为 1.5 mm 细螺距上的亚毫米浅刮痕被 3.2/9.5 mm 邻域抹平，而在 RGB 上呈清晰发白刮痕。</p>
        <ul class="clean-list" style="margin-bottom:14px">
          <li class="indigo"><strong>冻结权重 2D Backbone（零训练）</strong>：采用 BTF / M3DM 经典范式，先以前景掩码置零背景防光影泄漏，再以冻结 ImageNet 预训练 <code>WideResNet50-2</code>（<code>layer2+3</code>）做 3×3 邻域聚合与固定种子 128 维随机投影，建立 8,000 点 2D Coreset 记忆库（Apple M5 MPS 仅 386 ms/帧）。</li>
          <li class="crimson"><strong>无泄漏验证集 Z-score 双分支融合</strong>：严格仅在 23 帧 <code>validation/good</code> 上分别计算 3D 与 2D 的均值/标准差并标准化；逐像素热力图取等权均值，整件得分对比均值（<strong>I-AUROC 0.952</strong>）与取大（<strong>0.944</strong>，同时抓出 21/21 弯曲与 19/22 螺纹）。</li>
        </ul>
        <table class="data-table">
          <thead>
            <tr><th>支路 / 融合方式</th><th class="num">bent (21)</th><th class="num">thread (22)</th><th class="num">整件 I-AUROC</th><th class="num">阈值 F1</th></tr>
          </thead>
          <tbody>
            <tr><td>纯 3D（FPFH-v2.1）</td><td class="num"><strong>1.000</strong></td><td class="num">0.615</td><td class="num">0.817</td><td class="num">0.767</td></tr>
            <tr><td>纯 2D（冻结 WRN50-2）</td><td class="num">0.819</td><td class="num"><strong>0.983</strong></td><td class="num">0.932</td><td class="num">0.832</td></tr>
            <tr class="hi"><td>RGBD-2B 双分支融合（Mean / Max）</td><td class="num"><strong>1.000</strong></td><td class="num"><strong>0.926 / 0.937</strong></td><td class="num"><strong>0.952 / 0.944</strong></td><td class="num"><strong>0.908</strong></td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <div class="comp-grid">
          <div class="comp-card win">
            <img src="{bent_heat_3d_b64}" alt="bent纯3D">
            <div class="comp-lbl"><strong>弯曲 bent/013 · 纯 3D 支路 ✓</strong><br>空间偏折精准高亮（类 AUROC 1.000）</div>
          </div>
          <div class="comp-card">
            <img src="{bent_heat_2d_b64}" alt="bent纯2D">
            <div class="comp-lbl"><strong>弯曲 bent/013 · 纯 2D 支路 ✗</strong><br>仅靠纹理响应分散（类 AUROC 0.819）</div>
          </div>
          <div class="comp-card">
            <img src="{th0_heat_3d_b64}" alt="thread纯3D">
            <div class="comp-lbl"><strong>螺纹 thread/000 · 纯 3D 支路 ✗</strong><br>细螺距浅擦伤几乎失明（类 AUROC 0.615）</div>
          </div>
          <div class="comp-card win-teal">
            <img src="{th0_heat_2d_b64}" alt="thread纯2D">
            <div class="comp-lbl"><strong>螺纹 thread/000 · 纯 2D 支路 ✓</strong><br>发白刮痕精准靶心（类 AUROC 0.983）</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 8: MODULE D SYSTEM WORKBENCH ==================== -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">07 · 模块 D · 系统集成与诊断工作台</span>
        <h2>契约自动校验、四模式 CLI 与端到端实测耗时</h2>
        <p class="lead">每次模块交接自动校验数组维度、dtype、有限值及像素索引唯一性，包含 6 项正向链路测试与 4 项负向异常拦截测试（10/10 PASS），外加检测器单元测试 5/5 PASS；放宽 <code>feature_id</code> 补丁号绑定以支持跨机复现。</p>
        <table class="data-table">
          <thead>
            <tr><th>CLI 模式（--method）</th><th class="num">单帧耗时</th><th class="num">特征维数</th><th>运行硬件与工程优化</th></tr>
          </thead>
          <tbody>
            <tr><td><code>xyz</code> 坐标基线</td><td class="num">74 ms</td><td class="num">3</td><td>纯 CPU，3×3 eigh 精修平面</td></tr>
            <tr><td><code>fpfh</code> 纯 3D 主方法</td><td class="num">573 ms</td><td class="num">69</td><td>体素支撑云 + 分块 5-NN（较 v1 提速 16 倍）</td></tr>
            <tr><td><code>rgb</code> 冻结 2D 外观</td><td class="num">386 ms</td><td class="num">128</td><td>Apple M5 MPS 加速 + 128 维随机投影</td></tr>
            <tr class="hi"><td><code>rgbd</code> 双分支多模态</td><td class="num">927 ms</td><td class="num">69 + 128</td><td>单帧端到端 &lt; 1 秒，统一 vmin/vmax 色标导出</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <img class="chart-img" src="{sys_4panel_b64}" alt="系统四联诊断图">
        <div class="cap" style="text-align:center;margin-top:8px">工作台原生导出的 <code>thread/000</code> 四联诊断图：彩色原图 · 3D 点云着色 · 统一色标热力图与真值边界（IoU 0.498）· 分数直方图与验证集阈值线</div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 9: ROC, THRESHOLD & ANTI-OVERFITTING ==================== -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">08 · 模块 E（一）· 无泄漏评测与防过拟合核验</span>
      <h2>测试集 ROC 曲线、多模态得分分布与无过拟合论证</h2>
      <div class="split-even" style="margin-top:6px">
        <div><img class="chart-img" src="{chart_roc}" alt="ROC曲线对比"></div>
        <div><img class="chart-img" src="{chart_box}" alt="测试集五类样本得分箱线散点图"></div>
      </div>
      <div class="defense-bar">
        <strong>为什么 0.952 绝非过拟合？</strong>
        ① <strong>全程零权重训练</strong>（3D FPFH 为手工几何直方图，2D WRN50-2 权重完全冻结，未在数据集上反向传播）；
        ② <strong>严格三划分隔离</strong>（223 正常建库、23 正常标定 Z-score 与 p95 阈值、108 测试一次性评测）；
        ③ <strong>点数基线 0.471</strong> 排除背景/密度泄漏；
        ④ <strong>吻合顶会基准区间</strong>：同源无监督多模态方法 <strong>BTF (CVPRW 2023)</strong> 与 <strong>M3DM (CVPR 2023)</strong> 在 MVTec 3D-AD <code>cable_gland</code> 公开 I-AUROC 区间为 <strong>0.93–0.98</strong>，本项目 0.952 处于合理可复现区间。
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 10: QUANTITATIVE TABLES & ABLATION ==================== -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">09 · 模块 E（二）· 模态互补总表与全阶段演进消融</span>
      <h2>逐缺陷互补表现与全阶段定量对比总表</h2>
      <div class="split-2" style="align-items:start;margin-top:6px">
        <div>
          <table class="data-table" style="margin-bottom:12px">
            <thead>
              <tr><th>缺陷类别（数量）</th><th class="num">FPFH-v2.1<br>纯 3D</th><th class="num">RGB-2B<br>纯 2D</th><th class="num">RGBD-Mean<br>均值融合</th><th class="num">RGBD-Max<br>取大融合</th></tr>
            </thead>
            <tbody>
              <tr class="hi"><td>bent 整体弯曲 (21)</td><td class="num"><strong>1.000</strong> (21)</td><td class="num">0.819 (11)</td><td class="num">1.000 (21)</td><td class="num">1.000 (21)</td></tr>
              <tr><td>cut 局部切口 (22)</td><td class="num">0.836 (14)</td><td class="num">0.952 (16)</td><td class="num">0.946 (19)</td><td class="num">0.916 (17)</td></tr>
              <tr><td>hole 表面孔洞 (22)</td><td class="num">0.827 (15)</td><td class="num">0.968 (16)</td><td class="num">0.937 (18)</td><td class="num">0.924 (17)</td></tr>
              <tr class="hi-teal"><td>thread 螺纹损伤 (22)</td><td class="num">0.615 (6)</td><td class="num"><strong>0.983</strong> (19)</td><td class="num">0.926 (16)</td><td class="num">0.937 (19)</td></tr>
            </tbody>
          </table>
          <img class="chart-img" src="{chart_ablation}" alt="消融实验柱状图">
        </div>
        <div>
          <table class="data-table">
            <thead>
              <tr>
                <th>里程碑方案（固定同一评测区域）</th>
                <th class="num">I-AUROC</th>
                <th class="num">I-AP</th>
                <th class="num">前景 P-AUROC</th>
                <th class="num">全图 P-AUROC</th>
                <th class="num">AUPRO</th>
                <th class="num">阈值 F1</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>v1 含背景微尺度基线（点数泄漏 1.0）</td><td class="num">0.495</td><td class="num">—</td><td class="num">0.581</td><td class="num">—</td><td class="num">—</td><td class="num">—</td></tr>
              <tr><td>XYZ-v2 主轴对齐坐标基线</td><td class="num">0.680</td><td class="num">0.908</td><td class="num">0.525</td><td class="num">0.872</td><td class="num">0.215</td><td class="num">0.355</td></tr>
              <tr><td>v2 基线（去背景 + 多尺度 + LOF）</td><td class="num">0.753</td><td class="num">0.933</td><td class="num">0.820</td><td class="num">0.915</td><td class="num">0.623</td><td class="num">0.525</td></tr>
              <tr><td>P1 纯三维（+3mm + 2px 边界 + p95）</td><td class="num">0.817</td><td class="num">0.952</td><td class="num">0.820</td><td class="num">0.912</td><td class="num">0.618</td><td class="num">0.767</td></tr>
              <tr><td>P2 纯二维（冻结 WRN50-2 前景外观）</td><td class="num">0.932</td><td class="num">0.984</td><td class="num">0.906</td><td class="num">0.925</td><td class="num">0.793</td><td class="num">0.832</td></tr>
              <tr class="hi"><td>P2 多模态 RGBD-2B-Max（交付主模型）</td><td class="num">0.944</td><td class="num">0.986</td><td class="num">0.924</td><td class="num">0.936</td><td class="num">0.827</td><td class="num">0.908</td></tr>
              <tr class="hi"><td>P2 多模态 RGBD-2B-Mean（均值融合）</td><td class="num">0.952</td><td class="num">0.989</td><td class="num">0.924</td><td class="num">0.936</td><td class="num">0.827</td><td class="num">0.908</td></tr>
            </tbody>
          </table>
          <p style="font-size:12.8px;color:var(--muted);line-height:1.62;margin-top:12px">
            注：融合模型在 87 帧缺陷件中成功拦截 <strong>74 帧（Recall 85.1%）</strong>，在 21 帧正常件中仅 <strong>2 例误报（Precision 97.4%）</strong>；相较初始 v2 基线，I-AUROC 提升 <strong>+19.9%</strong>，AUPRO 提升 <strong>+20.4%</strong>，F1 提升 <strong>+38.3%</strong>。
          </p>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 11: 5-CLASS SPECIMEN MATRIX ==================== -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">10 · 多模态实测定位矩阵</span>
      <h2>RGBD-2B 五类测试样本实测输出（统一色标 · 5/5 精准判别）</h2>
      <div class="matrix-5">
        {matrix_html}
      </div>
      <div style="margin-top:12px;padding-top:9px;border-top:1px solid var(--rule);display:flex;justify-content:space-between;gap:28px;font-size:12.8px;color:var(--body);line-height:1.55">
        <div><strong>三行图像依次对应</strong>：去背景前景输入 · 约两万余点密集三维异常点云 · 像素级等权融合热力图与深色真值轮廓（统一色标 <code>-0.30 ~ 5.50</code>）。</div>
        <div><strong>协同定位结论</strong>：3D 几何支路守住空间形变下限，2D 外观支路补齐亚毫米擦伤盲区，四类缺陷在统一阈值 <code>1.75</code> 下全部清晰检出。</div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 12: LIMITATIONS & SUMMARY ==================== -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">11 · 客观边界与项目总结</span>
      <h2>客观局限分析与核心成果总结</h2>
      <div class="split-even" style="margin-top:10px">
        <div class="end-card">
          <h3>客观边界与已知局限</h3>
          <ul class="clean-list">
            <li class="amber"><strong>单类别物理尺度适配</strong>：当前 FPFH 半径（3.2 / 9.5 mm）针对 ~8 cm 零件设定，跨尺度新类别或 3D 打印自采件需按物体尺寸缩放半径并用正常件重新建库。</li>
            <li class="crimson"><strong>残余误报与细微漏检</strong>：验证集 p95 阈值在 21 帧正常测试件上存在 2 例误报（Precision 97.4%），极轻微螺纹擦伤仍有 3/22 漏检。</li>
            <li><strong>外观支路的光照敏感性</strong>：2D 分支依赖冻结 ImageNet 表征，实拍部署需保持稳定均匀打光并保证零件放置于平整背景桌面。</li>
          </ul>
        </div>
        <div class="end-card teal">
          <h3>核心工作总结</h3>
          <ul class="clean-list">
            <li class="indigo"><strong>工程与防泄漏底座</strong>：五模块契约 10/10 校验通过，消除 72% 背景点数泄漏（点数基线 0.471），单帧端到端 &lt; 1 秒。</li>
            <li><strong>纯 3D 关键跃升（P1）</strong>：3×3 eigh 去背景 + 3 mm 滤波 + 2 px 遮挡边界抑制，纯 3D I-AUROC 达 <strong>0.817</strong>、F1 达 <strong>0.767</strong>。</li>
            <li class="crimson"><strong>多模态互补突破（P2）</strong>：引入零训练冻结 2D 外观分支并仅用正常验证集标定融合，最终达成 <strong>I-AUROC 0.952 / AUPRO 0.827 / F1 0.908</strong>。</li>
          </ul>
        </div>
      </div>
      <div class="next-demo-banner">
        <div><strong>现场交互演示入口</strong>：下一页集成实时扫描导入与五段式动画（结构光采图 → 三维点云生成 → 桌面背景剥离 → 双分支扫描 → 异常热力图），支持本机导入 <code>.tiff + .png</code> / <code>.ply</code> 实时推理，未启后端时可无缝演示内置实测样本。</div>
        <button id="jumpLiveBtn" type="button">进入现场演示台 →</button>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 13: LIVE 3D RECONSTRUCTION & HEATMAP DEMO ==================== -->
  <section class="slide">
    <div class="wrap">
      <div class="live-header">
        <div>
          <span class="sec-tag">12 · 现场实拍与三维重建交互演示</span>
          <h2 style="margin-bottom:0">现场扫描导入、点云生成动画与实时缺陷热力图</h2>
        </div>
        <div class="live-actions">
          <span class="srv-pill" id="srvBadge"><span class="srv-dot"></span><span id="srvText">检测本地服务中…</span></span>
          <input type="file" id="liveFileInput" multiple accept=".tif,.tiff,.png,.jpg,.jpeg,.ply,.pcd" style="display:none">
          <button class="btn-upload" id="btnPickFile" type="button">📂 从电脑选择文件并演示</button>
        </div>
      </div>

      <div class="live-grid">
        <div class="stage-card" id="stageDropZone">
          <div class="stage-canvas-wrap">
            <canvas id="liveStage"></canvas>
            <div class="stage-badge" id="stageBadge">阶段 1 / 5 · 结构光条纹采图</div>
            <div class="stage-hint">鼠标拖拽可 360° 旋转视角 · 也可直接将 .tiff/.png/.ply 拖入画布</div>
            <div class="stage-busy" id="stageBusy">正在执行前景净化与多模态模型推理（约 0.9 秒）…</div>
          </div>
          <div class="stage-controls">
            <div class="stage-steps" id="stageSteps">
              <button class="step-pill now" data-st="0" type="button">① 结构光采图</button>
              <button class="step-pill" data-st="1" type="button">② 点云生成</button>
              <button class="step-pill" data-st="2" type="button">③ 去桌面背景</button>
              <button class="step-pill" data-st="3" type="button">④ 双分支扫描</button>
              <button class="step-pill" data-st="4" type="button">⑤ 异常热力图</button>
            </div>
            <div class="stage-bar-row">
              <div class="preset-row">
                <button class="btn-soft" id="btnReplay" type="button">▶ 重播全流程</button>
                <button class="btn-soft" id="btnPause" type="button">⏸ 暂停</button>
              </div>
              <div class="preset-row" id="presetBtns">
                <span style="font-size:11.6px;color:var(--muted)">测试集实测样例：</span>
                <button class="btn-soft active" data-preset="0" type="button">螺纹 thread/000</button>
                <button class="btn-soft" data-preset="1" type="button">弯曲 bent/013</button>
                <button class="btn-soft" data-preset="2" type="button">孔洞 hole/000</button>
                <button class="btn-soft" data-preset="3" type="button">合格 good/000</button>
              </div>
            </div>
          </div>
        </div>

        <div class="live-panel">
          <div>
            <div class="panel-top">
              <div>
                <div class="panel-title" id="liveName">thread/000 · 螺纹损伤</div>
                <div class="panel-sub" id="liveSub">RGBD-2B · 2D 外观主导命中</div>
              </div>
              <span class="verdict-pill verdict-wait" id="liveVerdict">重建分析中…</span>
            </div>

            <div class="gauge-box" style="margin-top:10px">
              <div class="gauge-head">
                <span id="liveModeLbl">融合异常得分（阈值 τ = 1.753）</span>
                <strong id="liveScoreVal">—</strong>
              </div>
              <div class="gauge-track">
                <div class="gauge-fill" id="liveGaugeFill"></div>
                <div class="gauge-thr" id="liveGaugeThr" style="left:29%"></div>
              </div>
            </div>

            <div class="kv-mini" style="margin-top:10px">
              <div><span>3D 几何支路</span><strong id="kv3d">—</strong></div>
              <div><span>2D 外观支路</span><strong id="kv2d">—</strong></div>
              <div><span>前景 / 原始点数</span><strong id="kvPts">—</strong></div>
              <div><span>单帧推理耗时</span><strong id="kvMs">—</strong></div>
            </div>
          </div>

          <div class="panel-imgs">
            <figure>
              <img id="liveRgbImg" src="" alt="前景原图">
              <figcaption>去背景前景输入</figcaption>
            </figure>
            <figure>
              <img id="liveHeatImg" src="" alt="异常热力图" style="opacity:0.18;filter:grayscale(1)">
              <figcaption>统一色标异常热力图</figcaption>
            </figure>
          </div>

          <div class="live-toast" id="liveToast"></div>
          <div class="panel-note">
            <strong>导入格式兼容：</strong>多选 <code>xyz.tiff + rgb.png</code> 自动走完整 RGBD-2B 双分支；单选 <code>.tiff</code> 或 <code>.ply / .pcd</code> 自动识别单位并走 FPFH-v2.1 纯 3D 分支。真机联机请运行 <code>python -m app.live_server</code>。
          </div>
        </div>
      </div>
    </div>
  </section>

</div>

<nav class="corner-nav" aria-label="翻页">
  <button id="prevBtn" type="button">上一页</button>
  <span id="pageIndicator">1 / 13</span>
  <button id="nextBtn" type="button">下一页</button>
</nav>

<script>
(function() {{
  const HERO = {json.dumps(hero_cloud)};
  const LIVE_PRESETS = {json.dumps(live_presets)};
  const API_BASE = (location.protocol === 'http:' || location.protocol === 'https:')
    ? location.origin : 'http://127.0.0.1:8765';

  const slides = Array.from(document.querySelectorAll('.slide'));
  const indicator = document.getElementById('pageIndicator');
  let cur = 0;

  function go(idx) {{
    cur = (idx + slides.length) % slides.length;
    slides.forEach((s, i) => s.classList.toggle('active', i === cur));
    indicator.textContent = (cur + 1) + ' / ' + slides.length;
    if (cur === slides.length - 1) startLiveAnim(0);
  }}
  document.getElementById('prevBtn').addEventListener('click', () => go(cur - 1));
  document.getElementById('nextBtn').addEventListener('click', () => go(cur + 1));
  document.getElementById('jumpLiveBtn').addEventListener('click', () => go(slides.length - 1));
  window.addEventListener('keydown', e => {{
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(cur + 1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(cur - 1); }}
  }});

  function turboStop(t) {{
    let r, g, b;
    if (t < 0.25) {{
      const k = t / 0.25;
      r = 40 + k * 8; g = 60 + k * 105; b = 135 + k * 75;
    }} else if (t < 0.55) {{
      const k = (t - 0.25) / 0.30;
      r = 48 + k * 145; g = 165 + k * 42; b = 210 - k * 135;
    }} else if (t < 0.80) {{
      const k = (t - 0.55) / 0.25;
      r = 193 + k * 52; g = 207 - k * 100; b = 75 - k * 45;
    }} else {{
      const k = (t - 0.80) / 0.20;
      r = 245 - k * 55; g = 107 - k * 77; b = 30 - k * 10;
    }}
    return [r, g, b];
  }}

  /* ==================== SLIDE 1 HERO POINT CLOUD ==================== */
  const canvas = document.getElementById('heroCloud');
  const ctx = canvas.getContext('2d');
  let yaw = -0.52, pitch = 0.38, drag = false, lx = 0, ly = 0;
  canvas.addEventListener('pointerdown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
  window.addEventListener('pointermove', e => {{
    if (!drag) return;
    yaw += (e.clientX - lx) * 0.009;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - ly) * 0.009));
    lx = e.clientX; ly = e.clientY;
  }});
  window.addEventListener('pointerup', () => {{ drag = false; }});

  function colorStop(t, lum) {{
    const [r, g, b] = turboStop(t);
    const shade = 0.72 + 0.38 * lum;
    return `rgb(${{Math.min(255, Math.round(r * shade))}},${{Math.min(255, Math.round(g * shade))}},${{Math.min(255, Math.round(b * shade))}})`;
  }}

  function renderHero() {{
    if (cur === 0) {{
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 500, h = canvas.clientHeight || 390;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {{
        canvas.width = w * dpr; canvas.height = h * dpr;
      }}
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!drag) yaw += 0.0035;

      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const sc = Math.min(w, h) * 0.45;
      const proj = new Array(HERO.length);
      for (let i = 0; i < HERO.length; i++) {{
        const p = HERO[i];
        const x1 = p[0] * cy - p[2] * sy;
        const z1 = p[0] * sy + p[2] * cy;
        const y2 = p[1] * cp - z1 * sp;
        const z2 = p[1] * sp + z1 * cp;
        proj[i] = {{ x: w * 0.5 + x1 * sc, y: h * 0.5 + y2 * sc, z: z2, s: p[3], l: p[4] }};
      }}
      proj.sort((a, b) => a.z - b.z);
      for (let i = 0; i < proj.length; i++) {{
        const q = proj[i];
        const t = Math.max(0, Math.min(1, (q.s + 0.3) / 5.8));
        ctx.fillStyle = colorStop(t, q.l);
        const sz = t > 0.5 ? 3.2 : 2.6;
        ctx.fillRect(q.x - sz * 0.5, q.y - sz * 0.5, sz, sz);
      }}
    }}
    requestAnimationFrame(renderHero);
  }}
  renderHero();

  /* ==================== SLIDE 13 LIVE 5-STAGE RECONSTRUCTION ENGINE ==================== */
  const lCanvas = document.getElementById('liveStage');
  const lCtx = lCanvas.getContext('2d');
  const stageBadge = document.getElementById('stageBadge');
  const stageBusy = document.getElementById('stageBusy');
  const stepBtns = Array.from(document.querySelectorAll('#stageSteps .step-pill'));
  const presetBtns = Array.from(document.querySelectorAll('#presetBtns button'));
  const liveToast = document.getElementById('liveToast');
  const srvBadge = document.getElementById('srvBadge');
  const srvText = document.getElementById('srvText');

  const STAGE_NAMES = [
    '阶段 1 / 5 · 结构光条纹扫描采图',
    '阶段 2 / 5 · 二维像素向三维点云生长重建',
    '阶段 3 / 5 · 3×3 eigh 桌面背景剥离净化',
    '阶段 4 / 5 · 双分支特征扫描与阈值判别',
    '阶段 5 / 5 · 异常热力图定格（可拖拽 360° 检查）',
  ];
  // Stage time boundaries (seconds): [0..1.4, 1.4..3.3, 3.3..4.7, 4.7..6.1, 6.1+]
  const T_BOUNDS = [0.0, 1.4, 3.3, 4.7, 6.1, 999.0];

  let activeData = LIVE_PRESETS[0];
  let animT = 0.0;
  let animPaused = false;
  let lastTs = performance.now();
  let lYaw = 0.0, lPitch = 0.0, userOrbit = false, lDrag = false, lLx = 0, lLy = 0;
  let serverOnline = false;
  let lastWatchMtime = 0;

  function showToast(msg) {{
    if (!msg) {{ liveToast.classList.remove('show'); liveToast.textContent = ''; return; }}
    liveToast.textContent = msg;
    liveToast.classList.add('show');
  }}

  function setPanelForData(d) {{
    document.getElementById('liveName').textContent = d.name;
    document.getElementById('liveSub').textContent = `${{d.mode}} · ${{d.subtitle}}`;
    document.getElementById('liveModeLbl').textContent =
      `${{d.mode === 'RGBD-2B' ? '融合异常得分' : '纯 3D 异常得分'}}（阈值 τ = ${{d.threshold.toFixed(3)}}）`;
    document.getElementById('liveRgbImg').src = d.rgb_b64;
    document.getElementById('liveHeatImg').src = d.heat_b64;
    document.getElementById('kv3d').textContent = d.score_3d !== null ? d.score_3d.toFixed(3) : '—';
    document.getElementById('kv2d').textContent = d.score_2d !== null ? d.score_2d.toFixed(3) : '纯 3D 模式';
    document.getElementById('kvPts').textContent = `${{(d.n_fg / 1000).toFixed(1)}}k / ${{(d.n_raw / 1000).toFixed(1)}}k`;
    document.getElementById('kvMs').textContent = `${{Math.round(d.timing_ms)}} ms`;

    const maxScale = d.mode === 'RGBD-2B' ? Math.max(6.0, d.score_fused * 1.15) : Math.max(2.6, d.score_fused * 1.15);
    const thrPct = Math.min(92, Math.max(8, (d.threshold / maxScale) * 100));
    document.getElementById('liveGaugeThr').style.left = thrPct + '%';
  }}

  function updateTelemetryAtTime(t) {{
    const d = activeData;
    const vEl = document.getElementById('liveVerdict');
    const scEl = document.getElementById('liveScoreVal');
    const fillEl = document.getElementById('liveGaugeFill');
    const heatEl = document.getElementById('liveHeatImg');

    let stIdx = 4;
    for (let i = 0; i < 5; i++) {{
      if (t >= T_BOUNDS[i] && t < T_BOUNDS[i + 1]) {{ stIdx = i; break; }}
    }}
    stageBadge.textContent = STAGE_NAMES[stIdx];
    stepBtns.forEach((b, i) => {{
      b.classList.toggle('now', i === stIdx);
      b.classList.toggle('done', i < stIdx);
    }});

    if (t < T_BOUNDS[3]) {{
      vEl.className = 'verdict-pill verdict-wait';
      vEl.textContent = stIdx === 0 ? '采图中…' : (stIdx === 1 ? '重建点云…' : '去除桌面…');
      scEl.textContent = '—';
      fillEl.style.width = '0%';
      heatEl.style.opacity = '0.18';
      heatEl.style.filter = 'grayscale(1)';
    }} else {{
      const p4 = Math.min(1, (t - T_BOUNDS[3]) / (T_BOUNDS[4] - T_BOUNDS[3]));
      const curScore = d.score_fused * p4;
      const maxScale = d.mode === 'RGBD-2B' ? Math.max(6.0, d.score_fused * 1.15) : Math.max(2.6, d.score_fused * 1.15);
      const pct = Math.max(2, Math.min(100, (curScore / maxScale) * 100));
      scEl.textContent = curScore.toFixed(3);
      fillEl.style.width = pct + '%';
      fillEl.style.background = curScore > d.threshold ? '#D1493B' : '#2A9D8F';
      heatEl.style.opacity = String(0.25 + 0.75 * p4);
      heatEl.style.filter = p4 > 0.85 ? 'none' : `grayscale(${{(1 - p4).toFixed(2)}})`;
      if (p4 > 0.65) {{
        vEl.className = d.verdict === 'NG' ? 'verdict-pill verdict-ng' : 'verdict-pill verdict-ok';
        vEl.textContent = d.verdict === 'NG' ? 'NG · 检出缺陷' : 'OK · 合格通过';
      }} else {{
        vEl.className = 'verdict-pill verdict-wait';
        vEl.textContent = '特征比对中…';
      }}
    }}
  }}

  function startLiveAnim(fromStage) {{
    animT = T_BOUNDS[fromStage] + (fromStage === 4 ? 0.35 : 0.0);
    animPaused = false;
    userOrbit = false;
    document.getElementById('btnPause').textContent = '⏸ 暂停';
    setPanelForData(activeData);
    updateTelemetryAtTime(animT);
  }}

  window._demoJump = function(st) {{
    const k = Math.max(0, Math.min(4, st));
    const snap = [0.70, 2.35, 4.05, 5.45, 6.80][k];
    animT = snap;
    animPaused = true;
    userOrbit = false;
    document.getElementById('btnPause').textContent = '▶ 继续';
    setPanelForData(activeData);
    updateTelemetryAtTime(animT);
  }};

  stepBtns.forEach(b => b.addEventListener('click', () => {{
    const st = parseInt(b.dataset.st, 10);
    startLiveAnim(st);
  }}));
  document.getElementById('btnReplay').addEventListener('click', () => startLiveAnim(0));
  document.getElementById('btnPause').addEventListener('click', () => {{
    animPaused = !animPaused;
    document.getElementById('btnPause').textContent = animPaused ? '▶ 继续' : '⏸ 暂停';
  }});
  presetBtns.forEach(b => b.addEventListener('click', () => {{
    const idx = parseInt(b.dataset.preset, 10);
    presetBtns.forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    activeData = LIVE_PRESETS[idx];
    showToast('');
    startLiveAnim(0);
  }}));

  lCanvas.addEventListener('pointerdown', e => {{ lDrag = true; userOrbit = true; lLx = e.clientX; lLy = e.clientY; }});
  window.addEventListener('pointermove', e => {{
    if (!lDrag) return;
    lYaw += (e.clientX - lLx) * 0.0085;
    lPitch = Math.max(-1.25, Math.min(1.25, lPitch + (e.clientY - lLy) * 0.0085));
    lLx = e.clientX; lLy = e.clientY;
  }});
  window.addEventListener('pointerup', () => {{ lDrag = false; }});

  function smoothstep(a, b, x) {{
    const u = Math.max(0, Math.min(1, (x - a) / Math.max(b - a, 1e-5)));
    return u * u * (3 - 2 * u);
  }}

  function renderLiveStage(now) {{
    const dt = Math.min(0.05, (now - lastTs) / 1000.0);
    lastTs = now;
    if (cur === slides.length - 1) {{
      if (!animPaused) {{
        animT += dt;
        updateTelemetryAtTime(animT);
      }}
      const d = activeData;
      const dpr = window.devicePixelRatio || 1;
      const w = lCanvas.clientWidth || 720, h = lCanvas.clientHeight || 418;
      if (lCanvas.width !== w * dpr || lCanvas.height !== h * dpr) {{
        lCanvas.width = w * dpr; lCanvas.height = h * dpr;
      }}
      lCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      lCtx.clearRect(0, 0, w, h);

      // Subtle architectural grid background
      lCtx.strokeStyle = 'rgba(29, 53, 87, 0.055)';
      lCtx.lineWidth = 1;
      for (let gx = 0; gx < w; gx += 36) {{
        lCtx.beginPath(); lCtx.moveTo(gx, 0); lCtx.lineTo(gx, h); lCtx.stroke();
      }}
      for (let gy = 0; gy < h; gy += 36) {{
        lCtx.beginPath(); lCtx.moveTo(0, gy); lCtx.lineTo(w, gy); lCtx.stroke();
      }}

      // Stage parameters
      const p1 = smoothstep(T_BOUNDS[0], T_BOUNDS[1], animT); // fringe sweep
      const p2 = smoothstep(T_BOUNDS[1], T_BOUNDS[2], animT); // Z extrusion + camera tilt
      const p3 = smoothstep(T_BOUNDS[2], T_BOUNDS[3], animT); // table background fall-away
      const p4 = smoothstep(T_BOUNDS[3], T_BOUNDS[4], animT); // scan wave RGB -> heatmap

      if (!userOrbit) {{
        if (animT < T_BOUNDS[4]) {{
          lYaw = -0.58 * p2;
          lPitch = 0.56 * p2;
        }} else {{
          const spin = (animT - T_BOUNDS[4]) * 0.24;
          lYaw = -0.58 + Math.sin(spin) * 0.42;
          lPitch = 0.56 + Math.cos(spin * 0.7) * 0.12;
        }}
      }}

      const cy = Math.cos(lYaw), sy = Math.sin(lYaw);
      const cp = Math.cos(lPitch), sp = Math.sin(lPitch);
      const sc = Math.min(w, h) * 0.365 * (0.94 + 0.08 * p3);
      const cx0 = w * 0.5, cy0 = h * 0.54;

      const proj = [];
      // 1. Background table points (fade & sink during Stage 3)
      const bgAlpha = 1.0 - p3;
      if (bgAlpha > 0.02 && d.bg_pts.length) {{
        const bgDrop = p3 * 0.42;
        for (let i = 0; i < d.bg_pts.length; i++) {{
          const p = d.bg_pts[i];
          const px = p[0], py = p[1], pz = p[2] * p2 - bgDrop;
          const x1 = px * cy - pz * sy;
          const z1 = px * sy + pz * cy;
          const y2 = py * cp - z1 * sp;
          const z2 = py * sp + z1 * cp;
          let r = p[3], g = p[4], b = p[5];
          if (animT < T_BOUNDS[1]) {{
            // Structured-light fringe overlay
            const waveX = -1.45 + 2.9 * p1;
            const dist = Math.abs(px - waveX);
            if (dist < 0.36) {{
              const stripe = 0.5 + 0.5 * Math.sin(px * 44.0 + p1 * 18.0);
              const env = (1.0 - dist / 0.36) * 0.55;
              r = r * (1 - env) + (35 + 210 * stripe) * env;
              g = g * (1 - env) + (115 + 135 * stripe) * env;
              b = b * (1 - env) + (165 + 85 * stripe) * env;
            }}
          }} else if (p3 > 0.01) {{
            // Desaturate table points as they separate
            const gr = 148;
            r = r * (1 - p3) + gr * p3;
            g = g * (1 - p3) + gr * p3;
            b = b * (1 - p3) + gr * p3;
          }}
          proj.push({{ x: cx0 + x1 * sc, y: cy0 + y2 * sc, z: z2, r, g, b, a: bgAlpha * 0.82, sz: 2.3 }});
        }}
      }}

      // 2. Foreground object points
      const scanX = -1.15 + 2.35 * p4;
      for (let i = 0; i < d.fg_pts.length; i++) {{
        const p = d.fg_pts[i];
        const px = p[0], py = p[1];
        // Staggered wave extrusion during Stage 2
        const localGrow = smoothstep(0.0, 0.72, p2 * 1.28 - (px + 0.9) * 0.16);
        const pz = p[2] * localGrow;

        const x1 = px * cy - pz * sy;
        const z1 = px * sy + pz * cy;
        const y2 = py * cp - z1 * sp;
        const z2 = py * sp + z1 * cp;

        let r = p[3], g = p[4], b = p[5];
        if (animT < T_BOUNDS[1]) {{
          const waveX = -1.45 + 2.9 * p1;
          const dist = Math.abs(px - waveX);
          if (dist < 0.38) {{
            const stripe = 0.5 + 0.5 * Math.sin(px * 48.0 + p1 * 20.0);
            const env = (1.0 - dist / 0.38) * 0.65;
            r = r * (1 - env) + (30 + 220 * stripe) * env;
            g = g * (1 - env) + (140 + 115 * stripe) * env;
            b = b * (1 - env) + (195 + 60 * stripe) * env;
          }}
        }} else if (animT >= T_BOUNDS[3]) {{
          const ht = p[6] * 0.001;
          const [hr, hg, hb] = turboStop(ht);
          const blend = smoothstep(px - 0.14, px + 0.14, scanX);
          const band = Math.exp(-Math.pow((px - scanX) / 0.065, 2));
          // Blend natural RGB -> rich heatmap color (with subtle shading from original luminance)
          const lum = 0.68 + 0.34 * ((r * 0.3 + g * 0.59 + b * 0.11) / 255.0);
          r = r * (1 - blend) + Math.min(255, hr * lum) * blend + band * 75;
          g = g * (1 - blend) + Math.min(255, hg * lum) * blend + band * 120;
          b = b * (1 - blend) + Math.min(255, hb * lum) * blend + band * 110;
        }}
        const sz = (animT >= T_BOUNDS[3] && p[6] > 550) ? 3.5 : 3.05;
        proj.push({{ x: cx0 + x1 * sc, y: cy0 + y2 * sc, z: z2, r: Math.min(255, r), g: Math.min(255, g), b: Math.min(255, b), a: 1.0, sz }});
      }}

      proj.sort((a, b) => a.z - b.z);
      for (let i = 0; i < proj.length; i++) {{
        const q = proj[i];
        lCtx.fillStyle = q.a < 0.99
          ? `rgba(${{q.r | 0}},${{q.g | 0}},${{q.b | 0}},${{q.a.toFixed(2)}})`
          : `rgb(${{q.r | 0}},${{q.g | 0}},${{q.b | 0}})`;
        lCtx.fillRect(q.x - q.sz * 0.5, q.y - q.sz * 0.5, q.sz, q.sz);
      }}

      // Crisp 2D structured-light projector beam during Stage 1 (top-down flat plane)
      if (animT < T_BOUNDS[1]) {{
        const lxPos = cx0 + (-1.35 + 2.7 * p1) * sc;
        lCtx.strokeStyle = 'rgba(42, 157, 143, 0.55)';
        lCtx.lineWidth = 2;
        lCtx.beginPath();
        lCtx.moveTo(lxPos, 32);
        lCtx.lineTo(lxPos, h - 26);
        lCtx.stroke();
      }}
    }}
    requestAnimationFrame(renderLiveStage);
  }}
  setPanelForData(activeData);
  updateTelemetryAtTime(0);
  requestAnimationFrame(renderLiveStage);

  /* ==================== LIVE SERVER HEALTH, UPLOAD & WATCH ==================== */
  async function checkServer() {{
    try {{
      const res = await fetch(API_BASE + '/api/health', {{ cache: 'no-store' }});
      if (!res.ok) throw new Error('bad');
      const j = await res.json();
      if (j && j.ok) {{
        serverOnline = true;
        srvBadge.classList.add('online');
        srvText.textContent = j.watch_dir
          ? '本地推理已连接 · 自动监听拍照目录'
          : '本地推理服务已连接（支持导入新扫描）';
        return;
      }}
    }} catch (_e) {{}}
    serverOnline = false;
    srvBadge.classList.remove('online');
    srvText.textContent = '离线演示模式（启动 live_server 可导入新文件）';
  }}
  checkServer();
  setInterval(checkServer, 6000);

  // Poll camera watch folder when on Slide 13 and server is online
  setInterval(async () => {{
    if (!serverOnline || cur !== slides.length - 1) return;
    try {{
      const res = await fetch(API_BASE + '/api/latest', {{ cache: 'no-store' }});
      if (!res.ok) return;
      const j = await res.json();
      if (j && j.ok && j.payload && j.payload.watch_mtime && j.payload.watch_mtime > lastWatchMtime) {{
        lastWatchMtime = j.payload.watch_mtime;
        activeData = j.payload;
        presetBtns.forEach(x => x.classList.remove('active'));
        showToast('');
        startLiveAnim(0);
      }}
    }} catch (_e) {{}}
  }}, 1800);

  async function handleFileList(fileList) {{
    if (!fileList || !fileList.length) return;
    await checkServer();
    if (!serverOnline) {{
      showToast('未检测到本地推理服务（127.0.0.1:8765）。请在终端运行：python -m app.live_server 后重试上传；当前可点击下方测试集样例直接演示五段式动画。');
      return;
    }}
    showToast('');
    stageBusy.classList.add('show');
    try {{
      const fd = new FormData();
      for (const f of fileList) fd.append('files', f, f.name);
      const res = await fetch(API_BASE + '/api/infer', {{ method: 'POST', body: fd }});
      const j = await res.json();
      if (!res.ok || !j.ok) throw new Error((j && j.error) || '推理失败');
      activeData = j.payload;
      presetBtns.forEach(x => x.classList.remove('active'));
      startLiveAnim(0);
    }} catch (err) {{
      showToast('导入推理出错：' + (err.message || err));
    }} finally {{
      stageBusy.classList.remove('show');
    }}
  }}

  const fileInput = document.getElementById('liveFileInput');
  document.getElementById('btnPickFile').addEventListener('click', () => {{
    fileInput.value = '';
    fileInput.click();
  }});
  fileInput.addEventListener('change', e => handleFileList(e.target.files));

  const dropZone = document.getElementById('stageDropZone');
  dropZone.addEventListener('dragover', e => {{ e.preventDefault(); dropZone.classList.add('dragover'); }});
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', e => {{
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files) handleFileList(e.dataTransfer.files);
  }});

  // Initial URL hash navigation (supports #s1..#s13 and #s13-st0..#s13-st4)
  const mHash = location.hash.match(/^#s?(\\d+)(?:-st(\\d))?$/);
  if (mHash) {{
    go(parseInt(mHash[1], 10) - 1);
    if (mHash[2] !== undefined) window._demoJump(parseInt(mHash[2], 10));
  }}
}})();
</script>
</body>
</html>
"""
    out_path = ROOT / "presentation" / "3D_Preview.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
