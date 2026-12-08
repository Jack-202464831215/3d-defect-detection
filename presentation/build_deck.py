"""Build a data-rich, humanistic academic HTML slide deck with real intermediate outputs & plots.

Run from project root:
    python presentation/build_deck.py
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detector.model import Detector                                           # noqa: E402
from features.cache import cached_features                                    # noqa: E402
from features.descriptors import FeatureConfig, estimate_normals              # noqa: E402
from preprocessing.annotations import load_test_ground_truth                  # noqa: E402
from preprocessing.mvtec import discover_scans, load_sample                   # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PAPER_HEX = "#F7F5F0"
PAPER_RGB = np.array([247, 245, 240], dtype=np.float32)

# Rich scientific publication palette
C_INDIGO = "#1D3557"
C_BLUE = "#3A6EA5"
C_TEAL = "#2A9D8F"
C_AMBER = "#E09F3E"
C_CRIMSON = "#D1493B"
C_PLUM = "#6D597A"
C_SLATE = "#5C677D"
C_INK = "#22211E"
C_RULE = "#D8D3C8"


def _fig_to_b64(fig, dpi: int = 160, fmt: str = "png") -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor=PAPER_HEX)
    plt.close(fig)
    raw = buf.getvalue()
    if fmt == "jpeg":
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _arr_to_b64(rgb_arr: np.ndarray, size: tuple[int, int] | None = None, fmt: str = "png", quality: int = 88) -> str:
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


def _crop_bbox(mask: np.ndarray, pad: int = 18) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    h, w = mask.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    # Make square crop for uniform plates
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
    # Map (-1..1) normals to vivid scientific RGB
    n_rgb = np.zeros_like(normals)
    n_rgb[:, 0] = (normals[:, 0] * 0.5 + 0.5) * 235 + 10
    n_rgb[:, 1] = (-normals[:, 1] * 0.5 + 0.5) * 225 + 15
    n_rgb[:, 2] = (np.clip(normals[:, 2], 0, 1) * 0.75 + 0.25) * 245
    pix = sample.pixel_index[valid]
    flat = nmap.reshape(-1, 3)
    keep_pix = clean_m.ravel()[pix]
    flat[pix[keep_pix]] = n_rgb[valid][keep_pix]
    res = np.clip(nmap, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_fpfh_pca_rgb(sample, feat_arr: np.ndarray, valid_mask: np.ndarray,
                         crop: tuple[slice, slice] | None = None) -> np.ndarray:
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    out = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    rows = np.flatnonzero(valid_mask)
    pca = PCA(n_components=3, random_state=0)
    proj = pca.fit_transform(feat_arr[rows][:, :66])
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
    # Rich scientific colormap: Slate Indigo -> Teal/Amber -> Bright Crimson/Gold blended lightly with RGB relief
    cmap = plt.get_cmap("turbo")
    heat_rgb = cmap(0.08 + 0.86 * t)[..., :3] * 255.0
    lum = sample.rgb.astype(np.float32).mean(axis=2, keepdims=True) / 255.0
    blended = heat_rgb * (0.78 + 0.28 * lum)

    canvas = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    canvas[show] = np.clip(blended[show], 0, 255)

    if gt_mask is not None and np.any(gt_mask):
        dil = ndimage.binary_dilation(gt_mask, iterations=2)
        ero = ndimage.binary_erosion(gt_mask, iterations=1)
        ring = dil & (~ero)
        # Crisp white halo + deep cyan-white contour for contrast against turbo
        halo = ndimage.binary_dilation(ring, iterations=1) & (~ring)
        canvas[halo] = np.array([255, 255, 255], dtype=np.float32)
        canvas[ring] = np.array([15, 25, 35], dtype=np.float32)

    res = np.clip(canvas, 0, 255).astype(np.uint8)
    return res[crop[0], crop[1]] if crop else res


def _render_dense_3d_cloud(sample, point_scores: np.ndarray, vmin: float = 0.85, vmax: float = 1.95) -> str:
    """Render ALL ~23,000 3D points cleanly shaded with Matplotlib 3D onto #F7F5F0."""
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
    """Pack 7,500 shaded 3D points with RGB brightness + anomaly score for a complete, solid Slide 1 3D view."""
    clean_m = _keep_largest_cc_mask(sample.input_valid_mask)
    keep = clean_m.ravel()[sample.pixel_index]
    pts = sample.points[keep]
    sc = np.nan_to_num(point_scores[keep], nan=1.0)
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


def _make_point_count_chart(raw_eval_path: Path, v2_eval: dict) -> str:
    """Real histogram comparing raw point counts vs clean foreground point counts across 108 test scans."""
    raw_d = json.loads(raw_eval_path.read_text(encoding="utf-8"))
    raw_good = [r["n_points"] / 1000.0 for r in raw_d["rows"] if not r["is_anomaly"]]
    raw_anom = [r["n_points"] / 1000.0 for r in raw_d["rows"] if r["is_anomaly"]]

    v2_rows = v2_eval["main_results"]["fpfh_v2"]["rows"]
    fg_good = [r["n_points"] / 1000.0 for r in v2_rows if not r["is_anomaly"]]
    fg_anom = [r["n_points"] / 1000.0 for r in v2_rows if r["is_anomaly"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1), dpi=160, facecolor=PAPER_HEX)
    for ax in (ax1, ax2):
        ax.set_facecolor(PAPER_HEX)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#99948A")
        ax.spines["bottom"].set_color("#99948A")
        ax.grid(axis="y", alpha=0.25, color="#B8B2A6")

    ax1.hist(raw_anom, bins=14, color=C_CRIMSON, alpha=0.72, label="异常样本")
    ax1.hist(raw_good, bins=10, color=C_INDIGO, alpha=0.78, label="合格样本")
    ax1.set_title("去背景前：桌面取景差异造成完全分离", fontsize=10.5, color=C_INK, pad=8)
    ax1.set_xlabel("单帧有效点数 / 千点", fontsize=9.5, color=C_INK)
    ax1.set_ylabel("测试集帧数", fontsize=9.5, color=C_INK)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.hist(fg_anom, bins=14, color=C_TEAL, alpha=0.72, label="异常样本")
    ax2.hist(fg_good, bins=10, color=C_INDIGO, alpha=0.78, label="合格样本")
    ax2.set_title("SVD 平面精修去背景后：两类点数完全重合", fontsize=10.5, color=C_INK, pad=8)
    ax2.set_xlabel("单帧前景点数 / 千点", fontsize=9.5, color=C_INK)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout(pad=1.1)
    return _fig_to_b64(fig, dpi=160)


def _make_prep_3steps(scan_ref) -> tuple[str, str, str]:
    """3 real output plates: Raw Depth -> Simple 3pt RANSAC -> SVD Refined + Silhouette Clean."""
    s_raw = load_sample(scan_ref, "m", foreground=False)
    z_map = np.full(s_raw.image_shape, np.nan, dtype=np.float32)
    z_map.flat[s_raw.pixel_index] = s_raw.points[:, 2]
    lo, hi = np.nanpercentile(z_map, 2), np.nanpercentile(z_map, 98)
    cmap = plt.get_cmap("viridis")
    raw_vis = np.broadcast_to(PAPER_RGB, s_raw.rgb.shape).copy()
    v = np.isfinite(z_map)
    raw_vis[v] = cmap(np.clip((hi - z_map[v]) / max(hi - lo, 1e-6), 0, 1))[:, :3] * 255.0

    # Simple 1.5mm unrefined RANSAC (showing corner tabletop residue!)
    from app.reference.a_mvtec_reader import remove_background_plane
    keep_simple = remove_background_plane(s_raw.points, thresh=0.0015, seed=0)
    simple_vis = np.broadcast_to(PAPER_RGB, s_raw.rgb.shape).copy()
    pix_s = s_raw.pixel_index[keep_simple]
    simple_vis.reshape(-1, 3)[pix_s] = s_raw.rgb.reshape(-1, 3)[pix_s] * 0.75 + np.array([60, 20, 15]) * 0.25

    s_fg = load_sample(scan_ref, "m", foreground=True)
    clean_vis = _render_fg_rgb(s_fg)
    return _arr_to_b64(raw_vis, (240, 240)), _arr_to_b64(simple_vis, (240, 240)), _arr_to_b64(clean_vis, (240, 240))


def _make_lof_bank_chart(det: Detector) -> str:
    """Real distribution of self-5NN local scale across the 25,000 normal bank vectors."""
    scales = det._bank_scale
    fig, ax = plt.subplots(figsize=(4.5, 2.55), dpi=160, facecolor=PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    n, bins, patches = ax.hist(scales, bins=42, color=C_INDIGO, alpha=0.82, edgecolor=PAPER_HEX, linewidth=0.4)
    for b, p in zip(bins[:-1], patches):
        if b > 0.20:
            p.set_facecolor(C_AMBER)
        if b > 0.27:
            p.set_facecolor(C_CRIMSON)
    ax.axvline(det._scale_floor, color=C_TEAL, ls="--", lw=1.5, label=f"中位基准 {det._scale_floor:.3f}")
    ax.set_title("正常特征库内部各部位局部散度实测分布", fontsize=10, color=C_INK, pad=6)
    ax.set_xlabel("库特征自身五近邻平均距离 · 左端对应平坦盖面，右端对应复杂螺纹", fontsize=8.5, color=C_INK)
    ax.set_ylabel("库特征条数", fontsize=8.5, color=C_INK)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout(pad=0.6)
    return _fig_to_b64(fig, dpi=160)


def _make_roc_and_scatter_charts(v2_eval: dict, raw_eval_path: Path) -> tuple[str, str]:
    """Real ROC comparison curve + real 23 val & 108 test score strip/box chart."""
    fpfh_res = v2_eval["main_results"]["fpfh_v2"]
    xyz_res = v2_eval["main_results"]["xyz_v2"]
    raw_d = json.loads(raw_eval_path.read_text(encoding="utf-8"))

    y_f = np.array([r["is_anomaly"] for r in fpfh_res["rows"]], dtype=bool)
    s_f = np.array([r["image_score"] for r in fpfh_res["rows"]], dtype=float)
    s_x = np.array([r["image_score"] for r in xyz_res["rows"]], dtype=float)
    s_n = -np.array([r["n_points"] for r in fpfh_res["rows"]], dtype=float)
    y_old = np.array([r["is_anomaly"] for r in raw_d["rows"]], dtype=bool)
    s_old = np.array([r["score_fpfh"] for r in raw_d["rows"]], dtype=float)

    fig1, ax1 = plt.subplots(figsize=(4.6, 3.4), dpi=160, facecolor=PAPER_HEX)
    ax1.set_facecolor(PAPER_HEX)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for y_arr, s_arr, label, col, lw, ls in [
        (y_f, s_f, f"多尺度 FPFH + LOF 主方法  {fpfh_res['image_metrics']['i_auroc']:.3f}", C_CRIMSON, 2.3, "-"),
        (y_f, s_x, f"主轴对齐 XYZ 坐标基线  {xyz_res['image_metrics']['i_auroc']:.3f}", C_INDIGO, 1.8, "-"),
        (y_old, s_old, "初始含背景 FPFH 基线  0.495", C_PLUM, 1.4, "--"),
        (y_f, s_n, "去背景后有效点数基线  0.473", C_TEAL, 1.4, ":"),
    ]:
        fpr, tpr, _ = roc_curve(y_arr, s_arr)
        ax1.plot(fpr, tpr, label=label, color=col, lw=lw, ls=ls)
    ax1.plot([0, 1], [0, 1], color="#B0AAA0", lw=0.9, ls="--")
    ax1.set_title("测试集整件异常检测 ROC 曲线实测对比", fontsize=10.5, color=C_INK, pad=8)
    ax1.set_xlabel("假阳性率 FPR", fontsize=9.5)
    ax1.set_ylabel("真阳性率 TPR", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax1.grid(alpha=0.25)
    fig1.tight_layout(pad=0.8)

    # Chart 2: Strip + Boxplot across validation/good + 5 test groups with frozen threshold line
    val_thr = fpfh_res["validation_thresholds"]["image_threshold"]
    groups = ["good", "bent", "cut", "hole", "thread"]
    labels_zh = ["测试合格", "整体弯曲", "局部切口", "表面孔洞", "螺纹损伤"]
    colors_g = [C_TEAL, C_CRIMSON, "#D96B27", C_AMBER, C_PLUM]

    fig2, ax2 = plt.subplots(figsize=(5.2, 3.4), dpi=160, facecolor=PAPER_HEX)
    ax2.set_facecolor(PAPER_HEX)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    rng = np.random.default_rng(3)
    data_g = [[r["image_score"] for r in fpfh_res["rows"] if r["defect"] == g] for g in groups]
    bp = ax2.boxplot(data_g, positions=range(len(groups)), widths=0.42, patch_artist=True,
                     showfliers=False, medianprops=dict(color=C_INK, lw=1.6))
    for patch, col in zip(bp["boxes"], colors_g):
        patch.set_facecolor(col)
        patch.set_alpha(0.30)
        patch.set_edgecolor(col)
    for i, (vals, col) in enumerate(zip(data_g, colors_g)):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=col, s=22, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3)

    ax2.axhline(val_thr, color=C_INDIGO, ls="--", lw=1.6, label=f"验证集锁定阈值 {val_thr:.3f}  测试合格件零误报")
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels(labels_zh, fontsize=9.2)
    ax2.set_ylabel("整件异常得分", fontsize=9.5)
    ax2.set_title("测试集五类样本真实得分分布与验证集阈值线", fontsize=10.5, color=C_INK, pad=8)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout(pad=0.8)
    return _fig_to_b64(fig1, dpi=160), _fig_to_b64(fig2, dpi=160)


def _make_ablation_bar_chart(v2_eval: dict) -> str:
    """Grouped bar chart of all ablation stages across I-AUROC, FG P-AUROC, and AUPRO@0.30."""
    abl = {a["name"]: a for a in v2_eval["ablations"]}
    stages = [
        ("初始含背景\n微尺度基线", 0.4948, 0.5810, 0.2500),
        ("去背景 +\n1NN最大值", abl["Ablation-FG-only (v2 FG + v1 1.49mm FPFH + 1NN Max)"]["image_metrics"]["i_auroc"],
         abl["Ablation-FG-only (v2 FG + v1 1.49mm FPFH + 1NN Max)"]["pixel_metrics"]["p_auroc_fg"],
         abl["Ablation-FG-only (v2 FG + v1 1.49mm FPFH + 1NN Max)"]["pixel_metrics"]["aupro_30_fg"]),
        ("主轴对齐\nXYZ基线", v2_eval["main_results"]["xyz_v2"]["image_metrics"]["i_auroc"],
         v2_eval["main_results"]["xyz_v2"]["pixel_metrics"]["p_auroc_fg"],
         v2_eval["main_results"]["xyz_v2"]["pixel_metrics"]["aupro_30_fg"]),
        ("多尺度特征\n无LOF归一化", abl["Ablation-Detector-5NN-NoLOF-Top64"]["image_metrics"]["i_auroc"],
         abl["Ablation-Detector-5NN-NoLOF-Top64"]["pixel_metrics"]["p_auroc_fg"],
         abl["Ablation-Detector-5NN-NoLOF-Top64"]["pixel_metrics"]["aupro_30_fg"]),
        ("纯多尺度\n无空间约束", abl["Ablation-PureMultiScale-3.2+9.5mm-NoPos (D=66)"]["image_metrics"]["i_auroc"],
         abl["Ablation-PureMultiScale-3.2+9.5mm-NoPos (D=66)"]["pixel_metrics"]["p_auroc_fg"],
         abl["Ablation-PureMultiScale-3.2+9.5mm-NoPos (D=66)"]["pixel_metrics"]["aupro_30_fg"]),
        ("完整方案\n多尺度+空间+LOF", v2_eval["main_results"]["fpfh_v2"]["image_metrics"]["i_auroc"],
         v2_eval["main_results"]["fpfh_v2"]["pixel_metrics"]["p_auroc_fg"],
         v2_eval["main_results"]["fpfh_v2"]["pixel_metrics"]["aupro_30_fg"]),
    ]

    x = np.arange(len(stages))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.15), dpi=160, facecolor=PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    b1 = ax.bar(x - w, [s[1] for s in stages], width=w, color=C_INDIGO, label="整件 I-AUROC")
    b2 = ax.bar(x,     [s[2] for s in stages], width=w, color=C_TEAL,   label="前景像素 P-AUROC")
    b3 = ax.bar(x + w, [s[3] for s in stages], width=w, color=C_CRIMSON, label="区域重叠 AUPRO@0.30")
    ax.axhline(0.5, color="#99948A", ls=":", lw=1.0)
    ax.set_ylim(0.15, 0.94)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.3)
    ax.set_ylabel("指标得分", fontsize=9.2)
    ax.set_title("各模块改进带来的三项核心指标递进变化", fontsize=10.5, color=C_INK, pad=8)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    for bars in (b1, b2):
        for rect in bars[-1:]:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                    f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_INK)
    fig.tight_layout(pad=0.7)
    return _fig_to_b64(fig, dpi=160)


def main() -> int:
    scans, issues = discover_scans(ROOT / "data" / "raw", "cable_gland")
    if issues:
        raise ValueError("\n".join(issues))

    v2_eval = json.loads((ROOT / "docs" / "results" / "formal_eval_v2.json").read_text(encoding="utf-8"))
    raw_eval_path = ROOT / "docs" / "results" / "cable_gland_eval.json"

    pilot = json.loads((ROOT / "models" / "fpfh_v2_pilot.json").read_text(encoding="utf-8"))
    cfg_dict = dict(pilot["trials"][1]["config"])
    if isinstance(cfg_dict.get("viewpoint_m"), list):
        cfg_dict["viewpoint_m"] = tuple(cfg_dict["viewpoint_m"])
    fpfh_cfg = FeatureConfig(**cfg_dict)
    det = Detector.load(ROOT / "models" / "fpfh_v2_model.npz")
    # Also construct a no-LOF detector sharing the exact same bank to render real Before-LOF vs After-LOF heatmaps!
    det_nolof = Detector(det.bank, {**det.metadata, "local_scale_norm": False})
    cache_dir = ROOT / "outputs" / "ab" / "cache"

    # 1. Pipeline intermediate outputs on test/cut/004
    cut_ref = next(r for r in scans if r.split == "test" and r.group == "cut" and r.xyz_path.stem == "004")
    s_cut_raw = load_sample(cut_ref, "m", foreground=False)
    s_cut = load_sample(cut_ref, "m", foreground=True)
    cut_crop = _crop_bbox(_keep_largest_cc_mask(s_cut.input_valid_mask), pad=16)
    f_cut, _ = cached_features(s_cut, fpfh_cfg, cache_dir)
    p_cut = det.predict(s_cut, f_cut)
    p_cut_nolof = det_nolof.predict(s_cut, f_cut)
    gt_cut = load_test_ground_truth(cut_ref, s_cut.image_shape)

    z_raw = np.full(s_cut_raw.image_shape, np.nan, dtype=np.float32)
    z_raw.flat[s_cut_raw.pixel_index] = s_cut_raw.points[:, 2]
    zlo, zhi = np.nanpercentile(z_raw, 2), np.nanpercentile(z_raw, 98)
    raw_depth_rgb = np.broadcast_to(PAPER_RGB, s_cut_raw.rgb.shape).copy()
    vm = np.isfinite(z_raw)
    raw_depth_rgb[vm] = plt.get_cmap("viridis")(np.clip((zhi - z_raw[vm]) / max(zhi - zlo, 1e-6), 0, 1))[:, :3] * 255.0

    pipe_imgs = {
        "raw": _arr_to_b64(raw_depth_rgb, (200, 200), fmt="jpeg"),
        "fg": _arr_to_b64(_render_fg_rgb(s_cut, cut_crop), (200, 200), fmt="jpeg"),
        "norm": _arr_to_b64(_render_normal_rgb(s_cut, 0.0028, cut_crop), (200, 200), fmt="jpeg"),
        "fpfh": _arr_to_b64(_render_fpfh_pca_rgb(s_cut, f_cut.features, f_cut.feature_valid_mask, cut_crop), (200, 200), fmt="jpeg"),
        "raw_knn": _arr_to_b64(_render_heatmap_rich(s_cut, p_cut_nolof["score_map"], None, vmin=0.08, vmax=0.34, crop=cut_crop), (200, 200), fmt="jpeg"),
        "final": _arr_to_b64(_render_heatmap_rich(s_cut, p_cut["score_map"], gt_cut, vmin=0.85, vmax=2.1, crop=cut_crop), (200, 200), fmt="jpeg"),
    }

    # 2. Preprocessing 3 steps + point count chart
    train0_ref = next(r for r in scans if r.split == "train" and r.group == "good" and r.xyz_path.stem == "000")
    prep1, prep2, prep3 = _make_prep_3steps(train0_ref)
    chart_pt_count = _make_point_count_chart(raw_eval_path, v2_eval)

    # 3. Scale comparison on bent/013: 1.49mm fine vs 9.5mm coarse vs multi-scale normal+feature
    bent_ref = next(r for r in scans if r.split == "test" and r.group == "bent" and r.xyz_path.stem == "013")
    s_bent = load_sample(bent_ref, "m", foreground=True)
    bent_crop = _crop_bbox(_keep_largest_cc_mask(s_bent.input_valid_mask), pad=16)
    f_bent, _ = cached_features(s_bent, fpfh_cfg, cache_dir)
    p_bent = det.predict(s_bent, f_bent)
    gt_bent = load_test_ground_truth(bent_ref, s_bent.image_shape)
    hero_cloud = _pack_dense_hero_cloud(s_bent, p_bent["point_scores"], max_pts=7500)

    bent_rgb_b64 = _arr_to_b64(_render_fg_rgb(s_bent, bent_crop), (210, 210), fmt="jpeg")
    bent_norm_b64 = _arr_to_b64(_render_normal_rgb(s_bent, 0.0028, bent_crop), (210, 210), fmt="jpeg")
    bent_pca_b64 = _arr_to_b64(_render_fpfh_pca_rgb(s_bent, f_bent.features, f_bent.feature_valid_mask, bent_crop), (210, 210), fmt="jpeg")
    bent_heat_b64 = _arr_to_b64(_render_heatmap_rich(s_bent, p_bent["score_map"], gt_bent, vmin=0.85, vmax=2.15, crop=bent_crop), (210, 210), fmt="jpeg")

    # 4. Slide 6 REAL LOF comparison on test/hole/021 (Before LOF vs After LOF + Hole Inpainting!)
    hole_ref = next(r for r in scans if r.split == "test" and r.group == "hole" and r.xyz_path.stem == "021")
    s_hole = load_sample(hole_ref, "m", foreground=True)
    hole_crop = _crop_bbox(_keep_largest_cc_mask(s_hole.input_valid_mask), pad=16)
    f_hole, _ = cached_features(s_hole, fpfh_cfg, cache_dir)
    gt_hole = load_test_ground_truth(hole_ref, s_hole.image_shape)
    p_hole_nolof = det_nolof.predict(s_hole, f_hole)
    p_hole_lof = det.predict(s_hole, f_hole)
    det_no_inpaint = Detector(det.bank, {**det.metadata, "inpaint_holes": False})
    p_hole_noinp = det_no_inpaint.predict(s_hole, f_hole)

    hole_rgb_b64 = _arr_to_b64(_render_fg_rgb(s_hole, hole_crop), (220, 220), fmt="jpeg")
    hole_nolof_b64 = _arr_to_b64(
        _render_heatmap_rich(s_hole, p_hole_nolof["score_map"], gt_hole,
                             vmin=float(np.nanpercentile(p_hole_nolof["score_map"], 10)),
                             vmax=float(np.nanpercentile(p_hole_nolof["score_map"], 99.2)),
                             crop=hole_crop),
        (220, 220), fmt="jpeg",
    )
    hole_lof_b64 = _arr_to_b64(
        _render_heatmap_rich(s_hole, p_hole_lof["score_map"], gt_hole, vmin=0.85, vmax=1.88, crop=hole_crop),
        (220, 220), fmt="jpeg",
    )
    hole_noinp_b64 = _arr_to_b64(
        _render_heatmap_rich(s_hole, p_hole_noinp["score_map"], gt_hole, vmin=0.85, vmax=1.88,
                             crop=hole_crop, inpaint_display=False),
        (220, 220), fmt="jpeg",
    )
    chart_lof_bank = _make_lof_bank_chart(det)

    # 5. Slide 8 System real 4-panel output screenshot from render.make_figure
    from app import render as app_render
    from app.contracts import Prediction as ContractPred
    from app.pipeline import as_sample
    c_pred = ContractPred(**p_cut)
    sys_fig = app_render.make_figure(
        as_sample(s_cut), c_pred, vmax=2.1,
        threshold=v2_eval["main_results"]["fpfh_v2"]["validation_thresholds"]["pixel_threshold"],
        gt_mask=gt_cut, title_suffix="实测切口样本输出",
    )
    sys_4panel_b64 = _fig_to_b64(sys_fig, dpi=135)

    # 6. Slide 9 ROC + Score distribution + Slide 10 Ablation chart
    chart_roc, chart_box = _make_roc_and_scatter_charts(v2_eval, raw_eval_path)
    chart_ablation = _make_ablation_bar_chart(v2_eval)

    # 7. Slide 11 Full 5-class specimen matrix (good / bent / cut / hole / thread simultaneously!)
    matrix_targets = [
        ("good", "006", "合格样本", "全表面平稳处于低温蓝灰区间"),
        ("bent", "013", "整体弯曲", "导管偏折区域呈现大面积高亮响应"),
        ("cut", "004", "局部切口", "切槽缺口与真值轮廓严密重合"),
        ("hole", "021", "表面孔洞", "盖面孔洞经局部归一化与回填精准定位"),
        ("thread", "011", "螺纹损伤", "细螺距掠射遮挡导致响应微弱"),
    ]
    matrix_cols = []
    for group, stem, name_zh, desc_zh in matrix_targets:
        ref = next(r for r in scans if r.split == "test" and r.group == group and r.xyz_path.stem == stem)
        s = load_sample(ref, "m", foreground=True)
        crp = _crop_bbox(_keep_largest_cc_mask(s.input_valid_mask), pad=14)
        f_r, _ = cached_features(s, fpfh_cfg, cache_dir)
        p_r = det.predict(s, f_r)
        gt_r = load_test_ground_truth(ref, s.image_shape)
        matrix_cols.append({
            "name": name_zh,
            "score": f"{p_r['image_score']:.3f}",
            "verdict": "判定异常" if p_r["image_score"] > 1.8213 else ("合格通过" if group == "good" else "漏检边界"),
            "verdict_cls": "tag-anom" if p_r["image_score"] > 1.8213 else ("tag-ok" if group == "good" else "tag-warn"),
            "desc": desc_zh,
            "rgb": _arr_to_b64(_render_fg_rgb(s, crp), (185, 185), fmt="jpeg"),
            "cloud3d": _render_dense_3d_cloud(s, p_r["point_scores"], vmin=0.85, vmax=2.05),
            "heat": _arr_to_b64(_render_heatmap_rich(s, p_r["score_map"], gt_r if group != "good" else None,
                                                     vmin=0.85, vmax=2.05, crop=crp), (185, 185), fmt="jpeg"),
        })

    matrix_html = "".join(
        f"""
        <div class="m-col">
          <div class="m-head">
            <strong>{c['name']}</strong>
            <span class="m-badge {c['verdict_cls']}">得分 {c['score']} · {c['verdict']}</span>
          </div>
          <img src="{c['rgb']}" alt="{c['name']}原图">
          <img src="{c['cloud3d']}" alt="{c['name']}三维点云">
          <img src="{c['heat']}" alt="{c['name']}热力图">
          <p class="m-cap">{c['desc']}</p>
        </div>"""
        for c in matrix_cols
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>基于三维点云的无监督工业零件表面缺陷检测</title>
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
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    background: var(--paper);
    color: var(--ink);
    font-family: "Microsoft YaHei UI", "PingFang SC", 'Noto Sans SC', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }}

  .deck {{ position: relative; width: 100%; height: 100%; }}

  .slide {{
    position: absolute;
    inset: 0;
    padding: 4.5vh 5.5vw 5vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    opacity: 0;
    transform: translateY(8px);
    pointer-events: none;
    transition: opacity 0.45s var(--ease), transform 0.45s var(--ease);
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
    margin-bottom: 6px;
    display: block;
  }}
  h1, h2 {{
    font-family: 'Noto Serif SC', "Source Han Serif SC", "Songti SC", serif;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  h1 {{ font-size: clamp(32px, 3.2vw, 46px); line-height: 1.25; margin-bottom: 18px; }}
  h2 {{ font-size: clamp(24px, 2.2vw, 32px); line-height: 1.3; margin-bottom: 16px; }}

  p.lead {{
    font-size: clamp(15px, 1.15vw, 17.5px);
    line-height: 1.75;
    color: var(--body);
    margin-bottom: 18px;
  }}

  /* KPI Metric Strip */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-top: 22px;
  }}
  .kpi-box {{
    border-top: 2px solid var(--indigo);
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
  .kpi-lbl {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }}

  /* Grid Helpers */
  .hero-grid {{ display: grid; grid-template-columns: 1.05fr 1.15fr; gap: 3.5vw; align-items: center; }}
  .split-2 {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 3.2vw; align-items: center; }}
  .split-even {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2.8vw; align-items: start; }}

  /* Academic Tables */
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 2px solid var(--indigo);
    border-bottom: 2px solid var(--indigo);
    font-size: 13.8px;
    font-variant-numeric: tabular-nums;
  }}
  .data-table th {{
    text-align: left;
    padding: 9px 10px;
    color: var(--indigo);
    font-weight: 600;
    border-bottom: 1px solid var(--indigo);
    background: rgba(29, 53, 87, 0.04);
  }}
  .data-table td {{
    padding: 8.5px 10px;
    color: var(--body);
    border-bottom: 1px solid var(--rule);
  }}
  .data-table tr:last-child td {{ border-bottom: none; }}
  .data-table tr.hi td {{
    background: rgba(209, 73, 59, 0.08);
    color: var(--ink);
    font-weight: 600;
  }}
  .data-table .num {{ text-align: right; font-family: 'Newsreader', Georgia, serif; font-size: 15.5px; }}

  /* Pipeline 6-Step Visual Flowchart (Slide 3) */
  .pipe-grid {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 14px;
    margin-top: 14px;
  }}
  .pipe-node {{
    position: relative;
    display: flex;
    flex-direction: column;
  }}
  .pipe-step {{
    font-size: 12px;
    font-weight: 600;
    color: var(--indigo);
    padding-bottom: 6px;
    border-bottom: 2px solid var(--indigo);
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  .pipe-node:nth-child(5) .pipe-step {{ color: var(--amber); border-bottom-color: var(--amber); }}
  .pipe-node:nth-child(6) .pipe-step {{ color: var(--crimson); border-bottom-color: var(--crimson); }}
  .pipe-node img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    border-radius: 4px;
    margin-bottom: 8px;
  }}
  .pipe-node h4 {{ font-size: 14px; color: var(--ink); margin-bottom: 4px; }}
  .pipe-node p {{ font-size: 12.2px; line-height: 1.55; color: var(--muted); }}

  /* Slide 1 Hero Right Side */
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
  .hero-thumbs {{
    display: grid;
    gap: 10px;
  }}
  .hero-thumbs figure {{ text-align: center; }}
  .hero-thumbs img {{ width: 100%; max-width: 155px; border-radius: 4px; display: block; margin: 0 auto; }}
  .hero-thumbs figcaption {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}

  /* Triplet & Quad Plates */
  .plate-row-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; text-align: center; }}
  .plate-row-3 img, .plate-row-2 img {{ width: 100%; border-radius: 4px; display: block; }}
  .plate-row-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; text-align: center; }}
  .cap {{ font-size: 12.5px; color: var(--muted); margin-top: 6px; line-height: 1.45; }}
  .cap strong {{ color: var(--ink); }}

  /* Bullet Points */
  .clean-list {{ list-style: none; display: grid; gap: 12px; }}
  .clean-list li {{
    padding-left: 14px;
    border-left: 2.5px solid var(--teal);
    font-size: 14.5px;
    line-height: 1.65;
    color: var(--body);
  }}
  .clean-list li strong {{ color: var(--ink); }}
  .clean-list li.crimson {{ border-left-color: var(--crimson); }}
  .clean-list li.indigo {{ border-left-color: var(--indigo); }}

  /* Slide 11: Full 5-Column Specimen Matrix */
  .matrix-5 {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 16px;
    margin-top: 10px;
  }}
  .m-col {{
    border-top: 2px solid var(--indigo);
    padding-top: 8px;
    text-align: center;
  }}
  .m-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
    font-size: 13.5px;
  }}
  .m-badge {{
    font-size: 11.5px;
    padding: 1px 7px;
    border-radius: 3px;
    font-weight: 500;
  }}
  .tag-ok {{ background: rgba(42, 157, 143, 0.15); color: #1E7268; }}
  .tag-anom {{ background: rgba(209, 73, 59, 0.15); color: #B33225; }}
  .tag-warn {{ background: rgba(217, 130, 43, 0.18); color: #9C5714; }}
  .m-col img {{
    width: 100%;
    max-height: 138px;
    object-fit: contain;
    display: block;
    margin: 0 auto 4px;
  }}
  .m-cap {{ font-size: 12px; color: var(--muted); line-height: 1.45; margin-top: 4px; }}

  .chart-img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}

  /* Subtle Corner Pager */
  .corner-nav {{
    position: fixed;
    right: 3vw;
    bottom: 2.2vh;
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 13px;
    color: var(--muted);
    opacity: 0.6;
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

  <!-- Slide 1: Cover -->
  <section class="slide active">
    <div class="wrap hero-grid">
      <div>
        <span class="sec-tag">《3D 视觉智能技术》课程项目汇报</span>
        <h1>基于三维点云的无监督<br>工业零件表面缺陷检测</h1>
        <p class="lead">针对工业场景合格样本充足而缺陷形态未知的特点，构建从桌面点云剥离、多尺度表面几何特征描述、贪心特征库构建到局部散度归一化评分的完整三维异常检测与定位系统，并在 MVTec 3D-AD 电缆接头数据集上完成全量评测。</p>
        <div class="kpi-row">
          <div class="kpi-box accent">
            <div class="kpi-val">0.753</div>
            <div class="kpi-lbl">整件检测 I-AUROC</div>
          </div>
          <div class="kpi-box teal">
            <div class="kpi-val">0.915</div>
            <div class="kpi-lbl">全图定位 P-AUROC</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-val">0.623</div>
            <div class="kpi-lbl">区域重叠 AUPRO@0.30</div>
          </div>
          <div class="kpi-box teal">
            <div class="kpi-val">100%</div>
            <div class="kpi-lbl">测试集合格样本通过率</div>
          </div>
        </div>
      </div>
      <div class="hero-visual">
        <div>
          <canvas id="heroCloud"></canvas>
          <div class="cap">实测弯曲缺陷样本密集三维异常点云，支持鼠标拖拽旋转观察</div>
        </div>
        <div class="hero-thumbs">
          <figure><img src="{bent_rgb_b64}" alt="前景图像"><figcaption>前景彩色输入</figcaption></figure>
          <figure><img src="{bent_norm_b64}" alt="表面法线"><figcaption>三维表面法线场</figcaption></figure>
          <figure><img src="{bent_heat_b64}" alt="异常定位"><figcaption>异常热力与真值边界</figcaption></figure>
        </div>
      </div>
    </div>
  </section>

  <!-- Slide 2: Dataset & Architecture -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">01 · 任务定义与模块边界</span>
        <h2>数据集构成与五模块解耦系统设计</h2>
        <p class="lead">项目采用单类别无监督设定：训练阶段仅输入合格扫描，测试阶段同时输出整件异常得分与原图分辨率的逐像素异常热力图。全系统按职责划分为五个互不越界的独立模块，通过数据契约校验器衔接。</p>
        <ul class="clean-list">
          <li class="indigo"><strong>坐标与像素严格对齐</strong>：三维点数组与原图展平索引逐行绑定，特征提取与评分阶段禁止擅自删点或重排顺序。</li>
          <li><strong>真值标注物理隔离</strong>：测试集像素级缺陷掩码采用独立读取接口，仅用于最终指标计算与可视化轮廓核对，绝不进入推理管道。</li>
          <li class="crimson"><strong>单边验证集定阈值</strong>：所有判别界线仅根据验证集合格样本的分数分布划定，严禁接触测试集标签调参。</li>
        </ul>
      </div>
      <div>
        <table class="data-table" style="margin-bottom:18px">
          <thead>
            <tr><th>数据集划分</th><th>样本构成</th><th class="num">扫描帧数</th><th>原始分辨率与物理尺度</th></tr>
          </thead>
          <tbody>
            <tr><td>训练集 train</td><td>全部为合格样本</td><td class="num">223</td><td>400 × 400 像素，拍摄距离约 0.63 m</td></tr>
            <tr><td>验证集 validation</td><td>全部为合格样本</td><td class="num">23</td><td>用于半径预实验与异常阈值标定</td></tr>
            <tr class="hi"><td>测试集 test</td><td>合格 21 帧 + 四类缺陷 87 帧</td><td class="num">108</td><td>含弯曲、切口、孔洞、螺纹损伤四类</td></tr>
          </tbody>
        </table>
        <table class="data-table">
          <thead>
            <tr><th>模块编号</th><th>代码目录</th><th>核心职责与输出契约</th></tr>
          </thead>
          <tbody>
            <tr><td>A 数据预处理</td><td>preprocessing/</td><td>配对读取图像与点云，剥离背景桌面，输出 Sample</td></tr>
            <tr><td>B 三维特征</td><td>features/</td><td>表面法线估计、多尺度 FPFH 与缓存，输出 FeatureResult</td></tr>
            <tr><td>C 异常检测</td><td>detector/</td><td>贪心 Coreset 建库、局部散度归一化评分，输出 Prediction</td></tr>
            <tr><td>D 系统集成</td><td>app/ · modules/</td><td>契约自动校验、四类命令行入口、四联图与离线网页导出</td></tr>
            <tr><td>E 评测分析</td><td>evaluation/</td><td>图像与像素级指标、验证集阈值标定、消融与误差分析</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Slide 3: Full Visual Pipeline with Real Intermediate Outputs -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">02 · 端到端处理链路</span>
      <h2>算法整体流程与各阶段真实中间结果可视化</h2>
      <p class="lead" style="margin-bottom:10px">以下六个节点展示同一张测试集切口缺陷样本流经系统各模块时的真实中间输出图像，直观呈现从原始传感器深度图到最终像素级缺陷定位的完整变换过程。</p>
      <div class="pipe-grid">
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段一 · 输入</span><span>A 模块</span></div>
          <img src="{pipe_imgs['raw']}" alt="原始深度">
          <h4>原始传感器深度图</h4>
          <p>读取对齐的彩色图与米制三维坐标，此时背景桌面占整幅有效点云超七成。</p>
        </div>
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段二 · 预处理</span><span>A 模块</span></div>
          <img src="{pipe_imgs['fg']}" alt="前景分割">
          <h4>SVD 平面精修前景</h4>
          <p>拟合并精修桌面倾角，保留台面以上主体并轻度收缩外轮廓，完整保留内部缺口。</p>
        </div>
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段三 · 法线</span><span>B 模块</span></div>
          <img src="{pipe_imgs['norm']}" alt="表面法线">
          <h4>局部切平面法线场</h4>
          <p>在体素支撑云上做主成分分析求取表面法线，统一朝向相机原点消除正反翻转。</p>
        </div>
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段四 · 特征</span><span>B 模块</span></div>
          <img src="{pipe_imgs['fpfh']}" alt="FPFH特征">
          <h4>多尺度 FPFH 伪彩图</h4>
          <p>融合细尺度与大尺度法线偏角直方图及主轴空间坐标，不同几何结构天然分层。</p>
        </div>
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段五 · 初评</span><span>C 模块</span></div>
          <img src="{pipe_imgs['raw_knn']}" alt="原始距离">
          <h4>未归一化近邻距离</h4>
          <p>直接查询特征库最近邻时，左端正常复杂螺纹距离偏高，容易干扰缺陷显著度。</p>
        </div>
        <div class="pipe-node">
          <div class="pipe-step"><span>阶段六 · 终评</span><span>C 模块</span></div>
          <img src="{pipe_imgs['final']}" alt="最终定位">
          <h4>局部归一化与回填定位</h4>
          <p>除以库内局部散度并做掩码平滑后，右上切口精准高亮，与深色真值轮廓吻合。</p>
        </div>
      </div>
    </div>
  </section>

  <!-- Slide 4: Data Leakage Audit & Foreground Preprocessing -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">03 · 数据核查与背景剔除</span>
        <h2>原始数据点数偏差核查与桌面背景剔除</h2>
        <p class="lead">在基线排查中发现：未去背景时合格帧平均含 98,839 点，而异常帧平均仅 87,880 点，仅凭点数即可在测试集得到 1.000 的虚假满分；此外常规三点随机平面拟合在视场四角仍有倾角残差。</p>
        <ul class="clean-list">
          <li class="indigo"><strong>两步法桌面剔除</strong>：先由随机采样定位桌面内点，再对全部内点做奇异值分解最小二乘精修，彻底消除视场边缘桌面残留。</li>
          <li><strong>保护内部特征的外轮廓腐蚀</strong>：仅对孔洞填充后的外轮廓做单像素腐蚀，滤除轮廓掠射飞点，同时完好保留零件内部的切槽、穿透孔洞与螺纹齿顶。</li>
          <li class="crimson"><strong>防泄漏核验通过</strong>：净化后合格帧与异常帧平均点数同为约 2.35 万点，点数基线 AUROC 回落至 0.474。</li>
        </ul>
      </div>
      <div>
        <div class="plate-row-3" style="margin-bottom:14px">
          <div><img src="{prep1}" alt="原始深度"><div class="cap"><strong>原始有效深度</strong><br>桌面占 72% 点数</div></div>
          <div><img src="{prep2}" alt="初筛残留"><div class="cap"><strong>常规三点平面初筛</strong><br>边角残留桌面噪点</div></div>
          <div><img src="{prep3}" alt="精修前景"><div class="cap"><strong>SVD 精修与外沿净化</strong><br>仅保留纯净零件主体</div></div>
        </div>
        <img class="chart-img" src="{chart_pt_count}" alt="点数分布实测对比">
      </div>
    </div>
  </section>

  <!-- Slide 5: Normal Estimation & Multi-Scale FPFH -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">04 · 三维几何特征设计</span>
        <h2>三维表面法线估计与多尺度 FPFH 特征提取</h2>
        <p class="lead">电缆接头直径与长度达 7 至 9 厘米，而初始方案按点距设定的 1.49 毫米半径仅覆盖数个像素，且受邻居上限截断影响，只能反映表面微粗糙度，无法感知整件弯曲。</p>
        <table class="data-table" style="margin-bottom:16px">
          <thead>
            <tr><th>特征配置方案</th><th class="num">特征维数</th><th class="num">有效覆盖率</th><th class="num">单帧耗时</th><th>几何感受野定位</th></tr>
          </thead>
          <tbody>
            <tr><td>v1 稠密微尺度 FPFH</td><td class="num">33</td><td class="num">98.7%</td><td class="num">1.18 s</td><td>1.5 mm 微表面起伏，易受量化噪声干扰</td></tr>
            <tr><td>v2 单尺度结构 FPFH</td><td class="num">33</td><td class="num">100.0%</td><td class="num">0.13 s</td><td>5.5 mm 中等局部曲率，体素重心降噪</td></tr>
            <tr class="hi"><td>v2 双尺度 + 主轴空间特征</td><td class="num">69</td><td class="num">100.0%</td><td class="num">0.25 s</td><td>3.2 mm 细切口 + 9.5 mm 宏观弯曲 + 部位约束</td></tr>
          </tbody>
        </table>
        <ul class="clean-list">
          <li><strong>体素支撑与反距离插值</strong>：在亚毫米体素重心上计算法线与 FPFH 再插值回全体原始点，兼顾大感受野、零删点契约与四倍提速。</li>
          <li class="indigo"><strong>内禀主轴空间约束</strong>：通过前景点云三维主成分对齐建立自身坐标系，避免盖面缺损误匹配另一端螺纹。</li>
        </ul>
      </div>
      <div>
        <div class="plate-row-2">
          <div><img src="{bent_rgb_b64}" alt="弯曲样本"><div class="cap"><strong>测试集弯曲样本彩色输入</strong></div></div>
          <div><img src="{bent_norm_b64}" alt="法线场"><div class="cap"><strong>PCA 定向三维表面法线场</strong></div></div>
          <div><img src="{bent_pca_b64}" alt="多尺度特征"><div class="cap"><strong>66 维双尺度 FPFH 主成分伪彩图</strong></div></div>
          <div><img src="{bent_heat_b64}" alt="弯曲定位"><div class="cap"><strong>弯曲部位异常响应与真值轮廓</strong></div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Slide 6: Coreset & Local Scale Normalization (Replaces abstract Slide 7!) -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">05 · 记忆库构建与自适应距离度量</span>
        <h2>贪心 Coreset 建库与特征库局部散度归一化</h2>
        <p class="lead">直接采用欧氏最近邻距离评分时，孔洞缺陷的检测率曾低至随机水平。实测特征库内部散度发现：零件不同几何部位的天然波动幅度相差三倍以上。</p>
        <ul class="clean-list" style="margin-bottom:14px">
          <li class="indigo"><strong>贪心最远点 Coreset 压缩</strong>：从 223 帧合格训练扫描流式汇总候选特征，迭代选取距离已选集合最远的代表点组成 25,000 条特征库，均匀覆盖螺纹、六角棱边与圆盖。</li>
          <li class="crimson"><strong>局部散度归一化评分</strong>：预先计算每条库特征在库内的五近邻平均距离作为该部位的常态波动标尺；推理时将查询距离除以匹配库特征的局部标尺，使光滑盖面上的孔洞信号不再被正常螺纹的高基线散度淹没。</li>
        </ul>
        <img class="chart-img" src="{chart_lof_bank}" alt="特征库局部散度分布">
      </div>
      <div>
        <div class="plate-row-3" style="margin-bottom:10px">
          <div>
            <img src="{hole_rgb_b64}" alt="孔洞样本原图">
            <div class="cap"><strong>孔洞测试样本原图</strong><br>右侧圆盖表面存在凹坑孔洞</div>
          </div>
          <div>
            <img src="{hole_nolof_b64}" alt="归一化前">
            <div class="cap"><strong>归一化前：原始五近邻距离</strong><br>左端正常螺纹高亮，盖面孔洞被掩盖</div>
          </div>
          <div>
            <img src="{hole_lof_b64}" alt="归一化后">
            <div class="cap"><strong>局部散度归一化后</strong><br>正常螺纹平复，盖面孔洞精准命中真值圈</div>
          </div>
        </div>
        <table class="data-table" style="margin-top:14px">
          <thead>
            <tr><th>评分距离定义</th><th class="num">验证集合格分变异系数</th><th class="num">整件 I-AUROC</th><th class="num">验证阈值下 F1</th></tr>
          </thead>
          <tbody>
            <tr><td>原始五近邻欧氏距离</td><td class="num">0.182</td><td class="num">0.654</td><td class="num">0.168</td></tr>
            <tr class="hi"><td>特征库局部散度归一化距离</td><td class="num">0.128</td><td class="num">0.753</td><td class="num">0.525</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Slide 7: Hole Inpainting & Aggregation -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">06 · 图像域恢复与整件分数汇总</span>
        <h2>掩码空间平滑、轮廓内空洞回填与分数汇总</h2>
        <p class="lead">穿透性孔洞与深切槽内部常因结构光遮挡而缺失深度回波，导致原图对应像素为空值；同时整件汇总方式若选取不当，极易受孤立边缘噪点或总点数影响。</p>
        <table class="data-table" style="margin-bottom:16px">
          <thead>
            <tr><th>评分后处理与整件汇总策略</th><th class="num">整件 I-AUROC</th><th class="num">前景像素 P-AUROC</th><th class="num">区域 AUPRO</th></tr>
          </thead>
          <tbody>
            <tr><td>单近邻 + 无平滑 + 全图最大值汇总</td><td class="num">0.498</td><td class="num">0.754</td><td class="num">0.510</td></tr>
            <tr><td>五近邻 + 局部掩码平滑 + 全图最大值</td><td class="num">0.612</td><td class="num">0.806</td><td class="num">0.589</td></tr>
            <tr class="hi"><td>五近邻 + 掩码平滑 + 空洞回填 + Top-64 均值</td><td class="num">0.753</td><td class="num">0.820</td><td class="num">0.623</td></tr>
          </tbody>
        </table>
        <ul class="clean-list">
          <li><strong>轮廓内缺测回填</strong>：识别外轮廓包络内部的缺测空腔，利用欧氏距离变换将孔洞四周边缘的异常分值向内传播，保持已测点分数严格不变。</li>
          <li class="indigo"><strong>固定点数 Top-64 汇总</strong>：聚焦约数平方毫米的最显著异常区域，既抑制单像素毛刺，又避免按比例分位数引入点数相关性。</li>
        </ul>
      </div>
      <div>
        <div class="plate-row-2">
          <div>
            <img src="{hole_noinp_b64}" alt="未回填热力图">
            <div class="cap"><strong>空洞回填前</strong><br>穿透或遮挡孔洞内部因无三维点呈空白漏检</div>
          </div>
          <div>
            <img src="{hole_lof_b64}" alt="回填后热力图">
            <div class="cap"><strong>轮廓内边缘传播回填后</strong><br>孔洞边缘高分自然填满空腔，完整覆盖真值圈</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- Slide 8: System Integration & Real Diagnostic Workbench -->
  <section class="slide">
    <div class="wrap split-2">
      <div>
        <span class="sec-tag">07 · 系统工程集成</span>
        <h2>接口契约自动校验、阶段耗时与系统工作台</h2>
        <p class="lead">系统入口在每次模块交接时强制验证数组形状、数据类型、有限值约束与像素索引唯一性，包含 6 项正向链路检查与 4 项故意构造异常输入的负向拦截测试，全部 10/10 通过。</p>
        <table class="data-table">
          <thead>
            <tr><th>流水线阶段</th><th class="num">XYZ-v2 耗时</th><th class="num">FPFH-v2 耗时</th><th>工程优化措施</th></tr>
          </thead>
          <tbody>
            <tr><td>A 前景读取与契约校验</td><td class="num">42 ms</td><td class="num">42 ms</td><td>向量化平面精修与连通域标记</td></tr>
            <tr><td>B 特征提取与落盘缓存</td><td class="num">1 ms</td><td class="num">250 ms</td><td>体素重心支撑云加速 + 内容哈希缓存</td></tr>
            <tr><td>C 多线程最近邻与回填</td><td class="num">31 ms</td><td class="num">896 ms</td><td>高维分块并行暴力检索替代低效 KD 树</td></tr>
            <tr class="hi"><td>单帧端到端总计</td><td class="num">74 ms</td><td class="num">1.19 s</td><td>较初始版约 9.7 秒单帧耗时提速超 8 倍</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <img class="chart-img" src="{sys_4panel_b64}" alt="系统四联诊断图">
        <div class="cap" style="text-align:center;margin-top:8px">系统导出的单样本四联诊断视图：彩色原图 · 三维点云着色 · 叠加真值轮廓热力图 · 点级分数分布与验证集阈值线</div>
      </div>
    </div>
  </section>

  <!-- Slide 9: Validation Thresholds, ROC & Score Distributions -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">08 · 无泄漏评测与判别分布</span>
      <h2>验证集阈值标定、ROC 曲线与测试集得分分布</h2>
      <p class="lead" style="margin-bottom:14px">像素级评测区域预先固定为前景掩码与真实缺陷区域的并集；整件判别阈值仅在 23 帧合格验证集上按分布上界锁定为 1.821，在 108 帧测试集上一次性评测得到合格样本 21/21 全部通过、误报数为 0。</p>
      <div class="split-even">
        <div><img class="chart-img" src="{chart_roc}" alt="ROC曲线对比"></div>
        <div><img class="chart-img" src="{chart_box}" alt="测试集五类样本得分箱线散点图"></div>
      </div>
    </div>
  </section>

  <!-- Slide 10: Comprehensive Quantitative Tables & Ablation Chart -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">09 · 定量指标总表与消融实验</span>
      <h2>主实验对比、逐类缺陷表现与消融实验结果</h2>
      <div class="split-2" style="align-items:start;margin-top:8px">
        <div>
          <table class="data-table" style="margin-bottom:14px">
            <thead>
              <tr><th>测试集缺陷类别</th><th class="num">样本数</th><th class="num">得分中位数</th><th class="num">整件 I-AUROC</th><th>检测表现评估</th></tr>
            </thead>
            <tbody>
              <tr><td>good 合格样本</td><td class="num">21</td><td class="num">1.436</td><td class="num">—</td><td>与验证集均值 1.464 高度一致，零误报</td></tr>
              <tr class="hi"><td>bent 整体弯曲</td><td class="num">21</td><td class="num">2.336</td><td class="num">0.998</td><td>宏观形变与主轴偏移显著，近乎完美检出</td></tr>
              <tr><td>cut 局部切口</td><td class="num">22</td><td class="num">1.681</td><td class="num">0.740</td><td>切口边缘曲率跳变清晰，像素定位准确</td></tr>
              <tr><td>hole 表面孔洞</td><td class="num">22</td><td class="num">1.540</td><td class="num">0.695</td><td>经局部散度归一化后较改造前提升近 29 个百分点</td></tr>
              <tr><td>thread 螺纹损伤</td><td class="num">22</td><td class="num">1.474</td><td class="num">0.589</td><td>1.5 mm 细螺距受掠射遮挡严重，为当前性能瓶颈</td></tr>
            </tbody>
          </table>
          <img class="chart-img" src="{chart_ablation}" alt="消融实验柱状图">
        </div>
        <div>
          <table class="data-table">
            <thead>
              <tr>
                <th>对比与消融方案</th>
                <th class="num">I-AUROC</th>
                <th class="num">I-AP</th>
                <th class="num">前景 P-AUROC</th>
                <th class="num">全图 P-AUROC</th>
                <th class="num">AUPRO</th>
                <th class="num">阈值 F1</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>初始含背景基线 v1</td>
                <td class="num">0.495</td>
                <td class="num">—</td>
                <td class="num">0.581</td>
                <td class="num">—</td>
                <td class="num">—</td>
                <td class="num">—</td>
              </tr>
              <tr>
                <td>仅去背景 + 1.5mm 微尺度</td>
                <td class="num">0.417</td>
                <td class="num">0.768</td>
                <td class="num">0.705</td>
                <td class="num">0.882</td>
                <td class="num">0.411</td>
                <td class="num">0.128</td>
              </tr>
              <tr>
                <td>主轴对齐 XYZ-v2 坐标基线</td>
                <td class="num">0.680</td>
                <td class="num">0.908</td>
                <td class="num">0.525</td>
                <td class="num">0.872</td>
                <td class="num">0.215</td>
                <td class="num">0.355</td>
              </tr>
              <tr>
                <td>v2 特征 + 1NN 最大值无平滑</td>
                <td class="num">0.498</td>
                <td class="num">0.816</td>
                <td class="num">0.754</td>
                <td class="num">0.896</td>
                <td class="num">0.510</td>
                <td class="num">0.087</td>
              </tr>
              <tr>
                <td>v2 特征 + 5NN 无局部归一化</td>
                <td class="num">0.654</td>
                <td class="num">0.892</td>
                <td class="num">0.812</td>
                <td class="num">0.912</td>
                <td class="num">0.598</td>
                <td class="num">0.168</td>
              </tr>
              <tr>
                <td>单尺度 5.5mm 特征 + LOF</td>
                <td class="num">0.719</td>
                <td class="num">0.919</td>
                <td class="num">0.719</td>
                <td class="num">0.894</td>
                <td class="num">0.482</td>
                <td class="num">0.327</td>
              </tr>
              <tr>
                <td>纯多尺度特征无空间坐标约束</td>
                <td class="num">0.718</td>
                <td class="num">0.922</td>
                <td class="num">0.797</td>
                <td class="num">0.909</td>
                <td class="num">0.602</td>
                <td class="num">0.359</td>
              </tr>
              <tr class="hi">
                <td>完整 FPFH-v2 主方法</td>
                <td class="num">0.753</td>
                <td class="num">0.933</td>
                <td class="num">0.820</td>
                <td class="num">0.915</td>
                <td class="num">0.623</td>
                <td class="num">0.525</td>
              </tr>
            </tbody>
          </table>
          <p style="font-size:13px;color:var(--muted);line-height:1.65;margin-top:12px">
            注：异常样本逐帧前景 P-AUROC 均值达 0.829、中位数达 0.905；整件得分与前景点数相关系数仅 −0.157，确认增益完全来自三维表面几何而非点数差异。
          </p>
        </div>
      </div>
    </div>
  </section>

  <!-- Slide 11: Full-Screen 5-Class Real Specimen Matrix & Failure Analysis -->
  <section class="slide">
    <div class="wrap">
      <span class="sec-tag">10 · 实测输出矩阵与局限分析</span>
      <h2>五类测试样本实测定位矩阵与螺纹误差分析</h2>
      <div class="matrix-5">
        {matrix_html}
      </div>
      <div style="margin-top:14px;padding-top:10px;border-top:1px solid var(--rule);display:flex;justify-content:space-between;gap:28px;font-size:13.2px;color:var(--body);line-height:1.6">
        <div><strong>三行图像依次对应</strong>：剥离背景后的彩色输入 · 实测两万余点密集三维异常点云 · 像素级异常热力图与深色真实缺陷轮廓核对线。</div>
        <div><strong>方法边界与改进方向</strong>：细螺纹螺距仅约 1.5 mm 且齿侧存在结构光自遮挡，纯三维手工几何特征信噪比受限；后续可融合对齐的 RGB 纹理特征形成 2D+3D 互补检测。</div>
      </div>
    </div>
  </section>

</div>

<nav class="corner-nav" aria-label="翻页">
  <button id="prevBtn" type="button">上一页</button>
  <span id="pageIndicator">1 / 11</span>
  <button id="nextBtn" type="button">下一页</button>
</nav>

<script>
(function() {{
  const HERO = {json.dumps(hero_cloud)};
  const slides = Array.from(document.querySelectorAll('.slide'));
  const indicator = document.getElementById('pageIndicator');
  let cur = 0;

  function go(idx) {{
    cur = (idx + slides.length) % slides.length;
    slides.forEach((s, i) => s.classList.toggle('active', i === cur));
    indicator.textContent = (cur + 1) + ' / ' + slides.length;
  }}
  document.getElementById('prevBtn').addEventListener('click', () => go(cur - 1));
  document.getElementById('nextBtn').addEventListener('click', () => go(cur + 1));
  window.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(cur + 1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(cur - 1); }}
  }});

  // Dense 7,500-point shaded 3D point cloud with rich turbo-like scientific palette on Slide 1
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
    // Scientific indigo -> teal -> amber -> crimson shaded by RGB surface luminance
    let r, g, b;
    if (t < 0.33) {{
      const k = t / 0.33;
      r = 35 + k * 15; g = 68 + k * 90; b = 118 + k * 25;
    }} else if (t < 0.66) {{
      const k = (t - 0.33) / 0.33;
      r = 50 + k * 178; g = 158 + k * 8; b = 143 - k * 92;
    }} else {{
      const k = (t - 0.66) / 0.34;
      r = 228 - k * 14; g = 166 - k * 112; b = 51 - k * 18;
    }}
    const shade = 0.72 + 0.38 * lum;
    return `rgb(${{Math.min(255, Math.round(r * shade))}},${{Math.min(255, Math.round(g * shade))}},${{Math.min(255, Math.round(b * shade))}})`;
  }}

  function renderHero() {{
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 500, h = canvas.clientHeight || 390;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {{
      canvas.width = w * dpr; canvas.height = h * dpr;
    }}
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!drag && cur === 0) yaw += 0.0035;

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
      const t = Math.max(0, Math.min(1, (q.s - 0.92) / 1.18));
      ctx.fillStyle = colorStop(t, q.l);
      const sz = t > 0.5 ? 3.2 : 2.6;
      ctx.fillRect(q.x - sz * 0.5, q.y - sz * 0.5, sz, sz);
    }}
    requestAnimationFrame(renderHero);
  }}
  renderHero();
}})();
</script>
</body>
</html>
"""
    out_path = ROOT / "presentation" / "index.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
