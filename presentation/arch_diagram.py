"""Publication-grade CVPR/TPAMI-style vector SVG architecture diagram for Slide 3.

Generates real intermediate sample thumbnails (thread/000) from the locked RGBD-2B
models and embeds them into a crisp 1360x648 pure-vector SVG pipeline diagram.

Usage:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python presentation/arch_diagram.py
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python presentation/arch_diagram.py --chat-dir /path/to/scratch
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.multimodal import MultimodalDetector       # noqa: E402
from features.descriptors import extract_features        # noqa: E402
from features.rgb_backbone import extract_rgb            # noqa: E402
from modules.b import make_config, pilot_config          # noqa: E402
from preprocessing.annotations import load_test_ground_truth  # noqa: E402
from preprocessing.mvtec import discover_scans, load_sample   # noqa: E402

PAPER_HEX = "#F7F5F0"
PAPER_RGB = np.array([247, 245, 240], dtype=np.float32)


def _keep_largest_cc(mask: np.ndarray) -> np.ndarray:
    labeled, n_cc = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n_cc <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == int(np.argmax(sizes))


def _square_crop(mask: np.ndarray, pad: int = 16) -> tuple[slice, slice]:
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


def _render_fg_rgb(sample, crop: tuple[slice, slice]) -> np.ndarray:
    clean_m = _keep_largest_cc(sample.input_valid_mask)
    out = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    alpha = np.clip(
        ndimage.uniform_filter(clean_m.astype(np.float32), size=2)[..., None] * 1.15,
        0.0,
        1.0,
    )
    out = out * (1.0 - alpha) + sample.rgb.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)[crop[0], crop[1]]


def _render_raw_depth(sample_raw) -> np.ndarray:
    z_map = np.full(sample_raw.image_shape, np.nan, dtype=np.float32)
    z_map.flat[sample_raw.pixel_index] = sample_raw.points[:, 2]
    lo, hi = np.nanpercentile(z_map, 2), np.nanpercentile(z_map, 98)
    cmap = plt.get_cmap("viridis")
    out = np.broadcast_to(PAPER_RGB, sample_raw.rgb.shape).copy()
    v = np.isfinite(z_map)
    out[v] = cmap(np.clip((hi - z_map[v]) / max(hi - lo, 1e-6), 0, 1))[:, :3] * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_heatmap(
    sample,
    score_map: np.ndarray,
    vmin: float,
    vmax: float,
    crop: tuple[slice, slice],
    gt_mask: np.ndarray | None = None,
) -> np.ndarray:
    clean_m = _keep_largest_cc(sample.input_valid_mask)
    filled = ndimage.binary_fill_holes(clean_m)
    smap = score_map.copy()
    valid_s = np.isfinite(smap) & clean_m
    if np.any(valid_s) and np.any(filled & (~valid_s)):
        _, idx = ndimage.distance_transform_edt(~valid_s, return_indices=True)
        smap[filled & (~valid_s)] = smap[idx[0][filled & (~valid_s)], idx[1][filled & (~valid_s)]]

    t = np.clip((np.nan_to_num(smap, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cmap = plt.get_cmap("turbo")
    heat_rgb = cmap(0.08 + 0.86 * t)[..., :3] * 255.0
    lum = sample.rgb.astype(np.float32).mean(axis=2, keepdims=True) / 255.0
    blended = heat_rgb * (0.78 + 0.28 * lum)

    canvas = np.broadcast_to(PAPER_RGB, sample.rgb.shape).copy()
    canvas[filled] = np.clip(blended[filled], 0, 255)

    if gt_mask is not None and np.any(gt_mask):
        dil = ndimage.binary_dilation(gt_mask, iterations=2)
        ero = ndimage.binary_erosion(gt_mask, iterations=1)
        ring = dil & (~ero)
        halo = ndimage.binary_dilation(ring, iterations=1) & (~ring)
        canvas[halo] = np.array([255, 255, 255], dtype=np.float32)
        canvas[ring] = np.array([15, 25, 35], dtype=np.float32)

    return np.clip(canvas, 0, 255).astype(np.uint8)[crop[0], crop[1]]


def _save_or_b64(
    arr: np.ndarray,
    size: tuple[int, int],
    out_dir: Path | None,
    filename: str,
) -> str:
    im = Image.fromarray(arr.astype(np.uint8)).resize(size, Image.LANCZOS)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        im.save(out_dir / filename, format="PNG", optimize=True)
        return filename
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_arch_assets(
    sample_group: str = "thread",
    sample_stem: str = "000",
    out_dir: Path | None = None,
) -> tuple[dict[str, str], dict[str, float | int | str]]:
    """Compute real thumbnails and exact branch scores for the architecture diagram."""
    refs, issues = discover_scans(ROOT / "data" / "raw", "cable_gland")
    if issues:
        raise RuntimeError(f"Dataset issues: {issues}")
    ref = [
        r for r in refs
        if r.split == "test" and r.group == sample_group and r.xyz_path.stem == sample_stem
    ][0]

    s_raw = load_sample(ref, "m", foreground=False)
    s_fg = load_sample(ref, "m", foreground=True)
    gt = load_test_ground_truth(ref, s_fg.image_shape)
    crop = _square_crop(_keep_largest_cc(s_fg.input_valid_mask), pad=14)

    mm = MultimodalDetector.load(ROOT / "models" / "rgbd_v2_model.npz")
    g_cfg = make_config(**pilot_config("fpfh", version="v2"))
    fg = extract_features(s_fg, g_cfg)
    fr = extract_rgb(s_fg)
    pg = mm.geometry.predict(s_fg, fg)
    pr = mm.rgb.predict(s_fg, fr)
    pmx = mm.fuse(s_fg, pg, pr)

    thr_g = json.loads((ROOT / "models" / "thresholds_fpfh_v2.json").read_text())["image_threshold"]
    thr_r = json.loads((ROOT / "models" / "thresholds_rgb_v2.json").read_text())["image_threshold"]
    thr_m = json.loads((ROOT / "models" / "thresholds_rgbd_v2.json").read_text())["image_threshold"]

    raw_rgb = s_raw.rgb
    raw_depth = _render_raw_depth(s_raw)
    fg_rgb = _render_fg_rgb(s_fg, crop)
    heat_3d = _render_heatmap(s_fg, pg["score_map"], vmin=0.80, vmax=1.80, crop=crop)
    heat_2d = _render_heatmap(s_fg, pr["score_map"], vmin=0.80, vmax=1.80, crop=crop)
    heat_fused = _render_heatmap(s_fg, pmx["score_map"], vmin=-1.0, vmax=4.2, crop=crop, gt_mask=gt)

    images = {
        "raw_rgb": _save_or_b64(raw_rgb, (220, 220), out_dir, "arch_raw_rgb.png"),
        "raw_depth": _save_or_b64(raw_depth, (220, 220), out_dir, "arch_raw_depth.png"),
        "fg_rgb": _save_or_b64(fg_rgb, (220, 220), out_dir, "arch_fg_rgb.png"),
        "heat_3d": _save_or_b64(heat_3d, (220, 220), out_dir, "arch_heat_3d.png"),
        "heat_2d": _save_or_b64(heat_2d, (220, 220), out_dir, "arch_heat_2d.png"),
        "heat_fused": _save_or_b64(heat_fused, (240, 240), out_dir, "arch_heat_fused.png"),
    }
    meta = {
        "sample_label": f"{sample_group}/{sample_stem}",
        "n_points": int(len(s_fg.points)),
        "h": int(s_fg.image_shape[0]),
        "w": int(s_fg.image_shape[1]),
        "score_3d": float(pg["image_score"]),
        "thr_3d": float(thr_g),
        "score_2d": float(pr["image_score"]),
        "thr_2d": float(thr_r),
        "score_fused": float(pmx["image_score"]),
        "thr_fused": float(thr_m),
    }
    return images, meta


def build_arch_svg(images: dict[str, str], meta: dict[str, float | int | str]) -> str:
    """Return a clean, publication-grade 1360x648 SVG architecture flowchart."""
    n_pts = f"{meta['n_points']:,}"
    s3 = f"{meta['score_3d']:.2f}"
    t3 = f"{meta['thr_3d']:.2f}"
    s2 = f"{meta['score_2d']:.2f}"
    t2 = f"{meta['thr_2d']:.2f}"
    sf = f"{meta['score_fused']:.2f}"
    tf = f"{meta['thr_fused']:.2f}"
    sample_lbl = meta["sample_label"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1360 648" width="100%" role="img"
     aria-label="RGBD-2B 双分支无监督多模态工业缺陷检测系统总架构图"
     style="display:block;max-width:100%;height:auto;background:#F7F5F0;">
  <defs>
    <!-- Publication-grade soft elevation shadow -->
    <filter id="cardShadow" x="-8%" y="-8%" width="116%" height="120%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#1D3557" flood-opacity="0.07"/>
    </filter>
    <filter id="imgShadow" x="-6%" y="-6%" width="112%" height="114%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#1F1E1B" flood-opacity="0.09"/>
    </filter>

    <!-- Crisp arrowheads -->
    <marker id="arrIndigo" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D3557"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#2A9D8F"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D9822B"/>
    </marker>
    <marker id="arrPlum" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#6D597A"/>
    </marker>
    <marker id="arrCrimson" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D1493B"/>
    </marker>

    <!-- Rounded image clip paths -->
    <clipPath id="clipRgb"><rect x="44" y="182" width="94" height="94" rx="6"/></clipPath>
    <clipPath id="clipDepth"><rect x="44" y="308" width="94" height="94" rx="6"/></clipPath>
    <clipPath id="clipFg"><rect x="242" y="256" width="96" height="96" rx="6"/></clipPath>
    <clipPath id="clipH3d"><rect x="955" y="118" width="84" height="84" rx="6"/></clipPath>
    <clipPath id="clipH2d"><rect x="955" y="384" width="84" height="84" rx="6"/></clipPath>
    <clipPath id="clipHfused"><rect x="1114" y="344" width="106" height="106" rx="6"/></clipPath>

    <!-- Reusable crisp vector icons -->
    <g id="iconSnowflake">
      <g stroke="#2B6CB0" stroke-width="1.35" stroke-linecap="round">
        <line x1="0" y1="-5.5" x2="0" y2="5.5"/>
        <line x1="-4.8" y1="-2.75" x2="4.8" y2="2.75"/>
        <line x1="-4.8" y1="2.75" x2="4.8" y2="-2.75"/>
        <polyline points="-1.6,-3.8 0,-2.4 1.6,-3.8" fill="none"/>
        <polyline points="-1.6,3.8 0,2.4 1.6,3.8" fill="none"/>
      </g>
    </g>
    <g id="iconDB">
      <ellipse cx="0" cy="-4.5" rx="6.5" ry="2.4" fill="#ECE6F2" stroke="#6D597A" stroke-width="1.2"/>
      <path d="M -6.5 -4.5 L -6.5 4.5 A 6.5 2.4 0 0 0 6.5 4.5 L 6.5 -4.5" fill="#F5F2F8" stroke="#6D597A" stroke-width="1.2"/>
      <path d="M -6.5 0 A 6.5 2.4 0 0 0 6.5 0" fill="none" stroke="#6D597A" stroke-width="1.0" stroke-opacity="0.7"/>
    </g>
    <g id="iconLock">
      <rect x="-4.5" y="-1" width="9" height="6.8" rx="1.5" fill="#EFECE4" stroke="#5C677D" stroke-width="1.2"/>
      <path d="M -2.7 -1 L -2.7 -3.4 A 2.7 2.7 0 0 1 2.7 -3.4 L 2.7 -1" fill="none" stroke="#5C677D" stroke-width="1.2"/>
    </g>
    <g id="iconBell">
      <path d="M -7 4.5 C -4 4.5 -3 -4.5 0 -4.5 C 3 -4.5 4 4.5 7 4.5" fill="none" stroke="#6D597A" stroke-width="1.35" stroke-linecap="round"/>
      <line x1="-7.5" y1="4.5" x2="7.5" y2="4.5" stroke="#6D597A" stroke-width="1"/>
      <line x1="3.4" y1="-3" x2="3.4" y2="4.5" stroke="#D1493B" stroke-width="1.2" stroke-dasharray="1.8,1.2"/>
    </g>

    <style>
      .t-sans {{ font-family: 'PingFang SC', 'Noto Sans SC', 'Hiragino Sans GB', 'Microsoft YaHei', system-ui, sans-serif; }}
      .t-mono {{ font-family: 'SF Mono', 'JetBrains Mono', 'Menlo', ui-monospace, monospace; }}
      .t-serif {{ font-family: 'Newsreader', 'Georgia', serif; }}
      .stage-lbl {{ font-size: 12px; font-weight: 600; letter-spacing: 0.03em; }}
      .card-title {{ font-size: 12.5px; font-weight: 600; fill: #1F1E1B; }}
      .card-sub {{ font-size: 10.5px; fill: #5C574F; }}
      .card-dim {{ font-size: 10px; font-weight: 600; }}
      .lane-title {{ font-size: 11.5px; font-weight: 600; letter-spacing: 0.02em; }}
      .edge-tag {{ font-size: 9.8px; font-weight: 600; }}
      .legend-txt {{ font-size: 11px; fill: #3D3A35; }}
    </style>
  </defs>

  <!-- Subtle canvas background -->
  <rect x="0" y="0" width="1360" height="648" fill="#F7F5F0"/>

  <!-- ===================================================================== -->
  <!-- TOP 5-COLUMN STAGE HEADERS (y = 10..36)                               -->
  <!-- ===================================================================== -->
  <g class="t-sans">
    <rect x="16" y="10" width="150" height="25" rx="5" fill="#EBF0F6" stroke="#1D3557" stroke-opacity="0.25"/>
    <text x="91" y="27" text-anchor="middle" class="stage-lbl" fill="#1D3557">① 输入扫描</text>

    <rect x="196" y="10" width="188" height="25" rx="5" fill="#EBF0F6" stroke="#1D3557" stroke-opacity="0.25"/>
    <text x="290" y="27" text-anchor="middle" class="stage-lbl" fill="#1D3557">② 模块 A · 共享前景净化</text>

    <rect x="434" y="10" width="270" height="25" rx="5" fill="#EFECE4" stroke="#8C857A" stroke-opacity="0.35"/>
    <text x="569" y="27" text-anchor="middle" class="stage-lbl" fill="#22211E">③ 模块 B · 双模态特征提取</text>

    <rect x="742" y="10" width="312" height="25" rx="5" fill="#EFECE4" stroke="#8C857A" stroke-opacity="0.35"/>
    <text x="898" y="27" text-anchor="middle" class="stage-lbl" fill="#22211E">④ 模块 C · 记忆库与 LOF 评分</text>

    <rect x="1094" y="10" width="250" height="25" rx="5" fill="#FBECEB" stroke="#D1493B" stroke-opacity="0.32"/>
    <text x="1219" y="27" text-anchor="middle" class="stage-lbl" fill="#A63429">⑤ 融合定标与最终输出</text>
  </g>

  <!-- ===================================================================== -->
  <!-- MODULE / SWIMLANE ENCLOSURES                                          -->
  <!-- ===================================================================== -->
  <!-- Col 2: Module A Enclosure -->
  <rect x="196" y="84" width="188" height="442" rx="12" fill="#EBF0F6" fill-opacity="0.58"
        stroke="#1D3557" stroke-opacity="0.38" stroke-width="1.2" stroke-dasharray="4,3"/>

  <!-- Col 3+4 Upper Swimlane: 3D Geometric Branch -->
  <rect x="424" y="48" width="632" height="248" rx="12" fill="#E6F4F1" fill-opacity="0.55"
        stroke="#2A9D8F" stroke-opacity="0.42" stroke-width="1.2"/>
  <text x="438" y="68" class="t-sans lane-title" fill="#1B6B62">3D 几何支路 · FPFH-v2.1</text>
  <rect x="850" y="54" width="196" height="19" rx="9.5" fill="#FFFFFF" fill-opacity="0.88" stroke="#2A9D8F" stroke-opacity="0.35"/>
  <text x="948" y="67" text-anchor="middle" class="t-sans" font-size="10" font-weight="600" fill="#1B6B62">空间形变主导 · bent 1.000 (21/21)</text>

  <!-- Col 3+4 Lower Swimlane: 2D Appearance Branch -->
  <rect x="424" y="314" width="632" height="248" rx="12" fill="#FDF3E7" fill-opacity="0.68"
        stroke="#D9822B" stroke-opacity="0.44" stroke-width="1.2"/>
  <text x="438" y="334" class="t-sans lane-title" fill="#9E5611">2D 外观支路 · RGB-2B（冻结预训练）</text>
  <rect x="840" y="320" width="206" height="19" rx="9.5" fill="#FFFFFF" fill-opacity="0.90" stroke="#D9822B" stroke-opacity="0.38"/>
  <text x="943" y="333" text-anchor="middle" class="t-sans" font-size="10" font-weight="600" fill="#9E5611">微细表面擦伤主导 · thread 0.983</text>

  <!-- Col 5: Fusion & Output Enclosure -->
  <rect x="1094" y="48" width="250" height="514" rx="12" fill="#FBECEB" fill-opacity="0.46"
        stroke="#D1493B" stroke-opacity="0.36" stroke-width="1.2"/>

  <!-- ===================================================================== -->
  <!-- COL 1: INPUT CARD (x = 16..166, y = 134..476)                         -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="16" y="134" width="150" height="342" rx="10" fill="#FFFDF9" stroke="#1D3557" stroke-width="1.35"/>
  </g>
  <g class="t-sans" text-anchor="middle">
    <text x="91" y="156" class="card-title" fill="#1D3557">对齐 RGB-D 扫描</text>
    <text x="91" y="172" class="t-mono" font-size="9.8" fill="#6E6960">MVTec 3D-AD · {meta['h']}×{meta['w']}</text>

    <!-- Raw RGB plate -->
    <g filter="url(#imgShadow)">
      <image href="{images['raw_rgb']}" x="44" y="182" width="94" height="94" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipRgb)"/>
      <rect x="44" y="182" width="94" height="94" rx="6" fill="none" stroke="#D6D1C6" stroke-width="1"/>
    </g>
    <text x="91" y="292" class="card-sub">RGB 彩图 · <tspan class="t-mono" font-size="9.5">H×W×3</tspan></text>

    <!-- Raw Depth plate -->
    <g filter="url(#imgShadow)">
      <image href="{images['raw_depth']}" x="44" y="308" width="94" height="94" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipDepth)"/>
      <rect x="44" y="308" width="94" height="94" rx="6" fill="none" stroke="#D6D1C6" stroke-width="1"/>
    </g>
    <text x="91" y="418" class="card-sub">XYZ 点云 · <tspan class="t-mono" font-size="9.5">H×W×3</tspan></text>

    <!-- Sample pill -->
    <rect x="28" y="434" width="126" height="26" rx="13" fill="#EBF0F6" stroke="#1D3557" stroke-opacity="0.22"/>
    <text x="91" y="451" font-size="10.2" font-weight="600" fill="#1D3557">实测流例：{sample_lbl}</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 2: MODULE A — SHARED FOREGROUND PURIFICATION                      -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="206" y="96" width="168" height="66" rx="8" fill="#FFFDF9" stroke="#1D3557" stroke-width="1.2"/>
    <rect x="206" y="176" width="168" height="66" rx="8" fill="#FFFDF9" stroke="#1D3557" stroke-width="1.2"/>
    <rect x="206" y="384" width="168" height="130" rx="8" fill="#FFFDF9" stroke="#1D3557" stroke-width="1.25"/>
  </g>

  <g class="t-sans">
    <!-- A Step 1 -->
    <text x="290" y="116" text-anchor="middle" class="card-title" fill="#1D3557">平面精修去背景</text>
    <text x="290" y="134" text-anchor="middle" class="card-sub">RANSAC + 3×3 eigh 去桌面</text>
    <text x="290" y="150" text-anchor="middle" class="t-mono" font-size="9.5" fill="#5C677D">平面阈值 2.5 mm · ~35 ms</text>

    <!-- Down arrow A1->A2 -->
    <line x1="290" y1="162" x2="290" y2="174" stroke="#1D3557" stroke-width="1.4" marker-end="url(#arrIndigo)"/>

    <!-- A Step 2 -->
    <text x="290" y="196" text-anchor="middle" class="card-title" fill="#1D3557">连通域与飞点净化</text>
    <text x="290" y="214" text-anchor="middle" class="card-sub">主前景筛选 + 1 px 外廓腐蚀</text>
    <text x="290" y="230" text-anchor="middle" class="t-mono" font-size="9.5" fill="#5C677D">3 mm 深度跳变滤除孤立飞点</text>

    <!-- Down arrow A2->FG plate -->
    <line x1="290" y1="242" x2="290" y2="254" stroke="#1D3557" stroke-width="1.4" marker-end="url(#arrIndigo)"/>

    <!-- Purified FG plate -->
    <g filter="url(#imgShadow)">
      <image href="{images['fg_rgb']}" x="242" y="256" width="96" height="96" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipFg)"/>
      <rect x="242" y="256" width="96" height="96" rx="6" fill="none" stroke="#1D3557" stroke-opacity="0.35" stroke-width="1.1"/>
    </g>
    <text x="290" y="368" text-anchor="middle" font-size="10.2" font-weight="600" fill="#1D3557">纯净前景（{n_pts} 点）</text>

    <!-- Down arrow FG->Sample Contract -->
    <line x1="290" y1="373" x2="290" y2="382" stroke="#1D3557" stroke-width="1.4" marker-end="url(#arrIndigo)"/>

    <!-- Contract box -->
    <text x="290" y="403" text-anchor="middle" class="card-title" fill="#1D3557">严格 1:1 契约 Sample</text>
    <text x="218" y="422" class="t-mono" font-size="9.8" fill="#3D3A35">• points [N×3] (m)</text>
    <text x="218" y="438" class="t-mono" font-size="9.8" fill="#3D3A35">• pixel_index [N]</text>
    <text x="218" y="454" class="t-mono" font-size="9.8" fill="#3D3A35">• input_valid_mask [H×W]</text>
    <line x1="216" y1="464" x2="364" y2="464" stroke="#D8D3C8" stroke-width="1"/>
    <rect x="214" y="472" width="152" height="32" rx="6" fill="#E6F4F1" stroke="#2A9D8F" stroke-opacity="0.4"/>
    <text x="290" y="486" text-anchor="middle" font-size="9.8" font-weight="600" fill="#1B6B62">点数基线：1.000 → 0.471</text>
    <text x="290" y="499" text-anchor="middle" font-size="9.2" fill="#2A7A70">彻底排除背景点数泄漏</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 3 UPPER: 3D FEATURE EXTRACTION (FPFH-v2.1)                        -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="434" y="78" width="270" height="206" rx="10" fill="#FFFDF9" stroke="#2A9D8F" stroke-width="1.3"/>
  </g>
  <!-- Sub-block 1 -->
  <rect x="444" y="88" width="250" height="94" rx="7" fill="#F4FAF9" stroke="#2A9D8F" stroke-opacity="0.28"/>
  <g class="t-sans">
    <text x="456" y="107" class="card-title" fill="#1B6B62">双尺度体素 FPFH + IDW 插值</text>
    <text x="456" y="126" class="card-sub">• 细尺度：<tspan class="t-mono" font-size="9.8" fill="#22211E">v=0.6mm, r=3.2mm</tspan>（33 维）</text>
    <text x="456" y="144" class="card-sub">• 粗尺度：<tspan class="t-mono" font-size="9.8" fill="#22211E">v=1.2mm, r=9.5mm</tspan>（33 维）</text>
    <text x="456" y="162" class="card-sub">• 3-NN 反距离插值回全体原始点（零删点）</text>
  </g>
  <!-- Internal arrow -->
  <line x1="569" y1="182" x2="569" y2="194" stroke="#2A9D8F" stroke-width="1.4" marker-end="url(#arrTeal)"/>
  <!-- Sub-block 2 -->
  <rect x="444" y="196" width="250" height="78" rx="7" fill="#F4FAF9" stroke="#2A9D8F" stroke-opacity="0.28"/>
  <g class="t-sans">
    <text x="456" y="214" class="card-title" fill="#1B6B62">L2 归一 + SO(3) 主轴规范坐标</text>
    <text x="456" y="232" class="card-sub">拼接 3 维 PCA 规范位置（×6.0）防跨部位误匹配</text>
    <rect x="456" y="242" width="226" height="22" rx="5" fill="#2A9D8F" fill-opacity="0.14"/>
    <text x="569" y="257" text-anchor="middle" class="t-sans" font-size="10.2" font-weight="600" fill="#155B53">输出 <tspan class="t-serif" font-style="italic" font-size="11.5">F</tspan><tspan font-size="8" dy="2">geo</tspan><tspan dy="-2" class="t-mono" font-size="10"> [N×69]</tspan> · 覆盖率 99.99%</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 3 LOWER: 2D FROZEN FEATURE EXTRACTION (RGB-2B)                    -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="434" y="344" width="270" height="206" rx="10" fill="#FFFDF9" stroke="#D9822B" stroke-width="1.3"/>
  </g>
  <!-- Sub-block 1 -->
  <rect x="444" y="354" width="250" height="94" rx="7" fill="#FEF9F2" stroke="#D9822B" stroke-opacity="0.30"/>
  <g class="t-sans">
    <text x="455" y="373" font-size="11.8" font-weight="600" fill="#9E5611">掩码 RGB → WideResNet50-2</text>
    <!-- Frozen Snowflake Badge -->
    <rect x="633" y="360" width="54" height="19" rx="9.5" fill="#EBF5FF" stroke="#2B6CB0" stroke-opacity="0.45"/>
    <use href="#iconSnowflake" x="645" y="369.5"/>
    <text x="668" y="373" text-anchor="middle" font-size="9.6" font-weight="600" fill="#2B6CB0">冻结</text>

    <text x="455" y="392" class="card-sub">• 按前景掩码置零背景，屏蔽桌面反光</text>
    <text x="455" y="410" class="card-sub">• ImageNet-1K 预训练 · <tspan font-weight="600" fill="#2B6CB0">全程零微调</tspan></text>
    <text x="455" y="428" class="card-sub">• 抽取 <tspan class="t-mono" font-size="9.8" fill="#22211E">layer2(512) + layer3(1024)</tspan></text>
  </g>
  <!-- Internal arrow -->
  <line x1="569" y1="448" x2="569" y2="460" stroke="#D9822B" stroke-width="1.4" marker-end="url(#arrAmber)"/>
  <!-- Sub-block 2 -->
  <rect x="444" y="462" width="250" height="78" rx="7" fill="#FEF9F2" stroke="#D9822B" stroke-opacity="0.30"/>
  <g class="t-sans">
    <text x="455" y="480" class="card-title" fill="#9E5611">局部聚合 + 随机投影像素对齐</text>
    <text x="455" y="498" class="card-sub">3×3 AvgPool → 高斯投影 1536→128 + L2 归一</text>
    <rect x="455" y="508" width="228" height="22" rx="5" fill="#D9822B" fill-opacity="0.14"/>
    <text x="569" y="523" text-anchor="middle" class="t-sans" font-size="10.2" font-weight="600" fill="#8C490A">输出 <tspan class="t-serif" font-style="italic" font-size="11.5">F</tspan><tspan font-size="8" dy="2">rgb</tspan><tspan dy="-2" class="t-mono" font-size="10"> [N×128]</tspan> · <tspan class="t-mono" font-size="9.6">pixel_index</tspan> 对齐</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 4 UPPER: 3D MEMORY BANK + LOF-5NN + S_geo VISUAL ANCHOR           -->
  <!-- ===================================================================== -->
  <!-- Offline 3D Memory Bank -->
  <g filter="url(#cardShadow)">
    <rect x="740" y="78" width="194" height="66" rx="8" fill="#F8F5FA" stroke="#6D597A" stroke-width="1.25" stroke-dasharray="4,2.5"/>
  </g>
  <use href="#iconDB" x="756" y="96"/>
  <g class="t-sans">
    <text x="769" y="99" class="card-title" fill="#523F5E">3D 正常记忆库 <tspan class="t-serif" font-style="italic">M</tspan><tspan font-size="8.5" dy="2">geo</tspan></text>
    <text x="752" y="117" class="t-mono" font-size="9.7" fill="#3D3A35">25,000 × 69 · 贪心 Coreset</text>
    <text x="752" y="134" font-size="9.5" fill="#6D597A">┄ 仅 train/good（223 帧）建库</text>
  </g>
  <!-- Offline dashed feed arrow -->
  <line x1="837" y1="144" x2="837" y2="158" stroke="#6D597A" stroke-width="1.4" stroke-dasharray="3.5,2.5" marker-end="url(#arrPlum)"/>

  <!-- Online 3D LOF Scoring -->
  <g filter="url(#cardShadow)">
    <rect x="740" y="160" width="194" height="124" rx="9" fill="#FFFDF9" stroke="#2A9D8F" stroke-width="1.3"/>
  </g>
  <g class="t-sans">
    <text x="837" y="180" text-anchor="middle" class="card-title" fill="#1B6B62">LOF-5NN 局部散度评分</text>
    <rect x="751" y="188" width="172" height="22" rx="4" fill="#E6F4F1"/>
    <text x="837" y="203" text-anchor="middle" class="t-serif" font-size="11" font-weight="600" fill="#155B53">
      <tspan font-style="italic">d</tspan><tspan font-size="7.8" dy="2">5NN</tspan><tspan dy="-2"> / max(</tspan><tspan font-style="italic">d</tspan><tspan font-size="7.8" dy="2">loc</tspan><tspan dy="-2">, med)</tspan>
    </text>
    <text x="751" y="226" class="card-sub">• 3×3 平滑 + 空洞回填 → <tspan class="t-serif" font-style="italic" font-weight="600" fill="#1B6B62">S</tspan><tspan font-size="7.8" dy="2" fill="#1B6B62">geo</tspan></text>
    <text x="751" y="244" class="card-sub">• 排除 <tspan font-weight="600" fill="#1F1E1B">2 px 边界带</tspan> 抑掠射伪影</text>
    <text x="751" y="262" class="card-sub">• Top-64 均值汇总 → <tspan class="t-serif" font-style="italic" font-weight="600" fill="#1B6B62">s</tspan><tspan font-size="7.8" dy="2" fill="#1B6B62">geo</tspan></text>
  </g>

  <!-- Arrow LOF -> Visual Anchor 3D -->
  <line x1="934" y1="222" x2="945" y2="222" stroke="#2A9D8F" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- Visual Anchor: Real 3D Heatmap -->
  <g filter="url(#cardShadow)">
    <rect x="947" y="90" width="100" height="186" rx="9" fill="#FFFDF9" stroke="#2A9D8F" stroke-opacity="0.65" stroke-width="1.2"/>
  </g>
  <g class="t-sans" text-anchor="middle">
    <text x="997" y="109" font-size="11" font-weight="600" fill="#1B6B62">纯 3D 热力图</text>
    <image href="{images['heat_3d']}" x="955" y="118" width="84" height="84" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipH3d)"/>
    <rect x="955" y="118" width="84" height="84" rx="6" fill="none" stroke="#D6D1C6" stroke-width="1"/>
    <text x="997" y="220" class="t-serif" font-size="11.2" font-weight="600" fill="#3D3A35"><tspan font-style="italic">s</tspan><tspan font-size="8" dy="2">geo</tspan><tspan dy="-2" class="t-mono" font-size="10"> = {s3}</tspan></text>
    <text x="997" y="236" class="t-mono" font-size="9.5" fill="#706B62">τ = {t3}</text>
    <rect x="956" y="245" width="82" height="20" rx="10" fill="#ECEAE4" stroke="#B5AFA4" stroke-width="0.8"/>
    <text x="997" y="259" font-size="9.5" font-weight="600" fill="#5C574F">细擦伤漏检</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 4 LOWER: 2D MEMORY BANK + LOF-5NN + S_rgb VISUAL ANCHOR           -->
  <!-- ===================================================================== -->
  <!-- Offline 2D Memory Bank -->
  <g filter="url(#cardShadow)">
    <rect x="740" y="344" width="194" height="66" rx="8" fill="#F8F5FA" stroke="#6D597A" stroke-width="1.25" stroke-dasharray="4,2.5"/>
  </g>
  <use href="#iconDB" x="756" y="362"/>
  <g class="t-sans">
    <text x="769" y="365" class="card-title" fill="#523F5E">2D 正常记忆库 <tspan class="t-serif" font-style="italic">M</tspan><tspan font-size="8.5" dy="2">rgb</tspan></text>
    <text x="752" y="383" class="t-mono" font-size="9.7" fill="#3D3A35">8,000 × 128 · 贪心 Coreset</text>
    <text x="752" y="400" font-size="9.5" fill="#6D597A">┄ 仅 train/good（223 帧）建库</text>
  </g>
  <!-- Offline dashed feed arrow -->
  <line x1="837" y1="410" x2="837" y2="424" stroke="#6D597A" stroke-width="1.4" stroke-dasharray="3.5,2.5" marker-end="url(#arrPlum)"/>

  <!-- Online 2D LOF Scoring -->
  <g filter="url(#cardShadow)">
    <rect x="740" y="426" width="194" height="124" rx="9" fill="#FFFDF9" stroke="#D9822B" stroke-width="1.3"/>
  </g>
  <g class="t-sans">
    <text x="837" y="446" text-anchor="middle" class="card-title" fill="#9E5611">LOF-5NN 局部散度评分</text>
    <rect x="751" y="454" width="172" height="22" rx="4" fill="#FDF3E7"/>
    <text x="837" y="469" text-anchor="middle" font-size="9.8" font-weight="600" fill="#8C490A">同构 5-NN 密度自适应评分</text>
    <text x="751" y="492" class="card-sub">• 5×5 平滑 + 空洞回填 → <tspan class="t-serif" font-style="italic" font-weight="600" fill="#9E5611">S</tspan><tspan font-size="7.8" dy="2" fill="#9E5611">rgb</tspan></text>
    <text x="751" y="510" class="card-sub">• 排除 <tspan font-weight="600" fill="#1F1E1B">2 px 边界带</tspan> 保持同构</text>
    <text x="751" y="528" class="card-sub">• Top-64 均值汇总 → <tspan class="t-serif" font-style="italic" font-weight="600" fill="#9E5611">s</tspan><tspan font-size="7.8" dy="2" fill="#9E5611">rgb</tspan></text>
  </g>

  <!-- Arrow LOF -> Visual Anchor 2D -->
  <line x1="934" y1="488" x2="945" y2="488" stroke="#D9822B" stroke-width="1.5" marker-end="url(#arrAmber)"/>

  <!-- Visual Anchor: Real 2D Heatmap -->
  <g filter="url(#cardShadow)">
    <rect x="947" y="356" width="100" height="186" rx="9" fill="#FFFDF9" stroke="#D9822B" stroke-opacity="0.72" stroke-width="1.2"/>
  </g>
  <g class="t-sans" text-anchor="middle">
    <text x="997" y="375" font-size="11" font-weight="600" fill="#9E5611">纯 2D 热力图</text>
    <image href="{images['heat_2d']}" x="955" y="384" width="84" height="84" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipH2d)"/>
    <rect x="955" y="384" width="84" height="84" rx="6" fill="none" stroke="#D6D1C6" stroke-width="1"/>
    <text x="997" y="486" class="t-serif" font-size="11.2" font-weight="600" fill="#9E5611"><tspan font-style="italic">s</tspan><tspan font-size="8" dy="2">rgb</tspan><tspan dy="-2" class="t-mono" font-size="10"> = {s2}</tspan></text>
    <text x="997" y="502" class="t-mono" font-size="9.5" fill="#706B62">τ = {t2}</text>
    <rect x="956" y="511" width="82" height="20" rx="10" fill="#FDF3E7" stroke="#D9822B" stroke-width="0.9"/>
    <text x="997" y="525" font-size="9.5" font-weight="600" fill="#9E5611">精准命中擦伤</text>
  </g>

  <!-- ===================================================================== -->
  <!-- COL 5: VALIDATION CALIBRATION + FUSION + FINAL OUTPUT + D/E HANDOFF   -->
  <!-- ===================================================================== -->
  <!-- Top Offline Validation Calibration -->
  <g filter="url(#cardShadow)">
    <rect x="1104" y="62" width="230" height="86" rx="8" fill="#F8F5FA" stroke="#6D597A" stroke-width="1.25" stroke-dasharray="4,2.5"/>
  </g>
  <use href="#iconBell" x="1120" y="79"/>
  <g class="t-sans">
    <text x="1134" y="83" font-size="12" font-weight="600" fill="#523F5E">离线验证集定标</text>
    <text x="1326" y="82.5" text-anchor="end" font-size="9.2" font-weight="600" fill="#6D597A">val/good · 23 帧</text>
    <text x="1115" y="104" class="t-sans" font-size="10" fill="#3D3A35">Z-score 参数：<tspan class="t-serif" font-style="italic" font-size="11">(μ, σ)</tspan><tspan font-size="7.8" dy="2">geo</tspan><tspan dy="-2"> 与 </tspan><tspan class="t-serif" font-style="italic" font-size="11">(μ, σ)</tspan><tspan font-size="7.8" dy="2">rgb</tspan></text>
    <text x="1115" y="122" class="card-sub">单边 5% 误报阈值：<tspan class="t-serif" font-style="italic" font-weight="600" fill="#A63429">τ</tspan><tspan font-size="7.8" dy="2" font-weight="600" fill="#A63429">p95</tspan><tspan dy="-2" class="t-mono" font-weight="600" fill="#A63429"> = {tf}</tspan></text>
    <text x="1115" y="139" font-size="9.2" fill="#6D597A">┄ 全程零测试集泄漏，统一双分支尺度</text>
  </g>

  <!-- Dashed arrow Calibration -> Fusion -->
  <line x1="1219" y1="148" x2="1219" y2="164" stroke="#6D597A" stroke-width="1.4" stroke-dasharray="3.5,2.5" marker-end="url(#arrPlum)"/>

  <!-- Middle Online Fusion Card -->
  <g filter="url(#cardShadow)">
    <rect x="1104" y="166" width="230" height="150" rx="9" fill="#FFFDF9" stroke="#D1493B" stroke-width="1.4"/>
  </g>
  <g class="t-sans">
    <text x="1219" y="186" text-anchor="middle" class="card-title" fill="#A63429">Z-score 双分支互补融合</text>

    <rect x="1114" y="195" width="210" height="39" rx="6" fill="#FDF6F5" stroke="#D1493B" stroke-opacity="0.25"/>
    <text x="1219" y="210" text-anchor="middle" font-size="9.6" font-weight="600" fill="#5C574F">像素级等权融合热力图</text>
    <text x="1219" y="226" text-anchor="middle" class="t-serif" font-size="11.5" font-weight="600" fill="#1F1E1B">
      <tspan font-style="italic">S</tspan><tspan font-size="7.8" dy="2">map</tspan><tspan dy="-2"> = ½ (</tspan><tspan font-style="italic">Z</tspan><tspan font-size="7.8" dy="2">geo</tspan><tspan dy="-2"> + </tspan><tspan font-style="italic">Z</tspan><tspan font-size="7.8" dy="2">rgb</tspan><tspan dy="-2">)</tspan>
    </text>

    <rect x="1114" y="240" width="210" height="39" rx="6" fill="#FDF6F5" stroke="#D1493B" stroke-opacity="0.25"/>
    <text x="1219" y="255" text-anchor="middle" font-size="9.6" font-weight="600" fill="#5C574F">物体级异常分数汇总</text>
    <text x="1219" y="271" text-anchor="middle" class="t-serif" font-size="11.5" font-weight="600" fill="#1F1E1B">
      <tspan font-style="italic">s</tspan><tspan font-size="7.8" dy="2">img</tspan><tspan dy="-2"> = max / mean(</tspan><tspan font-style="italic">z</tspan><tspan font-size="7.8" dy="2">geo</tspan><tspan dy="-2">, </tspan><tspan font-style="italic">z</tspan><tspan font-size="7.8" dy="2">rgb</tspan><tspan dy="-2">)</tspan>
    </text>

    <rect x="1114" y="285" width="210" height="22" rx="5" fill="#D1493B" fill-opacity="0.12"/>
    <text x="1219" y="300" text-anchor="middle" font-size="10.2" font-weight="600" fill="#A63429">
      <tspan class="t-serif" font-style="italic" font-size="11.5">s</tspan><tspan font-size="7.8" dy="2">img</tspan><tspan dy="-2"> &gt; </tspan><tspan class="t-serif" font-style="italic" font-size="11.5">τ</tspan><tspan font-size="7.8" dy="2">p95</tspan><tspan dy="-2">  ⇒  自动判别 OK / NG</tspan>
    </text>
  </g>

  <!-- Solid arrow Fusion -> Final Visual Card -->
  <line x1="1219" y1="316" x2="1219" y2="330" stroke="#D1493B" stroke-width="1.5" marker-end="url(#arrCrimson)"/>

  <!-- Final Visual Output Card -->
  <g filter="url(#cardShadow)">
    <rect x="1104" y="332" width="230" height="140" rx="9" fill="#FFFDF9" stroke="#D1493B" stroke-width="1.35"/>
  </g>
  <g filter="url(#imgShadow)">
    <image href="{images['heat_fused']}" x="1114" y="344" width="106" height="106" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipHfused)"/>
    <rect x="1114" y="344" width="106" height="106" rx="6" fill="none" stroke="#D1493B" stroke-opacity="0.45" stroke-width="1.1"/>
  </g>
  <text x="1167" y="463" text-anchor="middle" class="t-sans" font-size="8.8" fill="#706B62">黑框：GT 轮廓对照</text>
  <g class="t-sans">
    <text x="1231" y="360" font-size="11.5" font-weight="600" fill="#1F1E1B">多模态定位</text>
    <rect x="1231" y="368" width="90" height="20" rx="10" fill="#D1493B"/>
    <text x="1276" y="382" text-anchor="middle" font-size="9.8" font-weight="600" fill="#FFFFFF">NG · 检出缺陷</text>
    <text x="1231" y="407" class="t-serif" font-size="11.8" font-weight="700" fill="#A63429"><tspan font-style="italic">s</tspan><tspan font-size="8" dy="2">img</tspan><tspan dy="-2" class="t-mono" font-size="10.5"> = {sf}</tspan></text>
    <text x="1231" y="422" class="t-serif" font-size="10.2" fill="#706B62"><tspan font-style="italic">τ</tspan><tspan font-size="7.5" dy="2">p95</tspan><tspan dy="-2" class="t-mono" font-size="9.3"> = {tf}</tspan></text>
    <line x1="1231" y1="431" x2="1322" y2="431" stroke="#E5DFD5" stroke-width="1"/>
    <text x="1231" y="446" font-size="9.8" font-weight="600" fill="#1D3557">I-AUROC <tspan class="t-serif" font-size="11.2" fill="#D1493B">0.952</tspan></text>
    <text x="1231" y="461" font-size="9.8" font-weight="600" fill="#1D3557">F1 Score <tspan class="t-serif" font-size="11.2" fill="#1B6B62">0.908</tspan></text>
  </g>

  <!-- Downstream Handoff: Module D & Module E -->
  <line x1="1160" y1="472" x2="1160" y2="485" stroke="#1D3557" stroke-width="1.3" marker-end="url(#arrIndigo)"/>
  <line x1="1278" y1="472" x2="1278" y2="485" stroke="#5C677D" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrPlum)"/>

  <rect x="1104" y="487" width="112" height="63" rx="7" fill="#EBF0F6" stroke="#1D3557" stroke-opacity="0.38"/>
  <g class="t-sans" text-anchor="middle">
    <text x="1160" y="506" font-size="10.8" font-weight="600" fill="#1D3557">模块 D · 展示交付</text>
    <text x="1160" y="523" font-size="9.4" fill="#3D3A35">统一色标四联图</text>
    <text x="1160" y="538" font-size="9.4" fill="#3D3A35">离线 HTML / CSV</text>
  </g>

  <rect x="1222" y="487" width="112" height="63" rx="7" fill="#EFECE4" stroke="#5C677D" stroke-opacity="0.45" stroke-dasharray="3.5,2"/>
  <use href="#iconLock" x="1236" y="502"/>
  <g class="t-sans" text-anchor="middle">
    <text x="1283" y="506" font-size="10.8" font-weight="600" fill="#3D3A35">模块 E · 评测</text>
    <text x="1278" y="523" font-size="9.4" fill="#5C574F">仅此独立接入 GT</text>
    <text x="1278" y="538" font-size="9.4" fill="#5C574F">AUROC / AUPRO</text>
  </g>

  <!-- ===================================================================== -->
  <!-- INTER-COLUMN ORTHOGONAL CONNECTORS (ZERO CROSSINGS)                   -->
  <!-- ===================================================================== -->
  <!-- 1. Col 1 -> Col 2 -->
  <line x1="166" y1="305" x2="194" y2="305" stroke="#1D3557" stroke-width="1.7" marker-end="url(#arrIndigo)"/>

  <!-- 2. Col 2 -> Col 3 (Rounded 2-way orthogonal fork) -->
  <path d="M 384 305 L 399 305 Q 405 305 405 299 L 405 187 Q 405 181 411 181 L 432 181"
        fill="none" stroke="#2A9D8F" stroke-width="1.7" marker-end="url(#arrTeal)"/>
  <path d="M 384 305 L 399 305 Q 405 305 405 311 L 405 441 Q 405 447 411 447 L 432 447"
        fill="none" stroke="#D9822B" stroke-width="1.7" marker-end="url(#arrAmber)"/>
  <!-- Junction dot -->
  <circle cx="405" cy="305" r="3.2" fill="#1D3557"/>

  <!-- Fork Edge Pills (centered cleanly in 384..424 gap) -->
  <rect x="389" y="222" width="32" height="17" rx="4" fill="#F7F5F0" stroke="#2A9D8F" stroke-opacity="0.5"/>
  <text x="405" y="234" text-anchor="middle" class="t-mono" font-size="9.2" font-weight="600" fill="#1B6B62">N×3</text>

  <rect x="389" y="372" width="32" height="17" rx="4" fill="#F7F5F0" stroke="#D9822B" stroke-opacity="0.55"/>
  <text x="405" y="384" text-anchor="middle" class="t-mono" font-size="9.2" font-weight="600" fill="#9E5611">RGB</text>

  <!-- 3. Col 3 -> Col 4 (Two parallel straight arrows into Online Scoring) -->
  <line x1="704" y1="235" x2="738" y2="235" stroke="#2A9D8F" stroke-width="1.7" marker-end="url(#arrTeal)"/>
  <text x="721" y="227" text-anchor="middle" class="t-mono edge-tag" fill="#1B6B62">69D</text>

  <line x1="704" y1="501" x2="738" y2="501" stroke="#D9822B" stroke-width="1.7" marker-end="url(#arrAmber)"/>
  <text x="721" y="493" text-anchor="middle" class="t-mono edge-tag" fill="#9E5611">128D</text>

  <!-- 4. Col 4 -> Col 5 (Two non-overlapping orthogonal paths into Fusion Card) -->
  <path d="M 1047 183 L 1069 183 Q 1075 183 1075 189 L 1075 214 Q 1075 220 1081 220 L 1102 220"
        fill="none" stroke="#2A9D8F" stroke-width="1.7" marker-end="url(#arrTeal)"/>
  <path d="M 1047 449 L 1069 449 Q 1075 449 1075 443 L 1075 268 Q 1075 262 1081 262 L 1102 262"
        fill="none" stroke="#D9822B" stroke-width="1.7" marker-end="url(#arrAmber)"/>

  <!-- Merge Edge Labels (centered cleanly inside 1056..1094 gap) -->
  <rect x="1060" y="156" width="30" height="17" rx="4" fill="#F7F5F0" stroke="#2A9D8F" stroke-opacity="0.45"/>
  <text x="1075" y="168" text-anchor="middle" class="t-serif" font-size="10.2" font-weight="600" fill="#1B6B62"><tspan font-style="italic">S</tspan><tspan font-size="7.2" dy="1.8">geo</tspan></text>

  <rect x="1060" y="346" width="30" height="17" rx="4" fill="#F7F5F0" stroke="#D9822B" stroke-opacity="0.5"/>
  <text x="1075" y="358" text-anchor="middle" class="t-serif" font-size="10.2" font-weight="600" fill="#9E5611"><tspan font-style="italic">S</tspan><tspan font-size="7.2" dy="1.8">rgb</tspan></text>

  <!-- ===================================================================== -->
  <!-- BOTTOM LEGEND & ARCHITECTURAL INVARIANT BAR (y = 580..634)            -->
  <!-- ===================================================================== -->
  <rect x="16" y="580" width="1328" height="52" rx="9" fill="#EFECE4" stroke="#D6D1C6" stroke-width="1.1"/>
  <g class="t-sans">
    <!-- Legend 1: Online -->
    <line x1="34" y1="606" x2="62" y2="606" stroke="#1D3557" stroke-width="1.8" marker-end="url(#arrIndigo)"/>
    <text x="70" y="610" class="legend-txt"><tspan font-weight="600" fill="#1D3557">在线推理流</tspan>（927 ms/帧）</text>

    <!-- Legend 2: Offline -->
    <line x1="226" y1="606" x2="254" y2="606" stroke="#6D597A" stroke-width="1.8" stroke-dasharray="4,2.5" marker-end="url(#arrPlum)"/>
    <text x="262" y="610" class="legend-txt"><tspan font-weight="600" fill="#523F5E">离线无监督流</tspan>（仅正常件建库/定标）</text>

    <!-- Legend 3: Frozen -->
    <use href="#iconSnowflake" x="488" y="606"/>
    <text x="500" y="610" class="legend-txt"><tspan font-weight="600" fill="#2B6CB0">冻结权重</tspan>（全程零网络训练）</text>

    <!-- Legend 4: GT Lock -->
    <use href="#iconLock" x="674" y="605"/>
    <text x="686" y="610" class="legend-txt"><tspan font-weight="600" fill="#3D3A35">GT 隔离</tspan>（不进入预测链路）</text>

    <!-- Right-aligned Contract Pill -->
    <rect x="868" y="591" width="462" height="30" rx="6" fill="#FFFDF9" stroke="#1D3557" stroke-opacity="0.22"/>
    <text x="1099" y="610" text-anchor="middle" font-size="10.8" fill="#1D3557">
      <tspan font-weight="600">核心工程契约：</tspan><tspan class="t-mono" font-size="10.2">points[i] ↔ pixel_index[i]</tspan> 全程零删点 · 跨样本统一色标
    </text>
  </g>
</svg>"""


def write_standalone_preview(svg: str, out_html: Path) -> None:
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slide 3 · 系统双分支总架构流程图预览</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    min-height: 100%;
    background: #F7F5F0;
    color: #1F1E1B;
    font-family: "PingFang SC", "Noto Sans SC", "Microsoft YaHei", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .slide-frame {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 28px 34px 22px;
  }}
  .sec-tag {{
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #2A9D8F;
    margin-bottom: 4px;
  }}
  h2 {{
    font-family: "Songti SC", "Noto Serif SC", Georgia, serif;
    font-size: 28px;
    font-weight: 600;
    color: #1F1E1B;
    margin-bottom: 6px;
  }}
  p.lead {{
    font-size: 14.5px;
    color: #5C574F;
    margin-bottom: 14px;
    line-height: 1.55;
  }}
  .diagram-host {{
    width: 100%;
  }}
</style>
</head>
<body>
  <div class="slide-frame">
    <div class="sec-tag">02 · 系统端到端架构（RGBD-2B）</div>
    <h2>共享前景净化 → 3D 几何与 2D 冻结外观双分支互补融合</h2>
    <p class="lead">实线表示单帧在线推理（&lt; 1 s），虚线表示仅基于正常训练/验证样本的离线建库与尺度标定；以下实测流例展示同一螺纹浅擦伤样本（thread/000）经双支路互补后精准检出的全过程。</p>
    <div class="diagram-host">
      {svg}
    </div>
  </div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def write_chat_visual(svg: str, out_html: Path) -> None:
    """Write an Orca inline-visual HTML file referencing local PNGs (no base64, no CDN)."""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: var(--background, #F7F5F0);
    color: var(--foreground, #1F1E1B);
    font-family: var(--font-sans, "PingFang SC", "Noto Sans SC", system-ui, sans-serif);
    -webkit-font-smoothing: antialiased;
  }}
  .paper-stage {{
    background: #F7F5F0;
    border-radius: var(--radius, 10px);
    padding: 18px 18px 14px;
    border: 1px solid var(--border, #D6D1C6);
  }}
  .stage-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }}
  .stage-title {{
    font-size: 16px;
    font-weight: 600;
    color: #1F1E1B;
  }}
  .stage-sub {{
    font-size: 12px;
    color: #5C574F;
  }}
</style>
</head>
<body>
  <div class="paper-stage">
    <div class="stage-head">
      <div class="stage-title">Slide 3 · RGBD-2B 双分支无监督缺陷检测总架构图（矢量 SVG + 实测样本流例）</div>
      <div class="stage-sub">示例：thread/000 · 3D 漏检 (1.26) + 2D 命中 (1.51) → 融合检出 (4.14 &gt; 1.75)</div>
    </div>
    {svg}
  </div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-out", type=Path, default=ROOT / "presentation" / "arch_preview.html")
    parser.add_argument("--chat-dir", type=Path, default=None)
    parser.add_argument("--chat-name", default="slide3-arch-v1.html")
    args = parser.parse_args()

    # 1. Self-contained base64 preview for Slide 3 / standalone browser inspection
    images_b64, meta = render_arch_assets(out_dir=None)
    svg_b64 = build_arch_svg(images_b64, meta)
    write_standalone_preview(svg_b64, args.preview_out)
    print(f"Wrote standalone preview: {args.preview_out} ({args.preview_out.stat().st_size / 1024:.1f} KB)")

    # 2. Optional Orca inline visual using local PNG files
    if args.chat_dir is not None:
        images_files, _ = render_arch_assets(out_dir=args.chat_dir)
        svg_local = build_arch_svg(images_files, meta)
        chat_html = args.chat_dir / args.chat_name
        write_chat_visual(svg_local, chat_html)
        print(f"Wrote chat visual: {chat_html} ({chat_html.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
