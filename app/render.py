"""可视化：把一次预测渲染成四联图。

设计约束（来自《分工范围.md》）：
* 界面只负责“显示”，不得重新计算异常分数；
* 跨样本必须使用**统一色标**，否则每张图各自拉伸会让所有样本看起来都有缺陷；
* 使用模拟数据时必须在图与页面上明确标注。
"""
from __future__ import annotations

import io
import os
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.contracts import Prediction, Sample

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "STHeiti",
                                  "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CMAP = "inferno"
MAX_DISPLAY_POINTS = 20000       # 仅用于显示；评分始终使用全部点


def _subsample(n: int, limit: int = MAX_DISPLAY_POINTS,
               seed: int = 0) -> Optional[np.ndarray]:
    if n <= limit:
        return None
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, limit, replace=False))


def make_figure(sample: Sample, pred: Prediction,
                vmax: float, threshold: Optional[float] = None,
                gt_mask: Optional[np.ndarray] = None,
                title_suffix: str = "", is_mock: bool = False,
                size: Tuple[float, float] = (13.0, 4.2), vmin: float = 0.0):
    """返回 matplotlib Figure（不落盘，便于嵌入 HTML 或直接显示）。"""
    fig = plt.figure(figsize=size, dpi=110)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.2, 1.0, 1.1], wspace=0.3)

    # ---- 1. 输入 RGB ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(sample.rgb)
    ax0.set_title("输入 RGB", fontsize=10)
    ax0.axis("off")

    # ---- 2. 点云（按分数着色，仅显示子采样）----
    ax1 = fig.add_subplot(gs[0, 1], projection="3d")
    pts, sc = sample.points, pred.point_scores
    idx = _subsample(len(pts))
    if idx is not None:
        pts, sc = pts[idx], sc[idx]
    finite = np.isfinite(sc)
    if (~finite).any():
        pts_inv = pts[~finite]
        ax1.scatter(pts_inv[:, 0], pts_inv[:, 1], pts_inv[:, 2],
                    c="#cccccc", s=0.8, alpha=0.35, linewidths=0)
    if finite.any():
        pts_f, sc_f = pts[finite], sc[finite]
        order = np.argsort(sc_f)                # 高的画在上层，且排除 NaN
        ax1.scatter(pts_f[order, 0], pts_f[order, 1], pts_f[order, 2],
                    c=sc_f[order], cmap=CMAP, vmin=vmin, vmax=vmax, s=1.6, linewidths=0)
    ax1.view_init(elev=40, azim=-60)
    span = np.ptp(pts, axis=0)
    span = np.maximum(span, span.max() * 0.12)
    ax1.set_box_aspect(tuple(span / span.max()))
    ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_zticks([])
    ax1.set_title("三维点云着色", fontsize=10)

    # ---- 3. 热力图（统一色标）----
    ax2 = fig.add_subplot(gs[0, 2])
    base = sample.rgb.astype(np.float32) / 255.0
    heat = np.nan_to_num(pred.score_map, nan=0.0)
    m = pred.prediction_valid_mask
    norm = np.clip((heat - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    colors = plt.get_cmap(CMAP)(norm)[..., :3]
    alpha = np.where(m, np.clip(norm * 0.85, 0.0, 0.85), 0.0)[..., None]
    ax2.imshow(base * (1.0 - alpha) + colors * alpha)
    ax2.text(0.5, -0.04, f"色标 {vmin:.4f} – {vmax:.4f}", transform=ax2.transAxes,
             ha="center", va="top", fontsize=8)
    if gt_mask is not None and np.any(gt_mask):
        ax2.contour(np.asarray(gt_mask, dtype=float), levels=[0.5], colors=["#00e5ff"], linewidths=1.2)
        ax2.set_title("异常热力图与真值边界", fontsize=10)
    else:
        ax2.set_title("异常热力图", fontsize=10)
    ax2.axis("off")


    # ---- 4. 分数分布 ----
    ax3 = fig.add_subplot(gs[0, 3])
    vals = pred.point_scores[np.isfinite(pred.point_scores)]
    if vals.size > 0:
        ax3.hist(vals, bins=60, color="#2b7bba", alpha=0.85)
    else:
        ax3.text(0.5, 0.5, "无有效预测分数", ha="center", va="center",
                 transform=ax3.transAxes, color="#888888", fontsize=9)
    if threshold is not None:
        ax3.axvline(threshold, color="#d1495b", ls="--", lw=1.2,
                    label=f"阈值 {threshold:.3f}")
        ax3.legend(fontsize=8)
    ax3.set_title(f"点级分数分布", fontsize=10)
    ax3.set_xlabel("异常分数")
    ax3.tick_params(labelsize=8)
    ax3.grid(alpha=0.25)

    score_txt = f"{pred.image_score:.4f}" if np.isfinite(pred.image_score) else "NaN"
    head = (f"{sample.sample_id}  |  类别 {sample.category}  |  "
            f"物体分数 {score_txt}  |  状态 {pred.status}"
            + (f"  |  {title_suffix}" if title_suffix else ""))
    if is_mock:
        head += "   【模拟数据 · 非真实算法输出】"
    fig.suptitle(head, fontsize=10.5, y=1.02)
    return fig


def figure_to_bytes(fig, fmt: str = "png", dpi: int = 110) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", facecolor="#F7F5F0")
    plt.close(fig)
    return buf.getvalue()


def save_figure(fig, path: str, dpi: int = 110) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="#F7F5F0")
    plt.close(fig)
    return path
