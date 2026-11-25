"""MVTec 3D-AD 参考读取器（临时，供 A 接管）。

这不是 D 的正式职责，而是在 A 交付 `modules/a.py` 之前，让 D 能用**真实数据**
联调界面的一份参考实现。A 可以直接复制过去改名、加缓存、加数据划分清单。

已核实的真实数据事实（bagel 类实测）
------------------------------------
* `xyz/*.tiff`：800×800×3，float32，**单位已是米**，不需要毫米换算；
* 无效点：三个通道全为 0（占比约 16%），**不是 NaN**；
* `rgb/*.png`：与 xyz 同分辨率的 8 位 RGB；
* 目录：`<类别>/{train,validation}/good/{rgb,xyz}`，`<类别>/test/<缺陷>/{rgb,xyz,gt}`；
* 缺陷类型示例：combined / contamination / crack / hole / good。
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional

import numpy as np

try:
    import tifffile
except ImportError:                                  # pragma: no cover
    tifffile = None

from PIL import Image

from app.contracts import Sample

PREPROCESS_ID = "mvtec3d-ref-v1"
RGB_SUFFIX = ".png"


def _read_xyz(path: str) -> np.ndarray:
    if tifffile is None:
        raise RuntimeError("需要 tifffile 读取 .tiff，请先 pip install tifffile")
    a = np.asarray(tifffile.imread(path), dtype=np.float32)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"XYZ 图应为 H×W×3，实际 {a.shape}: {path}")
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _read_rgb(path: str, shape) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"))
    if img.shape[:2] != tuple(shape):
        from PIL import Image as _I
        img = np.asarray(_I.fromarray(img).resize((shape[1], shape[0]), _I.BILINEAR))
    return img.astype(np.uint8)


def remove_background_plane(points: np.ndarray, thresh: float = 0.0015,
                            iters: int = 300, seed: int = 0) -> np.ndarray:
    """RANSAC 拟合主平面并返回**保留**掩码（True = 前景）。

    MVTec 3D-AD 的扫描包含物体所在的背景平面（深度近似恒定、面积很大），
    不剔除会让后续 FPFH / 最近邻匹配完全被背景主导。
    """
    rng = np.random.default_rng(seed)
    n = len(points)
    if n < 100:
        return np.ones(n, dtype=bool)
    sub = points[rng.choice(n, min(n, 4000), replace=False)]
    best_inl, best_cnt = None, -1
    for _ in range(iters):
        idx = rng.choice(len(sub), 3, replace=False)
        a, b, c = sub[idx]
        nrm = np.cross(b - a, c - a)
        norm = np.linalg.norm(nrm)
        if norm < 1e-9:
            continue
        nrm = nrm / norm
        d = -float(nrm @ a)
        cnt = int((np.abs(sub @ nrm + d) < thresh).sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, (nrm, d)
    if best_inl is None or best_cnt < len(sub) * 0.1:
        return np.ones(n, dtype=bool)
    nrm, d = best_inl
    return np.abs(points @ nrm + d) >= thresh


def load_sample(xyz_path: str, sample_id: Optional[str] = None,
                category: Optional[str] = None,
                drop_plane: bool = True) -> Sample:
    """从 xyz tiff 读取一个样本；rgb 按同名文件自动查找。"""
    xyz_path = str(xyz_path)
    cat_dir = os.path.dirname(os.path.dirname(xyz_path))       # .../train/good 或 .../test/hole
    stem = os.path.splitext(os.path.basename(xyz_path))[0]
    rgb_path = os.path.join(os.path.dirname(cat_dir), "rgb", stem + RGB_SUFFIX)
    if not os.path.exists(rgb_path):
        rgb_path = os.path.join(cat_dir, "rgb", stem + RGB_SUFFIX)

    xyz = _read_xyz(xyz_path)
    h, w = xyz.shape[:2]
    valid = np.any(xyz != 0.0, axis=-1)                        # 无效点 = 全 0
    rgb = (_read_rgb(rgb_path, (h, w)) if os.path.exists(rgb_path)
           else np.zeros((h, w, 3), np.uint8))

    flat = np.flatnonzero(valid.ravel())
    pts_all = xyz.reshape(-1, 3)[flat].astype(np.float32)      # 已是米

    if drop_plane:
        keep = remove_background_plane(pts_all)
        flat, pts_all = flat[keep], pts_all[keep]

    points = pts_all
    valid_after = np.zeros_like(valid)
    valid_after.ravel()[flat] = True

    if category is None:
        parts = xyz_path.replace("\\", "/").split("/")
        category = parts[-5] if len(parts) >= 5 else "unknown"
    if sample_id is None:
        sample_id = f"{category}/{parts[-3]}/{stem}" if len(parts) >= 3 else stem

    return Sample(
        sample_id=sample_id, category=category, rgb=rgb, points=points,
        pixel_index=flat.astype(np.int64), image_shape=(h, w),
        input_valid_mask=valid_after, preprocess_id=PREPROCESS_ID,
    )


def list_samples(root: str, category: str) -> List[Dict]:
    """列出某类别的全部样本（供 D 的批量演示与 E 的评测使用）。

    返回每条记录：{sample_id, path, category, split, defect, label}
    label 仅在 test/<defect> 下非 None —— 该字段只允许 E 与“真实标注对照”使用。
    """
    out: List[Dict] = []
    base = os.path.join(root, category)
    for split in ("train", "validation"):
        for p in sorted(glob.glob(os.path.join(base, split, "good", "xyz", "*.tiff"))):
            out.append({"sample_id": f"{category}/{split}/good/{os.path.basename(p)}",
                        "path": p, "category": category, "split": split,
                        "defect": "good", "label": None})
    for p in sorted(glob.glob(os.path.join(base, "test", "*", "xyz", "*.tiff"))):
        defect = p.replace("\\", "/").split("/")[-3]
        label = None if defect == "good" else defect
        out.append({"sample_id": f"{category}/test/{defect}/{os.path.basename(p)}",
                    "path": p, "category": category, "split": "test",
                    "defect": defect, "label": label})
    return out


def load_gt_mask(xyz_path: str) -> Optional[np.ndarray]:
    """读取缺陷掩码（与 xyz 同尺寸，前景=缺陷）。仅供评测/对照使用。"""
    d = os.path.dirname(str(xyz_path))
    stem = os.path.splitext(os.path.basename(str(xyz_path)))[0]
    gt_dir = os.path.join(os.path.dirname(d), "gt")
    for cand in (os.path.join(gt_dir, stem + ".png"),
                 os.path.join(gt_dir, stem + "_gt.png"),
                 os.path.join(gt_dir, stem + "_mask.png")):
        if os.path.exists(cand):
            m = np.asarray(Image.open(cand))
            if m.ndim == 3:
                m = m[..., 0]
            return m > 0
    return None
