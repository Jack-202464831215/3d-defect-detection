"""A 模块适配器：把 preprocessing/mvtec.py 接入 D 的契约。

A 的 `Sample` 字段与 `app/contracts.Sample` 完全一致，这里只做两件事：
1. 保证仓库根目录在 sys.path 上（对方用绝对导入 `from preprocessing.mvtec import ...`）；
2. 把「文件路径」适配成对方需要的 `ScanRef`。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocessing.mvtec import ScanRef, discover_scans as _discover  # noqa: E402
from preprocessing.mvtec import load_sample as _load_sample          # noqa: E402

PREPROCESS_ID = "mvtec-v2-fg-m-to-m-p2.5-e1-j3"


def _scan_ref_from_path(path) -> ScanRef:
    """从 .../<类别>/<split>/<group>/xyz/<name>.tiff 反推 ScanRef。"""
    p = Path(path)
    if p.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"需要 xyz 的 tif/tiff 文件，实际 {p.name}")
    group_dir = p.parent.parent
    split_dir = group_dir.parent
    base = split_dir.parent
    rgb = group_dir / "rgb" / (p.stem + ".png")
    if not rgb.exists():
        raise FileNotFoundError(f"找不到对应 RGB: {rgb}")
    return ScanRef(base.name, split_dir.name, group_dir.name, p, rgb)


def load_sample(path, source_unit: str = "m", foreground: bool = True,
                plane_thresh_m: float = 0.0025, border_erode_px: int = 1,
                jump_thresh_m: float = 0.003, **_):
    return _load_sample(
        _scan_ref_from_path(path), source_unit,
        foreground=foreground,
        plane_thresh_m=plane_thresh_m,
        border_erode_px=border_erode_px,
        jump_thresh_m=jump_thresh_m,
    )


def list_samples(root, category: str) -> List[Dict]:
    scans, issues = _discover(Path(root), category)
    if issues:
        raise ValueError("数据发现问题：\n" + "\n".join(issues))
    return [{"sample_id": r.sample_id, "path": str(r.xyz_path), "category": r.category,
             "split": r.split, "defect": r.group,
             "label": (r.group if (r.split == "test" and r.group != "good") else None)}
            for r in scans]


def load_gt_mask(xyz_path):
    """真实缺陷掩码（独立接口，仅供评测/对照显示）。"""
    import numpy as np
    from PIL import Image
    from preprocessing.annotations import load_test_ground_truth
    ref = _scan_ref_from_path(xyz_path)
    with Image.open(ref.rgb_path) as im:
        shape = (im.size[1], im.size[0])
    return np.asarray(load_test_ground_truth(ref, shape), dtype=bool)
