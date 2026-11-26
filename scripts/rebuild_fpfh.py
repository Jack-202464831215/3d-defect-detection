"""在本机重建 FPFH 正常特征库。

背景：交付的 `fpfh_full/model.npz` 里 feature_id 由「配置 + open3d/numpy/scipy 版本」
哈希得到，换环境后与查询特征对不上，`Detector.predict` 会拒绝。因此需要在目标环境重建。

用法::

    python scripts/rebuild_fpfh.py --category cable_gland
    python scripts/rebuild_fpfh.py --category cable_gland --limit 3   # 先测速

依赖：open3d（B 的 FPFH 实现需要）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.registry import load_modules                       # noqa: E402

_HANDOFF = ROOT
if str(_HANDOFF) not in sys.path:                           # 对方的包用绝对导入
    sys.path.insert(0, str(ROOT))

from features.cache import cached_features                  # noqa: E402
from features.descriptors import FeatureConfig              # noqa: E402
from modules.c import Detector                              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data" / "mvtec3d"))
    ap.add_argument("--category", default="cable_gland")
    ap.add_argument("--capacity", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 帧（测速用）")
    ap.add_argument("--cache-dir", default=str(ROOT / "outputs" / "cache"))
    ap.add_argument("--out", default=str(ROOT / "models" / "fpfh_model_local.npz"))
    args = ap.parse_args()

    try:
        import open3d  # noqa: F401
    except ImportError:
        print("[缺少依赖] 本机没有 open3d，FPFH 无法计算。请先安装：\n"
              "  pip install open3d -i https://pypi.tuna.tsinghua.edu.cn/simple\n"
              f"当前 numpy {np.__version__}", file=sys.stderr)
        return 2

    mods = load_modules("real")
    pilot = ROOT / "models" / "fpfh_pilot.json"
    config = FeatureConfig(**json.loads(pilot.read_text(encoding="utf-8"))["trials"][1]["config"])
    print(f"[配置] normal_radius={config.normal_radius_m:.5f} m  "
          f"fpfh_radius={config.fpfh_radius_m:.5f} m")
    print(f"[配置] feature_id = {config.feature_id}")

    items = mods.list_samples(args.data_root, args.category)
    train = [i for i in items if i["split"] == "train" and i["defect"] == "good"]
    val = [i for i in items if i["split"] == "validation" and i["defect"] == "good"]
    if args.limit:
        train = train[: args.limit]
    print(f"[数据] 训练 {len(train)} 帧，验证 {len(val)} 帧")

    cache = Path(args.cache_dir)
    t_start = time.perf_counter()
    state = {"n": 0}

    def stream():
        """逐帧产出 (sample, features)，避免把 223 帧特征全部驻留内存。"""
        for it in train:
            sample = mods.load_sample(it["path"])
            result, hit = cached_features(sample, config, cache)
            state["n"] += 1
            if state["n"] % 20 == 0 or state["n"] == len(train):
                el = time.perf_counter() - t_start
                print(f"  [{state['n']}/{len(train)}] 累计 {el/60:.1f} min，"
                      f"缓存命中={hit}，有效特征 "
                      f"{int(result.feature_valid_mask.sum()):,}/"
                      f"{len(result.feature_valid_mask):,}", flush=True)
            yield sample, result

    t0 = time.perf_counter()
    det = Detector()
    det.fit(stream(), capacity=args.capacity, seed=args.seed)
    fit_s = time.perf_counter() - t0
    out = Path(args.out)
    det.save(out)
    print(f"[建库] bank=({args.capacity}, 33)  "
          f"耗时 {fit_s:.1f}s  model_id={det.model_id}")
    print(f"[保存] {out}")

    rows = []
    for it in val:
        sample = mods.load_sample(it["path"])
        result, _ = cached_features(sample, config, cache)
        pred = det.predict(sample, result)
        np.testing.assert_equal(pred["score_map"].ravel()[sample.pixel_index],
                                pred["point_scores"])
        rows.append({"sample_id": sample.sample_id, "image_score": pred["image_score"],
                     "valid_points": int(pred["prediction_valid_mask"].sum())})
    report = {"model_id": det.model_id, "feature_id": config.feature_id,
              "train_frames": len(train), "bank_size": args.capacity,
              "fit_seconds": fit_s, "numpy": np.__version__,
              "open3d": __import__("open3d").__version__, "validation": rows}
    (out.parent / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[验证] {len(rows)} 帧，回填一致性全部通过 -> {out.parent/'validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
