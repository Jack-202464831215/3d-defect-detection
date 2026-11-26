"""在 cable_gland 全测试集上对比 XYZ 基线 / FPFH / 点数基线。

输出 outputs/cable_gland_eval.json，并打印逐缺陷类型的分数与图像级 AUROC。

为什么必须带「点数基线」：正常帧与缺陷帧的有效点数相差约 10%，
仅用点数就能把两者分开，不报这个基线就无法说明增益来自几何。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_HANDOFF = ROOT
if str(_HANDOFF) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.registry import load_modules                      # noqa: E402
from features.cache import cached_features                 # noqa: E402
from features.descriptors import FeatureConfig             # noqa: E402
from modules.c import Detector                             # noqa: E402


def main() -> int:
    mods = load_modules("real")
    items = [i for i in mods.list_samples(str(ROOT / "data" / "mvtec3d"), "cable_gland")
             if i["split"] == "test"]
    print(f"测试帧 {len(items)}")

    pilot = json.loads((ROOT / "models" / "fpfh_pilot.json").read_text(encoding="utf-8"))
    fpfh_cfg = FeatureConfig(**pilot["trials"][1]["config"])
    xyz_cfg = FeatureConfig("xyz")
    cache = ROOT / "outputs" / "cache"

    det_f = Detector(ROOT / "models" / "fpfh_model_local.npz")
    det_x = Detector(ROOT / "models" / "xyz_model.npz")
    print(f"FPFH model_id {det_f.model_id}  |  XYZ model_id {det_x.model_id}")

    rows = []
    for k, it in enumerate(items, 1):
        sample = mods.load_sample(it["path"])
        f_f, _ = cached_features(sample, fpfh_cfg, cache)
        f_x = __import__("features.descriptors", fromlist=["extract_features"]) \
            .extract_features(sample, xyz_cfg)
        pf = det_f.predict(sample, f_f)
        px = det_x.predict(sample, f_x)
        rows.append({"sample_id": sample.sample_id, "defect": it["defect"],
                     "is_anomaly": it["defect"] != "good",
                     "n_points": int(len(sample.points)),
                     "score_fpfh": float(pf["image_score"]),
                     "score_xyz": float(px["image_score"]),
                     "t_fpfh": float(pf["timing"]["predict_seconds"])})
        if k % 20 == 0 or k == len(items):
            print(f"  {k}/{len(items)}", flush=True)

    y = np.array([r["is_anomaly"] for r in rows])
    sf = np.array([r["score_fpfh"] for r in rows])
    sx = np.array([r["score_xyz"] for r in rows])
    sn = -np.array([r["n_points"] for r in rows], dtype=float)

    res = {
        "category": "cable_gland", "n_test": len(rows),
        "auroc": {"fpfh": float(roc_auc_score(y, sf)),
                  "xyz": float(roc_auc_score(y, sx)),
                  "point_count": float(roc_auc_score(y, sn))},
        "per_defect": {},
        "fpfh_seconds_mean": float(np.mean([r["t_fpfh"] for r in rows])),
    }
    for d in sorted({r["defect"] for r in rows}):
        v = np.array([r["score_fpfh"] for r in rows if r["defect"] == d])
        res["per_defect"][d] = {"n": int(len(v)), "median": float(np.median(v)),
                                "min": float(v.min()), "max": float(v.max())}

    out = ROOT / "outputs" / "cable_gland_eval.json"
    out.write_text(json.dumps({"summary": res, "rows": rows}, indent=1, ensure_ascii=False),
                   encoding="utf-8")

    print("\n缺陷类型   n   FPFH中位数   min        max")
    for d, v in res["per_defect"].items():
        print(f"{d:<10}{v['n']:>3}   {v['median']:>9.3f}  {v['min']:>9.3f}  {v['max']:>9.3f}")
    print("\n图像级 AUROC（good vs 异常）")
    print(f"  FPFH        : {res['auroc']['fpfh']:.4f}")
    print(f"  XYZ 基线    : {res['auroc']['xyz']:.4f}")
    print(f"  点数基线    : {res['auroc']['point_count']:.4f}")
    print(f"\nFPFH 单帧预测耗时均值 {res['fpfh_seconds_mean']*1000:.1f} ms -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
