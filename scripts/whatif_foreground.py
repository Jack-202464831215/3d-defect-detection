"""对照实验（诊断用）：去掉背景平面后，FPFH 能否恢复检测能力。

这是一次 **what-if 分析**，不是正式交付：
背景剔除属于 A 的职责，A 当前明确「保留背景、不做物体分割」。
本脚本只用来给 A/C 一个量化目标——去掉背景到底值多少 AUROC。

做法：加载样本后用 RANSAC 剔除主平面（保持 pixel_index 对齐），
其余流程与正式评测完全一致（同一套 FPFH 配置、同一套建库与评分）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_HANDOFF = ROOT
if str(_HANDOFF) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.contracts import Sample                               # noqa: E402
from app.reference.a_mvtec_reader import remove_background_plane   # noqa: E402
from app.registry import load_modules                          # noqa: E402
from features.descriptors import FeatureConfig, extract_features  # noqa: E402
from modules.c import Detector                                 # noqa: E402
import modules.a as ma                                         # noqa: E402


def load_fg(path) -> Sample:
    s = ma.load_sample(path)
    keep = remove_background_plane(s.points)
    pixels = s.pixel_index[keep]
    # C 会校验 pixel_index == flatnonzero(input_valid_mask)，去背景后必须同步重建掩码
    mask = np.zeros(int(s.image_shape[0]) * int(s.image_shape[1]), dtype=bool)
    mask[pixels] = True
    return Sample(s.sample_id, s.category, s.rgb, s.points[keep], pixels,
                  tuple(s.image_shape), mask.reshape(s.image_shape),
                  s.preprocess_id + "+fg")


def agg(s: np.ndarray) -> dict:
    v = s[np.isfinite(s)]
    if v.size == 0:
        return {}
    k1 = max(1, int(round(v.size * 0.01)))
    return {"max": float(v.max()), "p99": float(np.percentile(v, 99)),
            "top1": float(np.sort(v)[-k1:].mean()), "mean": float(v.mean())}


def main() -> int:
    mods = load_modules("real")
    root = str(ROOT / "data" / "mvtec3d")
    items = mods.list_samples(root, "cable_gland")
    train = [i for i in items if i["split"] == "train" and i["defect"] == "good"]
    tests = [i for i in items if i["split"] == "test"]
    pilot = json.loads((ROOT / "models" / "fpfh_pilot.json").read_text(encoding="utf-8"))
    cfg = FeatureConfig(**pilot["trials"][1]["config"])

    print(f"[前景版] 训练 {len(train)} / 测试 {len(tests)}", flush=True)

    def stream():
        for k, it in enumerate(train, 1):
            s = load_fg(it["path"])
            yield s, extract_features(s, cfg)
            if k % 50 == 0:
                print(f"  建库素材 {k}/{len(train)}", flush=True)

    det = Detector()
    det.fit(stream(), capacity=20000, seed=42)
    print(f"[前景版] model_id={det.model_id}", flush=True)

    rows = []
    for k, it in enumerate(tests, 1):
        s = load_fg(it["path"])
        r = extract_features(s, cfg)
        pred = det.predict(s, r)
        rec = {"defect": it["defect"], "is_anomaly": it["defect"] != "good",
               "n_points": int(len(s.points))}
        for key, val in agg(pred["point_scores"]).items():
            rec[key] = val
        if it["defect"] != "good":
            gt = ma.load_gt_mask(it["path"])
            lab = gt.ravel()[s.pixel_index]
            m = np.isfinite(pred["point_scores"])
            if lab[m].any() and (~lab[m]).any():
                rec["point_auroc"] = float(roc_auc_score(lab[m], pred["point_scores"][m]))
        rows.append(rec)
        if k % 30 == 0:
            print(f"  评测 {k}/{len(tests)}", flush=True)

    y = np.array([r["is_anomaly"] for r in rows])
    out = {"n_test": len(rows), "auroc": {}}
    for key in ("max", "p99", "top1", "mean"):
        v = np.array([r.get(key, np.nan) for r in rows], float)
        m = np.isfinite(v)
        out["auroc"][key] = float(roc_auc_score(y[m], v[m]))
    pa = [r["point_auroc"] for r in rows if "point_auroc" in r]
    out["point_auroc_mean"] = float(np.mean(pa)) if pa else None
    out["point_auroc_median"] = float(np.median(pa)) if pa else None
    out["n_points_good"] = float(np.mean([r["n_points"] for r in rows if not r["is_anomaly"]]))
    out["n_points_defect"] = float(np.mean([r["n_points"] for r in rows if r["is_anomaly"]]))
    p = ROOT / "outputs" / "whatif_foreground.json"
    p.write_text(json.dumps({"summary": out, "rows": rows}, indent=1, ensure_ascii=False),
                 encoding="utf-8")

    print("\n=== 去背景后的 AUROC（cable_gland，108 帧）===")
    for k, v in out["auroc"].items():
        print(f"  {k:<6} {v:.4f}")
    print(f"  点级 AUROC 均值 {out['point_auroc_mean']:.4f}  中位数 {out['point_auroc_median']:.4f}")
    print(f"  点数：正常 {out['n_points_good']:.0f} / 缺陷 {out['n_points_defect']:.0f}"
          f"  （点数基线 AUROC {-1:.0f}）")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
