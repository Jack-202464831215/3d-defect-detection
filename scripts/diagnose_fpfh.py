"""诊断：FPFH 到底有没有定位能力，还是仅仅被「取最大值」的汇总方式毁掉了。

不修改 C 的任何代码，只利用已经算好的 point_scores 做两件事：
1. 试多种物体级汇总方式（max / top-k 均值 / 分位数 / 均值），看 AUROC 能否提升；
2. 用真值掩码算**点级** AUROC——如果点级明显高于 0.5，
   说明特征本身有信号，问题出在汇总；如果点级也是 0.5，说明特征确实没学到东西。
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

from app.registry import load_modules                      # noqa: E402
from features.cache import cached_features                 # noqa: E402
from features.descriptors import FeatureConfig             # noqa: E402
from modules.c import Detector                             # noqa: E402

OUT = ROOT / "outputs" / "diagnose_fpfh"
OUT.mkdir(parents=True, exist_ok=True)


def agg_scores(s: np.ndarray) -> dict:
    v = s[np.isfinite(s)]
    if v.size == 0:
        return {k: np.nan for k in ("max", "top0.1", "top1", "p99", "mean", "p99.9")}
    n = v.size
    out = {"max": float(v.max()), "mean": float(v.mean()),
           "p99": float(np.percentile(v, 99)), "p99.9": float(np.percentile(v, 99.9))}
    for frac, key in ((0.001, "top0.1"), (0.01, "top1")):
        k = max(1, int(round(n * frac)))
        out[key] = float(np.sort(v)[-k:].mean())
    return out


def main() -> int:
    mods = load_modules("real")
    items = [i for i in mods.list_samples(str(ROOT / "data" / "mvtec3d"), "cable_gland")
             if i["split"] == "test"]
    pilot = json.loads((ROOT / "models" / "fpfh_pilot.json").read_text(encoding="utf-8"))
    cfg = FeatureConfig(**pilot["trials"][1]["config"])
    cache = ROOT / "outputs" / "cache"
    det_f = Detector(ROOT / "models" / "fpfh_model_local.npz")
    det_x = Detector(ROOT / "models" / "xyz_model.npz")
    xyz_cfg = FeatureConfig("xyz")
    from features.descriptors import extract_features

    rows = []
    for k, it in enumerate(items, 1):
        sample = mods.load_sample(it["path"])
        f_f, _ = cached_features(sample, cfg, cache)
        pf = det_f.predict(sample, f_f)
        f_x = extract_features(sample, xyz_cfg)
        px = det_x.predict(sample, f_x)

        s_f = pf["point_scores"]
        s_x = px["point_scores"]
        rec = {"sample_id": sample.sample_id, "defect": it["defect"],
               "is_anomaly": it["defect"] != "good", "n_points": int(len(sample.points))}
        for key, val in agg_scores(s_f).items():
            rec[f"fpfh_{key}"] = val
        for key, val in agg_scores(s_x).items():
            rec[f"xyz_{key}"] = val

        # 点级：用真值掩码给每个点打标签
        if it["defect"] != "good":
            import modules.a as _ma
            gt = _ma.load_gt_mask(it["path"])
            if gt is not None:
                lab = gt.ravel()[sample.pixel_index]
                if lab.any() and (~lab).any():
                    rec["point_auroc_fpfh"] = float(
                        roc_auc_score(lab[np.isfinite(s_f)], s_f[np.isfinite(s_f)]))
                    m = np.isfinite(s_x)
                    if lab[m].any() and (~lab[m]).any():
                        rec["point_auroc_xyz"] = float(roc_auc_score(lab[m], s_x[m]))
                    rec["defect_point_frac"] = float(lab.mean())

        np.savez_compressed(OUT / f"{sample.sample_id}.npz",
                            point_scores=s_f.astype(np.float32),
                            pixel_index=sample.pixel_index)
        rows.append(rec)
        if k % 20 == 0 or k == len(items):
            print(f"  {k}/{len(items)}", flush=True)

    y = np.array([r["is_anomaly"] for r in rows])
    result = {"n_test": len(rows), "auroc_by_aggregation": {}}
    for method in ("fpfh", "xyz"):
        for key in ("max", "top0.1", "top1", "p99", "p99.9", "mean"):
            v = np.array([r.get(f"{method}_{key}", np.nan) for r in rows], dtype=float)
            m = np.isfinite(v)
            if m.sum() > 10 and y[m].any() and (~y[m]).any():
                result["auroc_by_aggregation"][f"{method}_{key}"] = float(
                    roc_auc_score(y[m], v[m]))

    point_aurocs = [r["point_auroc_fpfh"] for r in rows if "point_auroc_fpfh" in r]
    result["point_level"] = {
        "n_frames": len(point_aurocs),
        "mean_point_auroc": float(np.mean(point_aurocs)) if point_aurocs else None,
        "median_point_auroc": float(np.median(point_aurocs)) if point_aurocs else None,
        "defect_point_fraction_mean": float(
            np.mean([r["defect_point_frac"] for r in rows if "defect_point_frac" in r])),
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                      encoding="utf-8")

    print("\n=== 物体级 AUROC：不同汇总方式 ===")
    for k, v in result["auroc_by_aggregation"].items():
        print(f"  {k:<14} {v:.4f}")
    print("\n=== 点级 AUROC（缺陷点 vs 正常点，逐帧平均）===")
    print(f"  有效帧数 {result['point_level']['n_frames']}  "
          f"均值 {result['point_level']['mean_point_auroc']:.4f}  "
          f"中位数 {result['point_level']['median_point_auroc']:.4f}")
    print(f"  缺陷点平均占比 {result['point_level']['defect_point_fraction_mean']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
