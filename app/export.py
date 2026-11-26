"""结果导出：HTML 索引页 + CSV 汇总 + run_meta.json。

设计目标：不依赖任何 Web 服务，双击 index.html 即可演示 ——
所有图片以 base64 内嵌，拷到 U 盘、发到微信都能直接打开。
"""
from __future__ import annotations

import base64
import csv
import html
import json
import os
from typing import Dict, List, Optional

import numpy as np

from app.contracts import Prediction, Sample


def _b64(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def write_csv(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_html(path: str, items: List[Dict], meta: Dict) -> None:
    """items: [{"sample_id","category","image_score","status","png_b64","gt"(可选)}]"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    is_mock = meta.get("is_mock", False)
    warn = ('<div class="warn">⚠ 当前页面使用<b>模拟模块</b>生成的数据，'
            '仅用于接口联调与界面开发，正式演示前必须替换为真实模块输出。</div>'
            if is_mock else "")

    cards = []
    for it in items:
        gt = it.get("gt")
        gt_badge = ""
        if gt:
            gt_badge = f'<span class="badge gt">{html.escape(str(gt))}</span>'
        cards.append(f"""
        <div class="card">
          <div class="cap"><b>{html.escape(it['sample_id'])}</b>
            <span class="badge">{html.escape(it['category'])}</span>{gt_badge}
            <span class="score">分数 {it['image_score']:.4f}</span>
          </div>
          <img src="{it['png_b64']}" alt="{html.escape(it['sample_id'])}">
          <div class="stat">{html.escape(it['status'])}</div>
        </div>""")

    table_rows = "".join(
        f"<tr><td>{html.escape(it['sample_id'])}</td><td>{html.escape(it['category'])}</td>"
        f"<td>{it['image_score']:.4f}</td><td>{html.escape(it['status'])}</td></tr>"
        for it in items)

    doc = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>3D 缺陷检测 · 结果浏览</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:24px;background:#f5f6f8;color:#222}}
 h1{{font-size:20px;margin:0 0 6px}} .meta{{color:#666;font-size:13px;margin-bottom:14px}}
 .warn{{background:#fff4e5;border-left:4px solid #f0a020;padding:10px 14px;margin:12px 0;
        border-radius:4px;font-size:14px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:16px}}
 .card{{background:#fff;border-radius:8px;padding:10px;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
 .card img{{width:100%;display:block;border-radius:4px}}
 .cap{{font-size:13px;margin-bottom:6px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
 .badge{{background:#e8eef7;color:#2b5c9b;border-radius:10px;padding:1px 8px;font-size:12px}}
 .badge.gt{{background:#fdecea;color:#b3261e}}
 .score{{margin-left:auto;color:#333;font-weight:600}}
 .stat{{font-size:12px;color:#777;margin-top:4px}}
 table{{border-collapse:collapse;margin-top:20px;background:#fff;font-size:13px}}
 th,td{{border:1px solid #e3e3e3;padding:6px 12px;text-align:left}}
 th{{background:#eef1f5}}
</style></head><body>
<h1>3D 缺陷检测 · 结果浏览</h1>
<div class="meta">模型 {html.escape(str(meta.get('model_id','—')))} ·
 样本 {len(items)} 个 · 生成时间 {html.escape(str(meta.get('time','—')))} ·
 色标上限 {meta.get('vmax', 0):.4f}（全页统一）</div>
{warn}
<div class="grid">{''.join(cards)}</div>
<h2 style="font-size:16px;margin-top:26px">汇总表</h2>
<table><tr><th>样本</th><th>类别</th><th>物体分数</th><th>状态</th></tr>{table_rows}</table>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def collect_row(sample: Sample, pred: Prediction, gt: Optional[str] = None) -> Dict:
    row = {"sample_id": sample.sample_id, "category": sample.category,
           "image_score": round(float(pred.image_score), 6),
           "status": pred.status, "model_id": pred.model_id,
           "n_points": int(len(sample.points))}
    for k, v in (pred.timing or {}).items():
        row[f"t_{k}"] = round(float(v), 4)
    if gt:
        row["gt"] = gt
    return row


def compute_vmax(preds: List[Prediction], percentile: float = 99.0) -> float:
    """全页统一色标上限：取所有样本点级分数的 99 分位。"""
    vals = [p.point_scores for p in preds if p is not None and p.status == "ok"]
    if not vals:
        return 1.0
    allv = np.concatenate([v[np.isfinite(v)] for v in vals if len(v)])
    if allv.size == 0:
        return 1.0
    return float(np.percentile(allv, percentile)) or 1.0


def write_meta(path: str, meta: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
