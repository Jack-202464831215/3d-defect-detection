"""结果导出：人文学术风离线 HTML 浏览页 + CSV 汇总 + run_meta.json。"""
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
    warn = (
        '<p class="mock-note">当前页面由模拟数据生成，仅用于接口核对，不代表真实检测结果。</p>'
        if is_mock else ""
    )

    plates = []
    for it in items:
        gt = it.get("gt")
        gt_txt = f" · 对照类别：{html.escape(str(gt))}" if gt else ""
        plates.append(f"""
        <article class="specimen">
          <header class="spec-head">
            <span class="spec-id">{html.escape(it['sample_id'])}{gt_txt}</span>
            <span class="spec-score">异常分值 {it['image_score']:.4f}</span>
          </header>
          <img src="{it['png_b64']}" alt="{html.escape(it['sample_id'])}">
        </article>""")

    table_rows = "".join(
        f"<tr><td>{html.escape(it['sample_id'])}</td>"
        f"<td>{html.escape(str(it.get('gt') or '—'))}</td>"
        f"<td class='num'>{it['image_score']:.4f}</td>"
        f"<td>{html.escape(it['status'])}</td></tr>"
        for it in items
    )

    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>三维表面异常检测 · 样本浏览</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400&family=Noto+Serif+SC:wght@400;500&family=Noto+Sans+SC:wght@400;500&display=swap" rel="stylesheet">
<style>
  body {{
    font-family: 'Noto Sans SC', "Microsoft YaHei", system-ui, sans-serif;
    margin: 0;
    padding: 56px 7vw 80px;
    background: #F7F5F0;
    color: #22211E;
    -webkit-font-smoothing: antialiased;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1, h2 {{
    font-family: 'Newsreader', 'Noto Serif SC', "Songti SC", serif;
    font-weight: 400;
    margin: 0 0 10px;
  }}
  h1 {{ font-size: 30px; }}
  h2 {{ font-size: 21px; margin-top: 56px; margin-bottom: 16px; }}
  .sub {{
    color: #6E6A63;
    font-size: 14px;
    padding-bottom: 24px;
    border-bottom: 1px solid #DFDBD2;
    margin-bottom: 36px;
  }}
  .mock-note {{
    color: #C43C29;
    font-size: 14px;
    margin-bottom: 28px;
  }}
  .stack {{ display: grid; gap: 40px; }}
  .specimen {{
    padding-bottom: 32px;
    border-bottom: 1px solid #DFDBD2;
  }}
  .spec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 12px;
    font-size: 14px;
    color: #666159;
  }}
  .spec-id {{ font-family: 'Noto Serif SC', serif; color: #22211E; font-size: 15.5px; }}
  .spec-score {{ font-family: 'Newsreader', Georgia, serif; font-size: 16px; color: #22211E; }}
  .specimen img {{
    width: 100%;
    display: block;
    mix-blend-mode: multiply;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1.5px solid #22211E;
    border-bottom: 1.5px solid #22211E;
    font-size: 14.5px;
    font-variant-numeric: tabular-nums;
  }}
  th {{
    font-family: 'Noto Serif SC', serif;
    font-weight: 500;
    text-align: left;
    padding: 11px 10px;
    border-bottom: 1px solid #22211E;
  }}
  td {{
    padding: 10px;
    color: #666159;
    border-bottom: 1px solid #DFDBD2;
  }}
  tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; font-family: 'Newsreader', Georgia, serif; font-size: 16px; color: #22211E; }}
</style></head><body>
<div class="container">
  <h1>三维表面异常检测 · 样本记录</h1>
  <div class="sub">模型标识 {html.escape(str(meta.get('model_id','—')))} &nbsp;·&nbsp; 共 {len(items)} 件扫描样本 &nbsp;·&nbsp; 全页统一色标 {meta.get('vmin', 0):.4f} – {meta.get('vmax', 0):.4f}</div>
  {warn}
  <div class="stack">{''.join(plates)}</div>
  <h2>结果汇总</h2>
  <table>
    <thead><tr><th>样本编号</th><th>真实类别</th><th class="num">整件异常分值</th><th>运行状态</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</div>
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


def compute_score_range(preds: List[Prediction], percentile: float = 99.5) -> tuple[float, float]:
    scores = [p.point_scores[np.isfinite(p.point_scores)] for p in preds
              if p is not None and p.status == "ok"]
    vals = np.concatenate(scores) if scores else np.empty(0)
    if not vals.size:
        return 0.0, 1.0
    vmin, vmax = map(float, np.percentile(vals, [50, percentile]))
    if vmax <= vmin + 1e-6:
        vmin = 0.0
    return vmin, vmax if vmax > vmin + 1e-6 else 1.0


def compute_vmax(preds: List[Prediction], percentile: float = 99.5) -> float:
    return compute_score_range(preds, percentile)[1]


def write_meta(path: str, meta: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
