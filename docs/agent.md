# C：异常检测交接

## 当前状态

A/B 已在完整的 MVTec 3D-AD `cable_gland` 跑通。原始数据在 `data/raw/cable_gland/`；传给数据读取器的根是 **`data/raw`**（类别目录的父级）。XYZ 以米读取；图像尺寸为 400×400。已检查 223 帧正常训练、23 帧正常验证、108 帧测试（21 正常、87 异常）的 RGB/XYZ 配对及像素映射。原始压缩包在 `data/archives/`，历史联调和测试脚本在 `_archive/`，都不是运行依赖。

| 位置 | 用途 |
| --- | --- |
| `preprocessing/mvtec.py` | `discover_scans`、`load_sample`；C 调用的 A 接口 |
| `features/descriptors.py`、`features/cache.py` | `FeatureConfig`、`extract_features`、`cached_features`；C 调用的 B 接口 |
| `outputs/ab/reports/cable_gland_manifest.json` | 样本清单；`rgb` 和 `xyz` 字段相对于 `data/raw` |
| `outputs/ab/reports/cable_gland_pilot.json` | FPFH 半径、有效特征比例、耗时；不含检测结果 |
| `outputs/ab/examples/` | 正常和切割缺陷 **测试**帧的 XYZ/FPFH NPZ，仅用于联调，不用于建库或选参数 |

若异机交接，使用各自已有的 Python 环境，依赖见 [requirements-ab.txt](../requirements-ab.txt)。本机已在 `C:\Users\Dinking\miniconda3\envs\learning3d\python.exe` 验证，推荐设置 `OMP_NUM_THREADS=4`。数据从 [MVTec 官方页](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) 获取，保留类别目录结构和许可证；数据、缓存和历史材料不随代码提交。若只收到代码，先按 [README-A-B.md](README-A-B.md) 的命令生成清单和半径报告，再运行下面的接入示例。

## C 怎么接入

从项目根运行。先验证一个正常训练样本能走通接口，再遍历训练清单；不要把所有高密度扫描的特征先拼成一个大矩阵。下面的中档半径只是联调配置，真实检测参数尚未冻结。

```python
import json
from pathlib import Path

from features.cache import cached_features
from features.descriptors import FeatureConfig
from preprocessing.mvtec import discover_scans, load_sample

scans, issues = discover_scans(Path("data/raw"), "cable_gland")
if issues:
    raise ValueError("\n".join(issues))
train_refs = [r for r in scans if r.split == "train" and r.group == "good"]
assert len(train_refs) == 223

report = json.loads(Path("outputs/ab/reports/cable_gland_pilot.json").read_text(encoding="utf-8"))
config = FeatureConfig(**report["trials"][1]["config"])  # 联调 FPFH
# config = FeatureConfig("xyz")                         # XYZ 基线，单独建库
sample = load_sample(train_refs[0], source_unit="m")
result, cache_hit = cached_features(sample, config, Path("outputs/ab/cache"))
bank_candidates = result.features[result.feature_valid_mask]  # 只在建库时压缩为有效行
```

* `sample.points` 是 `N×3 float32`，`sample.pixel_index` 长度 `N`，按行优先展平（`r*W+c`）。`input_valid_mask` 是 `H×W` 的输入有效掩码，不是评测区域。
* `result.features` 是 `N×D float32`，FPFH 的 `D=33`、XYZ 的 `D=3`；`feature_valid_mask` 是长度 `N` 的布尔数组。无效特征行填零，不能当作正常候选；查询时可只计算掩码有效行，但输出必须写回长度 `N` 的原索引位置。点分数恢复为原图时，通过 `sample.pixel_index` 散射到 `sample.image_shape`，同时输出实际预测有效掩码。无预测位置的占位与指标处理由 C/E 预先约定。
* 建库和推理使用同一套配置。模型至少记录类别、`preprocess_id`、`feature_id`、特征维数及库压缩和评分参数；不匹配要报错。不要手抄截断后的半径或硬编码历史 `feature_id`；从完整配置重建，版本以运行时输出为准。
* `ScanRef` 的 `split/group` 只用于选训练数据和组织运行，不是特征；预测接口只消费 `Sample` / `FeatureResult`。C 不导入 `preprocessing.annotations`，不读 `gt`。真值只交给 E 评测和 D 对照显示。阈值规则由 E 在正常验证集上制定；不看测试结果调参，也不把算法有效掩码当成评测区域。

## C 的实现顺序与验收

1. 在 `detector/` 写正常特征库、可复现的库压缩、最近邻点分数与模型保存/加载。先用小输入验证距离、排序和回填；再用训练正常扫描建库。建议按帧流式取特征并限制库大小，避免把约两千万个训练点一次性放入内存。
2. 接统一预测输出：`point_scores`（长度 `N`）、`score_map`（原始 `H×W`）、`image_score`、`prediction_valid_mask`、`model_id`、`sample_id`、`timing`、`status`。分数越大越异常。先和 D 确认字段及掩码形状，再统一入口；不要改变 A/B 点序或重写 A/B。
3. 用示例包先确认两种特征都能走同一评分接口、分数图不移位、保存重载输出一致，再与 E 固定正式参数和评价规则。联调结束后通知 D/E；保留一例成功、一例失败或困难场景。项目完整分工见 [分工范围.md](../分工范围.md)，A/B 的复现命令见 [README-A-B.md](README-A-B.md)。
