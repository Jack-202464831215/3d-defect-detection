# C → D：从一帧扫描到异常分数和热力图

C 已具备接入界面的条件。第一版支持 MVTec 3D-AD 的 `cable_gland` 类别。D 可先用 XYZ 接通界面，再切到 FPFH 展示局部几何异常。两套模型共用一个预测接口。

## 交接时带哪些文件

| 路径 | 用途 |
|---|---|
| `preprocessing/`、`features/`、`requirements-ab.txt` | A/B 的读取器、特征提取和运行依赖 |
| `detector/` | C 的模型加载、预测、建库和独立测试 |
| `outputs/c/{xyz_full,fpfh_full}/model.npz` | 两个正式建库产物，各使用 223 帧正常训练数据和 20,000 条库特征 |
| 同目录的 `validation.json` | 23 帧正常验证数据的分数、有效点数和预测耗时 |
| `outputs/ab/reports/cable_gland_pilot.json` | 重建当前 FPFH 模型所需的精确半径配置 |
| `data/raw/cable_gland/` | 扫描数据。以下示例从项目根目录运行 |

原始 B_part.zip 早于 C 的实现。项目的 .gitignore 忽略 outputs 和原始数据，给 D 打包时请显式带上上表中的模型和配置。约 2.2 GB 的逐帧缓存可以在运行时重新生成。

## 接入示例

在本机执行 `conda activate 3d-fpfh`。异机可用 Python 3.12 安装 requirements-ab.txt，并按下方实测版本对齐 NumPy、SciPy 和 Open3D。先运行 `python -m unittest detector.test_model`。

下例从原始扫描接入；界面启动或切换方法时加载一次模型，切换样本时只运行循环内的部分。取每组第一帧是固定的联调约定。

```python
import json
from pathlib import Path
import numpy as np
from preprocessing.mvtec import discover_scans, load_sample
from features.descriptors import FeatureConfig, extract_features
from features.cache import cached_features
from detector.model import Detector

method = "fpfh"  # 改为 "xyz" 可运行坐标基线
model = Detector.load(Path(f"outputs/c/{method}_full/model.npz"))
pilot = json.loads(Path("outputs/ab/reports/cable_gland_pilot.json").read_text())
cfg = FeatureConfig(**pilot["trials"][1]["config"]) if method == "fpfh" else FeatureConfig("xyz")
refs, issues = discover_scans(Path("data/raw"), "cable_gland")
if issues:
    raise ValueError(issues)

for group in ("good", "cut"):
    ref = next(r for r in refs if r.split == "test" and r.group == group)
    sample = load_sample(ref, "m")
    if method == "fpfh":
        features, _ = cached_features(sample, cfg, Path("outputs/ab/cache"))
    else:
        features = extract_features(sample, cfg)
    pred = model.predict(sample, features)
    assert pred["status"] == "ok"
    np.testing.assert_equal(pred["score_map"].ravel()[sample.pixel_index], pred["point_scores"])
    print(method, group, ref.xyz_path.name, pred["sample_id"], pred["image_score"])
```

## 界面如何使用结果

| 字段 | 含义与用法 |
|---|---|
| point_scores | 长度 N，逐点对应 sample.points。用有限分数给三维点着色，保留原顺序 |
| score_map | 原图尺寸 400×400，float32，可叠加到 sample.rgb。无预测位置为 NaN |
| prediction_valid_mask | 400×400 布尔数组。True 表示该像素有预测，False 可显示为透明 |
| image_score | 所有有效点中最大的最近邻欧氏距离，越大越异常。XYZ 的单位是米，FPFH 为特征空间距离 |
| sample_id、model_id | 唯一标识本次样本和模型，随原始分数一起导出 |
| timing、status | timing["predict_seconds"] 为 C 单帧预测耗时。端到端耗时由 D 另计。status 为 ok 或 no_valid_features，后者整帧无分数 |

同一方法跨样本使用固定色标。待 E 提供物体级和点级阈值后，再分别显示合格判断和缺陷区域；当前先显示连续分数。预测有效掩码供显示使用，正式评价区域由 E 定义。导出原始数组可用 NPZ；JSON 遇到 NaN 应转为 null。

## 方法与复现

XYZ 比较三维坐标，FPFH 比较每个点周围表面形状的 33 维描述。C 从正常训练帧的有效特征中用固定种子 42 均匀抽样，计算每个查询点到库中最近特征的距离，再按原始像素索引回填。取最大值可保留小面积缺陷的信号，也会放大孤立高分点。

收到模型即可推理。需要重建时，从项目根目录分别执行：

```bash
python -m detector.build_bank --method xyz
OMP_NUM_THREADS=4 python -m detector.build_bank --method fpfh
```

FPFH 的 feature_id 包含库版本和半径配置。出现配置不匹配时，先对齐环境和完整配置；若团队决定更改版本，则重新建库并记录新 model_id。B 在其他环境导出的示例特征可能使用不同的 feature_id。

## 验收边界

C 已完成独立检测器、两套模型和正常验证集推理。D 接手后验收真实界面中的点云着色、热力图对齐及结果导出。E 负责阈值和正式测试指标。当前交接供集成使用，项目最终验收还包括 D/E 联调、实验说明和 C 的 PPT 材料。

## 已跑通的交接样例

本机实测为 Python 3.12、NumPy 1.26.4、SciPy 1.17.1、Open3D 0.19.0。上方示例的两种方法和两帧样本共四次推理均通过逐点回填检查。

| 测试帧 | XYZ 物体分数（米） | FPFH 物体分数 |
|---|---:|---:|
| test/good/xyz/000.tiff | 0.00480626 | 114.10538 |
| test/cut/xyz/000.tiff | 0.00592574 | 102.42728 |

这对样例中，FPFH 给正常帧的最高点分数更高。D 可保留此例用于说明最大值汇总的局限。两帧仅用于接口复核，整体检测性能由 E 在完整测试集上评估。
