# 3D 缺陷检测 · 基于多视角三维扫描的无监督异常检测

《3D 视觉智能技术》课程大作业

对一个指定类别的工业三维扫描，输出**物体级异常分数**与**点级异常热力图**，并在界面中展示。
只使用无缺陷样本训练，属于**无监督异常检测**任务。

> **当前阶段**：接口联调（对应分工文档的“节点 2”）。
> 检测器已在 `cable_gland` 类上完成建库与正常验证集推理，**全类别正式指标待 E 产出**。

---

## 1. 任务与数据流

```text
RGB 图像 + XYZ 点云 (MVTec 3D-AD)
        │
        │  A  数据与预处理
        │    匹配文件、过滤缺测、坐标转米、保存 pixel_index
        ▼
points[N,3] + pixel_index[N] + input_valid_mask
        │
        │  B  三维特征
        │    法线估计（PCA）→ FPFH 33 维；或 XYZ 坐标基线
        ▼
features[N,D] + feature_valid_mask[N]
        │
        │  C  异常检测
        │    正常特征库（固定种子抽样）→ 最近邻距离 → 点级分数
        ▼
point_scores + score_map + image_score
        │
        │  D  系统与集成
        │    接口校验、串联、四联图、HTML/CSV 导出
        ▼
界面展示与结果导出          E  评测：指标、阈值、消融
```

**核心约束**（详见 [docs/分工范围.md](docs/分工范围.md)）：

1. `points[i] ↔ pixel_index[i] ↔ features[i]` 一一对应，任何模块不得删点或重排；
2. 所有分数**越大越异常**；
3. **真实标注只用于评价与对照展示，不得进入预测流程**；
4. 同一方法跨样本使用**统一色标**，不得逐图拉伸。

---

## 2. 目录结构

```text
├── preprocessing/        A 数据读取与预处理（MVTec 解析、像素索引、缺陷掩码）
├── features/             B 三维特征（法线、FPFH、缓存、半径预实验）
├── detector/             C 异常检测（特征库、最近邻评分、模型存取、独立测试）
├── app/                  D 系统集成（接口契约、串联、可视化、导出、集成检查）
├── models/               已建好的特征库（xyz / fpfh）与验证记录
├── docs/                 交接文档（A→B、C→D、agent 说明）
├── ab.py                 A/B 命令行入口
├── 分工范围.md            模块边界与团队约定
└── AGENTS.md             项目入口说明
```

---

## 3. 环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

已验证环境：Python 3.12、NumPy 1.26.4、SciPy 1.17.1、Open3D 0.19.0。
`Open3D` 仅用于 FPFH 计算；若只想跑 XYZ 基线，可以不装。

---

## 4. 数据准备

数据来自 [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad)，
**不随本仓库分发**。请自行申请下载，按其许可使用。

- 许可：**CC BY-NC-SA 4.0**，仅限非商业用途；学术使用请引用原论文。
- 解压后目录形如 `<类别>/{train,validation}/good/{rgb,xyz}`、`<类别>/test/<缺陷>/{rgb,xyz,gt}`。
- 下文所有命令中的 `--root` 指向**包含类别文件夹的父目录**。

| 类别 | 分辨率 | 训练 | 验证 | 测试 | 主要缺陷类型 |
|---|---:|---:|---:|---:|---|
| bagel | 800×800 | 244 | 22 | 110 | combined, contamination, crack, hole |
| cable_gland | 400×400 | 223 | 23 | 108 | bent, cut, hole, thread |
| carrot | 800×800 | 286 | 29 | 159 | combined, contamination, crack, cut, hole |
| cookie | 500×500 | 210 | 22 | 131 | combined, contamination, crack, hole |
| dowel | 400×400 | 288 | 34 | 130 | bent, combined, contamination, cut |
| foam | 900×900 | 236 | 27 | 100 | color, combined, contamination, cut |
| peach | 600×600 | 361 | 42 | 132 | combined, contamination, cut, hole |
| potato | 800×800 | 300 | 33 | 114 | combined, contamination, cut, hole |
| rope | 400×900 | 298 | 33 | 101 | contamination, cut, open |
| tire | 800×600 | 210 | 29 | 112 | combined, contamination, cut, hole |

> **分辨率随类别变化，且可能非正方形**（400×400 ～ 900×900）。
> 代码中不得硬编码尺寸，一律使用样本自带的 `image_shape`。

---

## 5. 快速开始

### 5.1 检查数据与特征（A/B）

```bash
python ab.py inspect --root data/raw --category cable_gland --unit m \
    --out outputs/ab/reports/cable_gland_manifest.json
python ab.py pilot --root data/raw --category cable_gland --unit m --limit 3 \
    --out outputs/ab/reports/cable_gland_pilot.json
```

### 5.2 独立测试检测器（C）

```bash
python -m unittest detector.test_model
```

### 5.3 集成检查与界面演示（D）

```bash
# 接口契约检查（10 项，含 4 项负向测试）
python -m app.cli check

# 用已有模型跑真实扫描，生成 HTML 结果页
python -m app.cli demo-real --category cable_gland --n-train 30 --out outputs/demo
```

产物：`outputs/demo/index.html`（图片内嵌，双击即开）、`results.csv`、`run_meta.json`。

### 5.4 重建特征库（C）

```bash
python -m detector.build_bank --method xyz
OMP_NUM_THREADS=4 python -m detector.build_bank --method fpfh
```

---

## 6. 接口约定

三段契约的字段、形状、dtype 与校验规则见：

- [app/README.md](app/README.md) —— D 维护的接口契约与集成说明
- [docs/README-A-B.md](docs/README-A-B.md) —— A→B 的交接
- [docs/README-C-D.md](docs/README-C-D.md) —— C→D 的交接

关键字段：

| 阶段 | 数据类 | 关键字段 |
|---|---|---|
| A→B | `Sample` | `points`, `pixel_index`, `image_shape`, `input_valid_mask`, `preprocess_id` |
| B→C | `FeatureBundle` | `features`, `feature_valid_mask`, `feature_id` |
| C→D/E | `Prediction` | `point_scores`, `score_map`, `image_score`, `prediction_valid_mask`, `timing`, `status` |

---

## 7. 当前进展与已知限制

**已完成**

- A：MVTec 3D-AD 解析、点与像素一一映射、缺陷掩码独立读取（已核对全部 354 帧配对）
- B：法线 + FPFH（33 维）与 XYZ 基线，特征缓存，半径预实验
- C：两套特征库（各 20,000 条库特征）、最近邻评分、独立单元测试
- D：接口契约与校验器、流水线、四联图、HTML/CSV 导出、集成检查（10/10 通过）；
  真实模块适配器 `modules/`、评测与诊断脚本 `scripts/`

---

### 7.1 实测结果（`cable_gland`，108 帧测试集，2026-11-26）

| 方法 | 图像级 AUROC | 点级 AUROC |
|---|---:|---:|
| FPFH（交付配置，max 汇总） | 0.4948 | 0.581 |
| XYZ 坐标基线 | 0.4997 | — |
| **点数基线（不看图像）** | **1.0000** | — |
| FPFH + p99 汇总 | 0.9343 | — |
| FPFH + mean 汇总 | 1.0000 | — |

FPFH 与 XYZ 均为**随机水平**。后两行的“提升”是密度泄漏：
`mean` 分数与点数的相关系数为 **−0.93**，p99 为 −0.77。

### 7.2 已知限制（必须如实说明）

1. **当前配置下不具备检测能力**：物体级 AUROC ≈ 0.49—0.50，点级仅 0.581。
   汇报时不能说“已实现缺陷检测”，只能说“接口与流程已打通”。
2. **点数泄漏**：正常帧 98,839 点 / 缺陷帧 87,880 点，仅用点数即可 AUROC 1.0。
   E 的正式指标**必须并列“点数基线”**作为对照，否则无法证明增益来自几何。
3. **背景平面占每帧点云 72%**（RANSAC 实测）。库与查询都被桌面主导，
   这是点级 AUROC 偏低的主因。去背景对照实验（`scripts/whatif_foreground.py`）：
   点级 AUROC 0.581 → **0.750**，点数泄漏消失；但物体级仍为随机水平（0.52—0.58）。
4. **汇总方式需重选**：`max` 最差；`mean`/`p99` 受密度影响不可直接采用。
   去背景后需重新比较 max / p99 / top-k。
5. **FPFH 库与运行环境绑定**：`feature_id` 由配置与 open3d/numpy/scipy 版本哈希得到，
   换机器后 `Detector.predict` 会以“配置不一致”拒绝。
   必须在目标环境执行 `python scripts/rebuild_fpfh.py` 重建。
6. 阈值尚未确定；D 的界面只显示连续分数，不做合格/不合格判定。

### 7.3 下一步

1. A 在 `load_sample` 中剔除背景平面（这是前提，不是优化）；
2. C 在去背景后的数据上重定半径与汇总方式，目标是物体级 AUROC > 0.8；
3. E 用 `scripts/eval_fpfh.py` 的逻辑产出正式指标，并纳入点数基线对照；
4. 所有实验固定随机种子与数据划分，记录 `model_id` / `feature_id`。

## 8. 团队分工

| 成员 | 模块 | 职责 |
|---|---|---|
| A | `preprocessing/` | 数据整理、划分、读取、像素索引、单位与有效点 |
| B | `features/` | 法线与 FPFH、XYZ 基线、缓存、邻域参数实验 |
| C | `detector/` | 特征库与压缩、最近邻评分、物体级汇总、模型存取 |
| D | `app/` | 接口契约、统一入口、界面与导出、集成检查 |
| E | `evaluation/` | 指标（I-AUROC / P-AUROC / AUPRO）、阈值规则、消融、展示 |

---

## 9. 引用

```bibtex
@inproceedings{bergmann2022mvtec3dad,
  title     = {The MVTec 3D-AD Dataset for Unsupervised 3D Anomaly Detection and Localization},
  author    = {Bergmann, Paul and Jin, Xin and Sattlegger, David and Steger, Carsten},
  booktitle = {Proceedings of the 17th International Joint Conference on Computer Vision,
               Imaging and Computer Graphics Theory and Applications (VISAPP)},
  pages     = {202--213},
  year      = {2022}
}
```
