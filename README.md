# 3D 缺陷检测 · 基于多视角三维扫描的无监督异常检测

《3D 视觉智能技术》课程大作业

对一个指定类别的工业三维扫描，输出**物体级异常分数**与**点级异常热力图**，并在界面中展示。
只使用无缺陷样本训练，属于**无监督异常检测**任务。

> **当前阶段**：已完成**节点 3（技术方案与正式评测固定）**。
> 在 `cable_gland` 全量数据集（223 训练 / 23 验证 / 108 测试）上完成前景净化、多尺度坐标条件 FPFH、局部尺度归一化（LOF-kNN）与无泄漏验证集阈值标定：点数泄漏已彻底消除（点数基线 AUROC `0.4735`），主方法 **I-AUROC `0.7526`、I-AP `0.9329`、前景 P-AUROC `0.8196`（全图 `0.9152`，逐帧中位数 `0.9045`）、AUPRO@0.30 `0.6235`**。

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

**核心约束**（详见 [分工范围.md](分工范围.md)）：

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
├── evaluation/           E 正式评测模块（I-AUROC / P-AUROC / AUPRO、验证集阈值、全套消融）
├── modules/              A/B/C 适配器（将三人实现包装为统一契约）
├── scripts/              历史本机重建、初步诊断与去背景对照脚本
├── models/               已建好的特征库（xyz_v2 / fpfh_v2 及 v1 对照）与阈值配置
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

### 5.3 集成检查、界面演示与四种标准运行能力（D/E）

```bash
# 1. 接口契约检查（10 项，含 4 项负向测试）
python -m app.cli check

# 2. 建立正常特征库（真实 A/B/C 模块）
python -m detector.build_bank --method xyz --version v2
OMP_NUM_THREADS=4 python -m detector.build_bank --method fpfh --version v2

# 3. 单样本真实扫描预测（可选 --show-gt 对照显示真实缺陷轮廓）
python -m app.cli predict --path data/raw/cable_gland/test/bent/xyz/000.tiff --method fpfh --show-gt --out outputs/one_real

# 4. 多样本演示与全测试集批量评测（导出内嵌图片的离线 HTML）
python -m app.cli demo-mvtec --category cable_gland --method fpfh --out outputs/demo_fpfh_v2
python -m evaluation.run_eval --category cable_gland --with-ablations
```

产物：`outputs/demo_fpfh_v2/index.html`（四联图 + GT 青色轮廓对照 + 验证集阈值判定，双击即开）、`results.csv`、`run_meta.json` 以及 `docs/results/formal_eval_v2.json`。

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

## 7. 正式评测与消融实验结果（`cable_gland`，2026-11-28）

完整数据见 [docs/results/formal_eval_v2.json](docs/results/formal_eval_v2.json)。

### 7.1 主实验对比（108 帧测试集：21 正常 + 87 异常）

| 方法 | 图像级 I-AUROC | 图像级 AP | 前景 P-AUROC | 全图 P-AUROC | AUPRO@0.30 | 点数基线 AUROC | 单帧端到端耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 早期 v1 FPFH（保留背景 + 1.49mm + 1NN Max） | 0.4948 | — | 0.5810 | — | — | 1.0000（泄漏） | ~9.7 s |
| **点数基线（v2 前景净化后）** | **0.4735** | — | — | — | — | 0.4735（无泄漏） | — |
| **XYZ-v2 基线**（前景 + $SO(3)$ 主轴对齐 + Coreset-LOF-5NN） | 0.6798 | 0.9080 | 0.5254 | 0.8716 | 0.2148 | 0.4735 | 74 ms |
| **FPFH-v2 主方法**（前景 + 3.2/9.5mm 多尺度坐标条件 + Coreset-LOF-5NN + 空洞回填 + Top64） | **0.7526** | **0.9329** | **0.8196** | **0.9152** | **0.6235** | 0.4735 | 1.19 s |

- **逐帧定位中位数**：`FPFH-v2` 在异常测试帧上的逐帧前景 P-AUROC 均值 **`0.8290`**、中位数 **`0.9045`**。
- **无泄漏验证集阈值表现**：仅在 23 帧 `validation/good` 上标定阈值（`image_threshold = 1.8213`），在测试集上取得 **`100.0%` 正常样本通过率（0 误报，Precision = 1.000）**，`F1 = 0.5254`。

### 7.2 逐缺陷类型表现（`FPFH-v2` vs `good`）

| 缺陷类别 | 样本数 | 分数中位数 | I-AUROC (vs good) | 表现说明 |
|---|---:|---:|---:|---|
| `good`（正常） | 21 | 1.4357 | — | 与验证集 `mean=1.464` 高度一致 |
| `bent`（弯曲形变） | 21 | 2.3360 | **0.9977** | 接近完美检出（大尺度 FPFH + 主轴坐标双重响应） |
| `cut`（切口缺损） | 22 | 1.6806 | **0.7403** | 切口边缘曲率突变清晰检出 |
| `hole`（孔洞缺失） | 22 | 1.5397 | **0.6948** | 局部尺度归一化消除螺纹掩盖，空洞回填显著提升像素定位 |
| `thread`（螺纹损伤） | 22 | 1.4737 | **0.5887** | 最困难场景：1.5mm 细螺距受结构光掠射遮挡影响大（保留为典型困难案例） |

### 7.3 核心消融实验（固定同一测试评测区域）

| 消融配置 | I-AUROC | 前景 P-AUROC | AUPRO@0.30 | F1@ValThr | 验证结论 |
|---|---:|---:|---:|---:|---|
| `Ablation-FG-only`（v2 前景 + v1 1.49mm FPFH + 1NN Max） | 0.4171 | 0.7049 | 0.4106 | 0.1277 | 去背景消除点数泄漏并提升点级定位，但 `1NN+Max` 被边缘孤立点破坏 |
| `Ablation-Detector-1NN-Max`（v2 特征 + 1NN Max 无平滑/无 LOF） | 0.4975 | 0.7542 | 0.5104 | 0.0870 | 证明单点最大值汇总无法抵抗正常高曲率结构的随机波动 |
| `Ablation-Detector-5NN-NoLOF-Top64`（去掉局部尺度归一化） | 0.6535 | 0.8121 | 0.5976 | 0.1684 | 正常螺纹的高基线散度掩盖了光滑面孔洞缺陷；加入 LOF 后 I-AUROC **+9.9%**、F1 **×3.1** |
| `Ablation-SingleScale-5.5mm`（单尺度 D=33） | 0.7192 | 0.7185 | 0.4819 | 0.3269 | 中等单尺度显著优于 1.49mm 微尺度，但兼顾细切口与大弯曲不如多尺度 |
| `Ablation-PureMultiScale-NoPos`（纯多尺度 3.2+9.5mm D=66） | 0.7181 | 0.7965 | 0.6019 | 0.3585 | 多尺度把前景 P-AUROC 推高至 ~0.80，AUPRO 突破 0.60 |
| **`FPFH-v2` 完整方法（多尺度 + 主轴空间条件 + LOF-5NN + Top64）** | **0.7526** | **0.8196** | **0.6235** | **0.5254** | 跨部位误匹配被空间条件抑制，全指标最优 |

### 7.4 已知局限与展示说明

1. **细微螺纹缺陷（`thread`）仍是纯无监督手工几何特征的难点**（I-AUROC `0.5887`），原因在于约 1.5 mm 螺距接近结构光传感器采样极限且存在螺纹侧面自遮挡；答辩汇报可将其作为客观局限与困难案例重点分析。
2. **环境一致性**：`FPFH` 的 `feature_id` 绑定 `open3d / numpy / scipy` 版本；跨机器若版本不同，执行 `python -m detector.build_bank --method fpfh --version v2`（约 1 分钟）即可重建。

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
