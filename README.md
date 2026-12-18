# 3D 缺陷检测 · 基于多视角三维扫描的无监督异常检测

《3D 视觉智能技术》课程大作业

对一个指定类别的工业三维扫描，输出**物体级异常分数**与**点级异常热力图**，并在界面中展示。
仅用正常训练样本建库，属于**无监督异常检测**任务。

> **P0、P1、P2 已完成。** 在 `cable_gland` 的 223 帧正常训练、23 帧正常验证和 108 帧测试扫描上，锁定的纯 3D 方法 FPFH-v2.1 达到 I-AUROC **0.8172**、F1 **0.7671**。加入前景 RGB 后，RGBD-2B 的 I-AUROC 达到 **0.9518（Mean）** 和 **0.9436（Max）**。两种融合的前景 P-AUROC 为 **0.9237**，全图为 **0.9355**，AUPRO@0.30 为 **0.8275**，F1 为 **0.9080**，点数基线为 **0.4713**。交付模型使用 Max。

---

## 1. 任务与数据流

```text
RGB 图像 + XYZ 点云 (MVTec 3D-AD)
        │
        │  A  数据与预处理
        │    匹配文件、过滤缺测、坐标转米、3×3 eigh 去背景平面、3 mm 飞点滤波、保存 pixel_index
        ▼
points[N,3] + pixel_index[N] + input_valid_mask
        │
        │  B  局部特征
        │    多尺度 FPFH 与坐标（69 维）／冻结 RGB 特征（128 维）／XYZ
        ▼
features[N,D] + feature_valid_mask[N]
        │
        │  C  异常检测
        │    正常特征库 → 最近邻评分 → 单分支或验证集 Z-score 融合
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
├── preprocessing/        A 数据读取与预处理（MVTec 解析、平面去背景、像素索引、缺陷掩码）
├── features/             B 多模态局部特征（法线、多尺度 FPFH、冻结 RGB Backbone、缓存）
├── detector/             C 异常检测（Coreset 特征库、LOF-5NN、双分支融合、模型存取、单测）
├── app/                  D 系统集成（接口契约、四模式 CLI、四联图、HTML/CSV 导出、实时推理服务 live_server.py）
├── evaluation/           E 正式评测模块（I-AUROC / P-AUROC / AUPRO、验证集 p95 阈值、消融）
├── modules/              A/B/C 适配器（将模块包装为统一契约）
├── presentation/         14 页交互汇报页（3D_Pre.html，含第 14 页现场重建动画台）、构建脚本与矢量架构图
├── 启动现场演示台.command macOS 一键双击启动本地实时推理服务并自动打开第 14 页演示台
├── models/               正式特征库（xyz_v2 / fpfh_v2 / rgb_v2 / rgbd_v2）与验证集阈值
├── docs/                 正式评测结果（formal_eval_p2.json 等）与自采建库指南（custom_data_guide.md）
├── requirements.txt      纯 3D 路线依赖（NumPy / SciPy / Open3D / scikit-learn / Matplotlib）
├── requirements-rgb.txt  多模态 RGB / RGBD 可选依赖（PyTorch / Torchvision，仅冻结推理）
├── ab.py                 A/B 命令行入口
├── 分工范围.md            模块边界与团队约定
└── AGENTS.md             项目入口说明
```

---

## 3. 环境

```bash
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
# rgb / rgbd 额外安装；xyz / fpfh 只需上一行
python -m pip install -r requirements-rgb.txt
```

RGB / RGBD 使用 PyTorch 与 Torchvision，首次运行需下载 ImageNet 权重，之后使用本机缓存。Wide ResNet-50-2 冻结权重，仅做前向推理，支持 Apple MPS 和 CPU。

已验证环境：Python 3.12、NumPy 1.26.4、SciPy 1.17.1、Open3D 0.19.0、PyTorch 2.15.0、Torchvision 0.29.2（Apple MPS / CPU）。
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

产物：`outputs/demo_fpfh_v2/index.html`（四联图 + GT 青色轮廓对照 + 验证集阈值判定，双击即开）、`results.csv`、`run_meta.json`。

### 5.4 RGB 与 RGBD 快速开始

下例使用已交付的模型和阈值。两种方法都从 XYZ 文件路径定位同帧 RGB 和前景掩码。

```bash
python -m app.cli predict --method rgbd --path data/raw/cable_gland/test/thread/xyz/000.tiff --out outputs/one_rgbd
python -m app.cli predict --method rgb --path data/raw/cable_gland/test/thread/xyz/000.tiff --out outputs/one_rgb
python -m app.cli demo-mvtec --category cable_gland --method rgbd --per-defect 1 --out outputs/p2_demo_mvtec
python -m app.cli demo-mvtec --category cable_gland --method rgb --per-defect 1 --out outputs/demo_rgb
```

运行后在本地生成五类离线演示页 `outputs/p2_demo_mvtec/index.html`（`outputs/` 不随 Git 分发）。需要重建特征库并复现四组 P2 对照时运行：

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m evaluation.run_eval_p2 --category cable_gland
```

### 5.5 重建特征库（C）

```bash
python -m detector.build_bank --method xyz
OMP_NUM_THREADS=4 python -m detector.build_bank --method fpfh
```

### 5.6 14 页汇报页与第 14 页三维点云重建动画使用说明

#### A. 离线查看（无需启动任何命令）
直接双击打开 [presentation/3D_Pre.html](presentation/3D_Pre.html)（方向键 / 空格翻页，支持在地址栏加 `#s1`～`#s14` 直达指定页）。
- **第 14 页《现场实拍与三维重建交互演示台》** 内置了 4 组真实测试集样本（`螺纹 thread/000`、`弯曲 bent/013`、`孔洞 hole/000`、`合格 good/000`），离线即可完整播放五段式动画：
  1. **① 结构光采图**：俯视平面叠加条纹光带扫描；
  2. **② 点云生成**：2D 像素沿真实深度平滑生长为 3D 点云并切入三维视角；
  3. **③ 去桌面背景**：桌面平面点变为半透明向下剥离消隐，仅留纯净零件；
  4. **④ 双分支扫描**：三维扫描光带掠过零件表面，实时着色并跳动融合得分与 `OK / NG` 徽章；
  5. **⑤ 异常热力图定格**：支持鼠标拖拽 **360° 自由旋转**查看缺陷立体位置，右侧同步显示 2D 热力图。
- 画面下方支持 **「重播全流程」「暂停/继续」** 以及点击 5 个阶段按钮任意跳转。

#### B. 现场导入本机文件实时检测（一键启动）
由于浏览器无法直接运行本地 Open3D / PyTorch 模型，如需点击第 14 页 **「📂 从电脑选择文件并演示」** 对任意新扫描做实时推理，请先启动本地推理服务：

- **macOS 一键启动（推荐）**：直接在 Finder 中双击根目录的 [启动现场演示台.command](启动现场演示台.command)（会自动加载模型并弹出浏览器直达 `http://127.0.0.1:8765/#s14`；若想从第 1 页封面开始演示，访问 `http://127.0.0.1:8765/` 即可）。
- **Windows 一键启动**：首次在新电脑上先运行一次 `scripts/register_live_protocol.ps1` 注册协议，之后点第 14 页的「Start backend」即可。它调用 `scripts/launch_live_server.ps1`，先启动后端，再另开一个 Gemini 2 实拍取景窗口（`capture_gemini2.py --live`，空格拍照）。如果存在 `models/<类别>/station_model.npz`，按固定工位模式运行；后端已在运行时，只补开取景窗口。若不需要相机，可加 `-NoCamera` 参数。
- **命令行启动**：
  ```bash
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m app.live_server --watch outputs/live_inbox
  ```

看到页面右上角变为绿灯 **`● 本地推理服务已连接`** 后，即可通过以下任一方式导入新文件并自动触发五段式动画：
1. **点击按钮选文件 / 直接拖入画布**：
   - **同时多选 `xxx.tiff` + `xxx.png`** → 自动执行完整 **RGBD-2B 双分支** 推理；
   - **单选 `xxx.tiff` 或 `.ply / .pcd` 点云** → 自动识别毫米/米单位、去桌面背景并执行 **FPFH-v2.1 纯 3D** 推理；
2. **真机拍照零点击监听**：将 3D 相机软件导出的新扫描保存到 `outputs/live_inbox/`，页面在 2 秒内自动拉取推理结果并播放动画。

#### C. 重新生成汇报页与自采件建库
```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python presentation/build_deck.py
```
> 注意：现行的 14 页 `3D_Pre.html` 在生成后经过手工修订（第 10 页改进图已重画；第 12 页为新增的真机工位，其中轮廓模板图由 `models/gland_side/station_model.npz` 里的材料概率图渲染；图表里的英文代号改成了中文说明，多处文案已精简），`build_deck.py` 仍是旧的 13 页模板。重新运行会覆盖这些修订，请先把改动同步进构建脚本。配套讲稿见 [presentation/演示讲稿_15分钟.md](presentation/演示讲稿_15分钟.md)。
自采 3D 打印件重采数据集、目录摆放与一键建库步骤详见 [docs/custom_data_guide.md](docs/custom_data_guide.md)。

---

## 6. 接口约定

三段契约的字段、形状、dtype 与校验规则定义见 [app/contracts.py](app/contracts.py) 与 [分工范围.md](分工范围.md)。

关键字段：

| 阶段 | 数据类 | 关键字段 |
|---|---|---|
| A→B | `Sample` | `points`, `pixel_index`, `image_shape`, `input_valid_mask`, `preprocess_id` |
| B→C | `FeatureBundle` | `features`, `feature_valid_mask`, `feature_id` |
| C→D/E | `Prediction` | `point_scores`, `score_map`, `image_score`, `prediction_valid_mask`, `timing`, `status` |

---

## 7. 正式评测与消融（cable_gland）

### 7.1 主实验演进

测试集共 108 帧，含 21 帧正常件和 87 帧缺陷件。表中数值保留四位小数，破折号表示历史报告未提供该指标。正式评测数据见 [docs/results/formal_eval_p2.json](docs/results/formal_eval_p2.json)（v1 历史对照见 [docs/results/cable_gland_eval.json](docs/results/cable_gland_eval.json)）。

| 方法 | I-AUROC | I-AP | 前景 P-AUROC | 全图 P-AUROC | AUPRO@0.30 | 点数基线 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 FPFH（含背景） | 0.4948 | — | — | — | — | 1.0000 | — |
| v2 FPFH 基线 | 0.7526 | 0.9329 | 0.8196 | 0.9152 | 0.6234 | 0.4735 | 0.5254 |
| XYZ-v2 | 0.6798 | 0.9080 | 0.5251 | 0.8716 | 0.2146 | 0.4735 | 0.3551 |
| FPFH-v2.1 | 0.8172 | 0.9525 | 0.8202 | 0.9117 | 0.6176 | 0.4713 | 0.7671 |
| RGB-2B | 0.9316 | 0.9840 | 0.9056 | 0.9253 | 0.7932 | 0.4713 | 0.8322 |
| RGBD-2B-Mean | 0.9518 | 0.9888 | 0.9237 | 0.9355 | 0.8275 | 0.4713 | 0.9080 |
| RGBD-2B-Max | 0.9436 | 0.9861 | 0.9237 | 0.9355 | 0.8275 | 0.4713 | 0.9080 |

### 7.2 逐缺陷表现

每格为该类相对正常件的 I-AUROC，以及在各方法正常验证集 p95 阈值下的命中数 / 缺陷样本数。

| 方法 | bent | cut | hole | thread |
|---|---:|---:|---:|---:|
| FPFH-v2.1 | 1.0000（21/21） | 0.8355（14/22） | 0.8268（15/22） | 0.6147（6/22） |
| RGB-2B | 0.8186（11/21） | 0.9524（16/22） | 0.9675（16/22） | 0.9827（19/22） |
| RGBD-2B-Mean | 1.0000（21/21） | 0.9459（19/22） | 0.9372（18/22） | 0.9264（16/22） |
| RGBD-2B-Max | 1.0000（21/21） | 0.9156（17/22） | 0.9242（17/22） | 0.9372（19/22） |

几何分支对弯曲形变（bent）的 I-AUROC 达到 1.0000；外观分支对螺纹损伤（thread）达到 0.9827。Max 融合同时检出 21/21 个 bent 和 19/22 个 thread。

### 7.3 纯 3D 消融

j3 表示 3 mm 跳变过滤。2 px 边界带只在物体分数聚合时排除。各组共用 j0 前景并真实缺陷区域进行像素评测。

| 配置 | I-AUROC | 前景 P-AUROC | AUPRO@0.30 | F1 |
|---|---:|---:|---:|---:|
| v2 基线（旧阈值） | 0.7526 | 0.8196 | 0.6234 | 0.5254 |
| v2 基线（仅改 p95） | 0.7526 | 0.8196 | 0.6234 | 0.6308 |
| Ablation-P1-Jump3mm-Only | 0.7625 | 0.8202 | 0.6176 | 0.6094 |
| Ablation-P1-Margin2-Top64 | 0.8172 | 0.8202 | 0.6176 | 0.7671 |
| P1 候选（j3 + 2 px + Top32 + p95） | 0.7942 | 0.8202 | 0.6176 | 0.6716 |
| Ablation-FG-only (v2 FG + v1 1.49mm FPFH + 1NN Max) | 0.4171 | 0.7049 | 0.4106 | 0.1277 |
| Ablation-SingleScale-5.5mm (D=33) | 0.7192 | 0.7185 | 0.4819 | 0.3269 |
| Ablation-PureMultiScale-3.2+9.5mm-NoPos (D=66) | 0.7181 | 0.7965 | 0.6019 | 0.3585 |
| Ablation-Detector-1NN-Max (No LOF / No Smooth) | 0.4975 | 0.7542 | 0.5104 | 0.0870 |
| Ablation-Detector-5NN-NoLOF-Top64 | 0.6535 | 0.8121 | 0.5976 | 0.1684 |

### 7.4 无过拟合核验与已知局限

1. **为什么 0.952 不是过拟合（答辩核心论据）**：
   - **全程零网络训练**：3D 分支（69 维多尺度 FPFH + 主轴坐标）为纯手工几何特征，2D 分支（`WideResNet50-2`）使用冻结的 ImageNet 预训练权重，未在 MVTec 3D-AD 上做任何微调或反向传播；
   - **严格三划分隔离**：仅用 223 帧 `train/good` 建库，仅用 23 帧 `validation/good` 标定两分支 Z-score 均值/标准差与 `p95` 阈值，108 帧 `test` 仅用于一次性评测；点数基线为 `0.4713`（随机水平），彻底排除点数泄漏；
   - **吻合顶会基准区间**：工业界与顶会同源无监督多模态方法 **BTF (CVPRW 2023)** 和 **M3DM (CVPR 2023)** 均采用“冻结 2D Backbone + 3D FPFH”路线，其在 MVTec 3D-AD `cable_gland` 上的公开 I-AUROC 区间本身即为 `0.93 ~ 0.98`，本项目 `0.9518` 处于合理、可复现的正常区间。
2. **已知局限与工程边界**：
   - **单类别尺度适配**：当前 FPFH 半径（`3.2 / 9.5 mm`）与平面阈值（`2.5 mm`）针对 `cable_gland`（~8 cm 尺度）设定；迁移至尺寸差异较大的其他类别或结构光自采 3D 打印件时，需按物体物理尺度缩放半径并用正常样本重新建库。
   - **误报与漏检**：Mean 与 Max 共用逐像素等权融合热力图，区别仅在物体级聚合；在 21 帧正常测试件上均有 2 例误报（`Precision = 97.4%`），Max 在 `thread` 上仍漏检 3/22 件。
   - **离线展示说明**：离线演示每类只取一帧，青色真值轮廓仅供对照（本地运行产物见 `outputs/p2_demo_mvtec/results.csv` 与 `outputs/p2_evidence/acceptance.txt`）。仓库内可直接查看：[14 页汇报页](presentation/3D_Pre.html) · [自采建库指南](docs/custom_data_guide.md)

## 8. 团队分工

| 成员 | 模块 | 现行职责 |
|---|---|---|
| A | `preprocessing/` | 数据整理与配对、3×3 eigh 去桌面背景、3 mm 深度飞点滤波、像素索引与有效点 |
| B | `features/` | 体素法线与 69 维多尺度 FPFH+主轴坐标、128 维冻结 RGB（WideResNet50-2）、XYZ 基线与缓存 |
| C | `detector/` | Coreset 特征库、LOF-5NN、2 px 边界抑制、验证集 Z-score 双分支融合、模型存取与单测 |
| D | `app/` | 接口契约校验、四模式 CLI（xyz/fpfh/rgb/rgbd）、统一色标四联图、离线网页与实时推理服务 `live_server.py` |
| E | `evaluation/` | 指标评测（I-AUROC / P-AUROC / AUPRO）、验证集 p95 阈值、消融与防泄漏核查、14 页汇报页 |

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

@inproceedings{roth2022patchcore,
  title     = {Towards Total Recall in Industrial Anomaly Detection},
  author    = {Roth, Karsten and Pemula, Latha and Zepeda, Joaquin and Sch{\"o}lkopf, Bernhard and Brox, Thomas and Gehler, Peter},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {14318--14328},
  year      = {2022}
}

@inproceedings{horwitz2023btf,
  title     = {Back to the Feature: Classical 3D Features are (Almost) All You Need for 3D Anomaly Detection},
  author    = {Horwitz, Eliahu and Hoshen, Yedid},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {2967--2976},
  year      = {2023}
}

@inproceedings{wang2023m3dm,
  title     = {Multimodal Industrial Anomaly Detection via Hybrid Fusion},
  author    = {Wang, Yue and Peng, Jinlong and Zhang, Jiangning and Yi, Ran and Wang, Yabiao and Wang, Chengjie},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {8032--8041},
  year      = {2023}
}
```
