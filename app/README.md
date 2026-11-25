# D 模块：系统与集成

3D 缺陷检测小组作业 · **D 的交付物**（统一运行入口、公共接口、结果可视化与导出、集成检查）

---

## 1. 这一套东西解决什么问题

五个人并行开发时，最容易死在“模块拼不起来”。本项目用**数据类契约 + 校验器**把接口钉死：

- A/B/C 各自实现函数，只要输入输出满足 `app/contracts.py` 的字段约定，就能直接插进来；
- D 提供**模拟模块**，在 A/B/C 交付前就能跑通界面、导出和演示；
- 每个阶段的输出都会被立刻校验，字段错、形状错、点数对不上，**当场报错并指出是哪一步**，而不是等到最后跑出个 NaN。

---

## 2. 目录

```
app/
├── contracts.py          接口契约（Sample / FeatureBundle / Prediction / Label）+ 校验器
├── registry.py           模块注册表：自动检测 modules/，缺失则回退模拟实现
├── pipeline.py           A→B→C 串联、逐段校验、耗时统计、错误隔离
├── mocks.py              A/B/C 的模拟实现（MOCK，仅用于开发联调）
├── render.py             四联图：RGB / 点云 / 热力图 / 分数分布
├── export.py             HTML 索引页 + CSV + run_meta.json
├── cli.py                统一入口（check / demo / demo-real / predict / build-bank）
├── check_integration.py  集成检查（含负向测试）
└── reference/
    └── a_mvtec_reader.py MVTec 3D-AD 参考读取器（临时，供 A 接管）
```

---

## 3. 快速开始

```bash
# 集成检查（10 项，含 4 项负向测试）
python -m app.cli check

# 模拟数据端到端演示
python -m app.cli demo --n-normal 10 --n-test 8 --out outputs/demo

# 真实 MVTec 数据演示（特征与检测器仍为 MOCK）
python -m app.cli demo-real --category bagel --n-train 30 --per-defect 2 --out outputs/bagel_demo

# 单样本
python -m app.cli predict --mock --defect dent --out outputs/one
```

产物目录包含 `index.html`（双击即可演示，图片全部内嵌）、`results.csv`、`run_meta.json`。

---

## 4. 接口契约（不得随意更改）

### A → B：`Sample`

| 字段 | 类型 | 约定 |
|---|---|---|
| `sample_id` | str | 唯一编号 |
| `category` | str | 类别名（如 `bagel`） |
| `rgb` | `(H,W,3) uint8` | RGB 顺序 |
| `points` | `(N,3) float32` | **单位：米**，已剔除无效点与背景 |
| `pixel_index` | `(N,) int64` | 第 i 个点对应原图展平索引，**不得重复** |
| `image_shape` | `(H,W)` | 原图尺寸 |
| `input_valid_mask` | `(H,W) bool` | 输入有效区域（**由预处理决定，不得依据真实缺陷标注生成**） |
| `preprocess_id` | str | 预处理配置版本，用于检查缓存是否匹配 |

### B → C：`FeatureBundle`

| 字段 | 类型 | 约定 |
|---|---|---|
| `features` | `(N,D) float32` | 行顺序与 `points` **完全一致** |
| `feature_valid_mask` | `(N,) bool` | 哪些点成功算出特征；无效点**保留原位置**并标记，不得删除 |
| `feature_id` | str | 特征类型 + 参数 + 版本 |
| `sample_id` / `preprocess_id` | str | 透传，防止缓存混用 |

### C → D/E：`Prediction`

| 字段 | 类型 | 约定 |
|---|---|---|
| `point_scores` | `(N,)` | 点级异常分数，**越大越异常** |
| `score_map` | `(H,W)` | 由 C 映射回原图，D 不得重算 |
| `image_score` | float | 物体级分数 |
| `prediction_valid_mask` | `(H,W) bool` | 实际得到有效预测的位置 |
| `model_id` / `sample_id` | str | 版本信息 |
| `timing` | dict | 各阶段耗时（D 会覆盖为实测值） |
| `status` | str | `ok` 或 `error: ...` |

**三条硬规则**

1. `points[i]` 与 `pixel_index[i]` 一一对应，下游不得删点或重排；
2. 所有分数统一为“越大越异常”；
3. 真实标签走独立接口（`Label`），**不进入任何算法输入**。

---

## 5. A / B / C 需要实现什么

把文件放到项目根目录的 `modules/` 下即可自动接管（见 `registry.py`）：

```python
# modules/a.py
def load_sample(path, **cfg) -> Sample: ...
def list_samples(root, split) -> list[dict]: ...

# modules/b.py
def extract_features(sample: Sample, **cfg) -> FeatureBundle: ...

# modules/c.py
class Detector:
    model_id: str
    def fit(self, bundles): ...
    def predict(self, sample, bundle) -> Prediction: ...
    def save(self, path): ...
    def load(self, path): ...
```

替换后运行 `python -m app.cli check`，全部 PASS 即表示接口可替换（“节点 1”达成）。

---

## 6. 真实数据事实（实测，可直接给 A 用）

`data/mvtec3d/` 下共 **10 类、4147 个样本**（2656 训练 / 294 验证 / 1197 测试），
解压后约 23.3 GB。目录结构：

```
<类别>/
├── calibration/                相机标定文件
├── train/good/{rgb,xyz}        仅正常样本
├── validation/good/{rgb,xyz}   仅正常样本
└── test/<缺陷>/{rgb,xyz,gt}     good + 各类缺陷，gt 为像素级缺陷掩码
```

### 各类别统计（实测）

| 类别 | 训练 | 验证 | 测试 | 去背景后点数 | 尺寸 (cm) | 缺陷类型 |
|---|---:|---:|---:|---:|---|---|
| bagel | 244 | 22 | 110 | 202,657 | 11.1×11.1×7.1 | combined, contamination, crack, good, hole |
| cable_gland | 223 | 23 | 108 | 22,843 | 8.0×9.6×6.5 | bent, cut, good, hole, thread |
| carrot | 286 | 29 | 159 | 29,742 | 10.6×10.3×3.2 | combined, contamination, crack, cut, good, hole |
| cookie | 210 | 22 | 131 | 89,577 | 8.6×6.9×4.4 | combined, contamination, crack, good, hole |
| dowel | 288 | 34 | 130 | 13,005 | 5.1×5.2×1.9 | bent, combined, contamination, cut, good |
| foam | 236 | 27 | 100 | 263,461 | 19.4×19.5×13.7 | color, combined, contamination, cut, good |
| peach | 361 | 42 | 132 | 73,853 | 9.0×6.3×5.4 | combined, contamination, cut, good, hole |
| potato | 300 | 33 | 114 | 81,612 | 18.1×15.5×8.7 | combined, contamination, cut, good, hole |
| rope | 298 | 33 | 101 | 50,737 | 19.7×7.0×6.2 | contamination, cut, good, open |
| tire | 210 | 29 | 112 | 103,007 | 13.5×16.6×16.6 | combined, contamination, cut, good, hole |

### 实测结论

| 项目 | 事实 |
|---|---|
| `xyz/*.tiff` | **float32**，尺寸随类别变化（400×400 ～ 900×900，可能非正方形） |
| 单位 | **已经是米**，不需要毫米换算 |
| 无效点 | 三通道全为 `0`（约 16%），**不是 NaN** |
| `rgb/*.png` | 8 位 RGB，与 xyz **同尺寸**且逐像素对齐 |
| 背景 | **含近似平面的背景板**，必须 RANSAC 剔除，否则 FPFH 与最近邻被背景主导 |
| 点数跨度 | **1.3 万 ～ 26 万**（dowel 最小，foam 最大，差 20 倍） |

> 点数跨度这么大，C 的 coreset 规模**必须按类别自适应**，用固定值会在一半类别上崩掉。

### 缺陷类型分布（对实验设计很关键）

- **几何类缺陷**：`hole`、`cut`、`bent`、`crack`、`open`、`combined`
- **外观类缺陷**：`contamination`（污染）、`color`（仅 foam 有，纯颜色缺陷）

两类缺陷天然可分，**直接支撑“2D 特征 vs 3D 特征”的对照实验**：
几何缺陷上 3D 应占优，`contamination` / `color` 上 2D 可能更稳。

> 注意：`tire` 的 `combined` 只有 **5 个样本**，评测时该类别的指标会非常不稳定，建议单独说明或合并。

参考实现见 `app/reference/a_mvtec_reader.py`（含 RANSAC 去背景、`list_samples`、`load_gt_mask`）。
单样本读取 + 去背景约 0.06 s。

## 7. 集成检查（`python -m app.cli check`）

| 检查项 | 含义 |
|---|---|
| 契约版本 | 打印当前版本号 |
| 模块来源 | 真实还是模拟 |
| 建库 | 特征维度、成功样本数、耗时 |
| 链路 · 正常样本 / 缺陷样本 | 三段是否全部通过校验 |
| 耗时统计 | `B.features` / `C.predict` 是否都有值 |
| **负向测试 ×4** | 故意构造 `points` 维度错误、`pixel_index` 长度不符、`image_shape` 不一致、`pixel_index` 重复，**必须全部报错** |

负向测试的意义：防止“校验器永远通过”这种假集成。

---

## 8. 当前状态与限制

- ✅ 接口契约、校验、统一入口、四联图、HTML/CSV 导出、集成检查 —— **已完成并实测通过**
- ✅ 真实 MVTec 数据已打通（bagel 376 个样本，读取与渲染正常）
- ⚠️ `mocks.py` 里的特征与检测器**只是占位**，不代表算法效果，界面上已强制标注“模拟数据”
- ⚠️ 演示时点云会抽稀到 3 万点（仅影响显示与 mock 速度，正式评测不得抽稀）
- ⚠️ 热力图色标是**全页统一**的（取所有样本点级分数的 99 分位），这是刻意设计，避免每张图各自拉伸

---

## 9. 给组员的交接说明

- **A**：直接接管 `app/reference/a_mvtec_reader.py`，补上数据划分清单与缓存即可；
- **B**：`extract_features(sample) -> FeatureBundle`，注意 `feature_valid_mask` 要保留无效点位置；
- **C**：`Detector.fit/predict`，`score_map` 由你负责映射回原图，别让 D 重算；
- **E**：`Prediction` 与 `Label` 都已就绪，可以直接接指标脚本；`results.csv` 里已含每次运行的耗时字段。
