# 自采 3D 打印件数据集建库与现场演示指南

当你使用 **DLP LightCrafter 4500 + 工业相机** 对 3D 打印零件实拍时，即使零件外形与 MVTec 3D-AD `cable_gland` 相似，也会因为**打印层纹、材质反光、打光色温、相机内参与点云噪声**等域差异导致直接复用旧特征库出现大量误报。按本指南用自己的相机重采一个小数据集建库（约 15 分钟采集 + 2 分钟建库），即可达到真实可复现的现场检测效果。

---

## 一、拍多少张？怎么拍？（最省力且有效的采集规范）

| 划分 | 建议帧数 | 拍摄对象 | 拍摄要求 |
|---|---:|---|---|
| `train/good` | **25 ~ 40 帧** | **全部为正常 3D 打印件** | 每次稍微平移或旋转零件（覆盖常见摆放朝向，例如每转 15°~20° 拍一张），**不要放任何缺陷件** |
| `validation/good` | **10 ~ 15 帧** | **全部为正常 3D 打印件** | 独立拍摄，仅用于无泄漏标定双分支 Z-score 与 `p95` 阈值 |
| `test/good` | **5 ~ 10 帧** | 正常 3D 打印件 | 检验正常件是否零误报 |
| `test/<缺陷名>` | **每类 5 ~ 10 帧** | 人工制造缺陷的打印件 | 例如 `cut`（切口）、`hole`（钻孔）、`scratch`（表面划痕/白痕）、`bent`（压弯/打印变形） |

### 实拍 4 条关键防坑原则
1. **固定相机与打光**：采集训练、验证、测试和现场演示时，尽量保持相机高度、倾角与环境光源一致（2D 外观支路对大幅色温/曝光变化敏感）。
2. **保持背景为平整桌面**：桌面尽量平整、哑光、单色（避免高反光玻璃桌或杂物），确保模块 A 的 `3×3 eigh` 平面分割能干净剥离背景。
3. **缺陷清晰可见**：优先在零件朝向相机的表面制造可被结构光和 RGB 同时或单侧感知的缺陷（例如 2~5 mm 缺口/孔洞、明显弯曲、表面深浅划痕）。
4. **单位无所谓（米或毫米都行）**：`app/live_server.py` 会自动判断包围盒跨度，若大于 `1.5` 自动按毫米转为米；若用正式建库脚本，统一记录你的导出单位（`--unit m` 或 `--unit mm`）。

---

## 二、文件格式与目录结构

### 情况 A：结构光软件导出对齐的 `xyz.tiff` + `rgb.png`（推荐，开启完整 RGBD-2B 双分支）
按与 MVTec 3D-AD 完全一致的目录摆放（假设你的自定义类别名为 `my_part`）：

```text
data/raw/my_part/
├── train/
│   └── good/
│       ├── rgb/  (000.png, 001.png, ..., 029.png)
│       └── xyz/  (000.tiff, 001.tiff, ..., 029.tiff)   # H×W×3 浮点图 (X, Y, Z)，缺测点填 0
├── validation/
│   └── good/
│       ├── rgb/  (000.png, ..., 011.png)
│       └── xyz/  (000.tiff, ..., 011.tiff)
└── test/
    ├── good/
    │   ├── rgb/
    │   └── xyz/
    └── scratch/          # 或 cut / hole / bent，可按需建多个缺陷子目录
        ├── rgb/
        ├── xyz/
        └── gt/           # 可选：若想算像素级 P-AUROC/AUPRO 再补黑白掩码；仅现场演示可放全黑图或跳过
```

### 情况 B：结构光软件只导出 `.ply` / `.pcd` 点云（单文件点云）
- **实时推理演示**：直接把 `.ply` / `.pcd` 拖入第 13 页画布或点「从电脑选择文件」即可，后端 `app/live_server.py` 已内置自动 `mm → m` 单位识别、`3×3 eigh` 桌面平面剥离和纯 3D `FPFH-v2.1` 推理。
- **若需用 `.ply` 批量重新建库**：用相机内参 `(fx, fy, cx, cy)` 将每个 `.ply` 投影回 `H×W×3` 的 `xyz.tiff`（并配对同帧 `rgb.png`），或联系我为你加一条 20 行的 `.ply → xyz.tiff` 批量转换脚本即可直接复用整套 RGBD-2B 建库流程。

---

## 三、一键重建特征库与标定阈值

假设你的 3D 打印件尺寸与 `cable_gland` 相近（约 `6 ~ 10 cm`），无需改任何参数，直接按下面两条命令建库：

```bash
# 1. 若导出单位是米（m），直接跑多模态全流程建库 + 验证集阈值标定 + 评测
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  /opt/anaconda3/envs/3d-fpfh/bin/python3 -m evaluation.run_eval_p2 --category my_part
```

> **如果打印件尺寸明显不同**（例如只有 `3 cm` 或大到 `20 cm`）：按物体实际最大边长 $L$ 相对 `8 cm` 的比例 $s = L / 8$ 等比例缩放 `models/fpfh_v2_pilot.json` 中的 `radii_m`（如 `3.2*s mm` 与 `9.5*s mm`）及 `voxel_sizes_m`，再重新执行上述命令即可。

---

## 四、答辩现场启动实时演示台（第 13 页）

### 方式 1：点击按钮选文件演示（最稳妥、可控）
```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  /opt/anaconda3/envs/3d-fpfh/bin/python3 -m app.live_server --category cable_gland
```
（换成自采件时把 `--category cable_gland` 改为 `--category my_part`）

启动后浏览器打开：
`http://127.0.0.1:8765/#s13`（或直接打开 `presentation/3D_Preview.html#s13`，右上角会自动显示绿点 `本地推理服务已连接`）。

- 点 **「📂 从电脑选择文件并演示」**（或直接把文件拖入画布）：
  - **同时多选** `xxx.tiff` + `xxx.png` → 自动执行完整 **RGBD-2B 双分支** 推理；
  - **单选** `xxx.tiff` 或 `xxx.ply / .pcd` → 自动执行 **FPFH-v2.1 纯 3D** 推理；
  - 约 0.9 秒内完成计算并自动播放五段式动画：**结构光条纹采图 → 三维点云生长 → 桌面背景剥离 → 双分支扫描 → 异常热力图定格（可拖拽 360° 旋转）**。

### 方式 2：真机拍照自动触发（零点击监听）
启动时附加 `--watch` 参数：
```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  /opt/anaconda3/envs/3d-fpfh/bin/python3 -m app.live_server --watch outputs/live_inbox
```
你的相机采集软件拍完照，只要把新文件保存到 `outputs/live_inbox/`，第 13 页会在 2 秒内自动拉取推理结果并播放完整重建与热力图动画。

### 离线兜底保障
若现场未启动 `live_server`，直接双击打开 `presentation/3D_Preview.html` 翻到第 13 页，依然可以点击下方 4 组内置真实测试集样例（`thread/000`、`bent/013`、`hole/000`、`good/000`）完整演示五段式三维点云生成与异常热力图动画，确保答辩零翻车。
