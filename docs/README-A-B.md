# A → B：从一张扫描到逐点特征

这份工程只实现 A（数据与预处理）和 B（三维特征）。没有正常特征库、异常分数、检测阈值或最终评价；FPFH 的 33 个数也不是 33 个异常分数。

```text
RGB PNG + XYZ TIFF
        │ A：匹配文件、过滤缺测、坐标转米、保存像素索引
        ▼
points[N, 3] + pixel_index[N]
        │ B：原坐标 XYZ，或估计法线后提取 FPFH
        ▼
features[N, 3 或 33] + feature_valid_mask[N]
        │ 交给 C：建库/评分；C 根据 pixel_index 把分数放回原图
        ▼
最终热力图（不在本模块）
```

C 的接入步骤和验收标准见 [agent.md](agent.md)。早期合成演示、Potato 子集和测试脚本已移出生产目录，仅保留本地归档，不是运行依赖。

## 按代码学三个关键步骤

**1. A 怎样让点找得到原来的像素？** 看 [preprocessing/mvtec.py](../preprocessing/mvtec.py) 的 `load_sample`。三通道 XYZ 图和 RGB 图尺寸相同；像素 `(r, c)` 的展平索引是 `r × W + c`。先做二维有效掩码，排除非有限坐标、整行 `(0,0,0)`，再按同一掩码取点和索引。不能因为某一个坐标分量是零就删点：例如 X=0 也可能表示一个合法测量。第一版保留传感器测到的背景，不做物体分割、插值、降采样或逐样本缩放。单位由调用方查证后显式传入。

**2. B 为什么需要法线？** 看 [features/descriptors.py](../features/descriptors.py)。XYZ 基线只看点的位置。FPFH 想知道点周围是平的、弯的还是有边缘，所以先在小球里找邻居，用 PCA 找最贴合这些邻居的局部平面。垂直于平面的箭头就是法线；同一平面可以得到正反两根箭头，所以在相机坐标系中统一让它朝相机原点。Open3D 再把局部几何关系统计成 33 维 FPFH。孤立点、近共线邻域等没有可靠法线，不参与 FPFH 邻域；计算结束后仍放回原来的行。无效行填零，并用掩码标记，**零占位不是合法特征，也不是异常分数**。

**3. 怎样试半径而不偷看答案？** 看 [features/pilot.py](../features/pilot.py)。从少量正常训练扫描估计最近邻点距 `d`，法线半径固定为 `3d`，在正常验证扫描上比较 FPFH 半径 `4d / 6d / 8d`。半径太小可能没有足够邻居，太大则可能把缺陷周围和正常表面混在一起。现阶段报告的是有效特征比例与计算时间，不是检测准确率；接入 C/E 后再比较正常验证表现，并在正式测试前冻结参数。

## 在正式数据上运行：Cable Gland

从 [MVTec 官方页](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) 获取数据，按其 CC BY-NC-SA 4.0 许可用于非商业课程项目。保留解压包里的 `cable_gland/train/good/{rgb,xyz}`、`cable_gland/validation/good/{rgb,xyz}`、`cable_gland/test/{good,缺陷类别}/{rgb,xyz}` 等目录；`--root` 指向 **包含** `cable_gland` 的父目录。根据[论文表 1](https://arxiv.org/html/2112.09045#S3)，首类完整包应核对训练 223、验证 23、测试 108 帧。

当前类别位于 `data/raw/cable_gland`，用 `--root data/raw`。已核对全部 354 帧的 RGB/XYZ 配对和点到像素的映射，其中 87 帧异常样本的真值掩码也通过独立读取检查。抽查正常训练帧的原始 Z 在 0.62–0.69 左右，符合约 65 厘米的拍摄尺度，所以这里用 `--unit m`。本机沿用 `learning3d`；其他电脑使用既有 Python 环境，依赖见 [requirements-ab.txt](../requirements-ab.txt)。

```powershell
Set-Location 'D:\Desktop\3D'  # 其他电脑改成自己的项目目录
$p = 'C:\Users\Dinking\miniconda3\envs\learning3d\python.exe'  # 或当前环境的 python
$env:OMP_NUM_THREADS = '4'
$cable = @('--root', 'data/raw', '--category', 'cable_gland', '--unit', 'm')
& $p ab.py inspect @cable --out outputs/ab/reports/cable_gland_manifest.json
& $p ab.py pilot @cable --limit 3 --out outputs/ab/reports/cable_gland_pilot.json

# 取中档半径做接口联调，不用测试样本选半径，也不把它当最终配置。
$cfg = (Get-Content outputs/ab/reports/cable_gland_pilot.json -Raw | ConvertFrom-Json).trials[1].config
$normal = $cfg.normal_radius_m.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
$radius = $cfg.fpfh_radius_m.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
& $p ab.py extract @cable --split test --group good --method xyz --out outputs/ab/examples/cable_gland_good_xyz.npz
& $p ab.py extract @cable --split test --group good --method fpfh --normal-radius-m $normal --fpfh-radius-m $radius --out outputs/ab/examples/cable_gland_good_fpfh.npz
```

`inspect` 只读取数据，记录 ID、尺寸和有效点数。重复执行同样的 `extract` 应看到 `cache=hit`；缓存默认在 `outputs/ab/cache/`。示例输出只供测试接口，C 建库必须使用 `train/good`，不能使用这里的测试样例。

交给 C 的 Python 接口是 `load_sample` 的 `Sample` 和 `extract_features`（或 `cached_features`）的 `FeatureResult`。`feature_id` 标识方法、参数和实现版本，`preprocess_id` 标识坐标换算和有效像素规则；缓存另校验点坐标内容。合成/真实样本都遵循 `features[i] ↔ points[i] ↔ pixel_index[i]`。`feature_valid_mask` 只表示有没有特征，不能拿它缩小正式评测区域。E/D 如需真实缺陷掩码，调用独立的 [preprocessing/annotations.py](../preprocessing/annotations.py)，B 的输入与导出没有该字段。
