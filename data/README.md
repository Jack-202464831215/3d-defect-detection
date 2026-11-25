# 数据目录（内容不入库）

数据集不随仓库分发，请自行从 MVTec 官网申请下载：
https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad

解压后把类别文件夹放到这里，形成：

    data/raw/
    └── cable_gland/
        ├── calibration/
        ├── train/good/{rgb,xyz}
        ├── validation/good/{rgb,xyz}
        └── test/<缺陷>/{rgb,xyz,gt}

随后命令中的 --root 指向 data/raw。

许可为 CC BY-NC-SA 4.0，仅限非商业用途，详见上级目录的 NOTICE.md。
