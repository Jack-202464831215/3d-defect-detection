# 许可与数据来源说明

## 代码

本仓库代码为《3D 视觉智能技术》课程作业，**尚未指定开源许可**。
在团队确认许可之前，默认保留所有权利（All rights reserved）。

## 数据：MVTec 3D-AD

本仓库**不包含**任何数据集文件。实验所用的 [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad)
数据集需自行申请下载，其使用受以下条款约束：

- 许可：**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
  (CC BY-NC-SA 4.0)**
- 仅限**非商业**用途；课程项目属于允许范围
- 二次分发须保留署名并以相同许可共享
- 学术使用须引用原论文（见下）

因此本仓库的 `.gitignore` 显式排除了 `data/` 目录与所有数据压缩包。
**请勿将数据集文件提交到本仓库。**

## 预训练产物

`models/*.npz` 是基于上述数据训练得到的特征库（每条库特征为 FPFH 或 XYZ 描述子）。
它们不包含原始图像或点云，但**由受限数据派生**，同样仅限非商业用途。

## 引用

```bibtex
@inproceedings{bergmann2022mvtec3dad,
  title     = {The MVTec 3D-AD Dataset for Unsupervised 3D Anomaly Detection and Localization},
  author    = {Bergmann, Paul and Jin, Xin and Sattlegger, David and Steger, Carsten},
  booktitle = {Proceedings of the 17th International Joint Conference on Computer Vision,
               Imaging and Computer Graphics Theory and Applications (VISAPP)},
  pages     = {202--213},
  year      = {2022},
  doi       = {10.5220/0010865000003124}
}
```
