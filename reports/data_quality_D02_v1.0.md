# D02 MVTec AD 数据质量检查报告（v1.0）

- 生成时间：2026-12-25T11:15:52
- 接入类别：bottle, screw
- 图像总数：**772**；损坏：0；问题记录：0
- 完全重复文件：0 个 / 0 组

## 1. 划分结果（split × 图像级标签）

| 类别 | train(normal) | val(normal) | test normal | test anomaly |
|---|---:|---:|---:|---:|
| bottle | 178 | 31 | 20 | 63 |
| screw | 272 | 48 | 41 | 119 |

## 2. 缺陷类型与像素 Mask

- 缺陷类型目录：['broken_large', 'broken_small', 'contamination', 'manipulated_front', 'scratch_head', 'scratch_neck', 'thread_side', 'thread_top']
- 带有效 Mask 的缺陷图：182；缺失 Mask 的缺陷图：**0**
- 缺陷 Mask 面积占比（用于覆盖“局部/微小异常”维度）：min=0.0010，P25=0.0026，median=0.0044，P75=0.0268，max=0.2742。

## 3. 图像规格
- 常见尺寸：{'1024x1024': 480, '900x900': 292}

## 4. 问题明细
- 未发现损坏、缺失 Mask 或 train 含缺陷等问题。

## 5. 划分与使用说明

- MVTec 为无监督异常检测数据：`train/` 仅含正常样本，PatchCore 记忆库只用 train；
- `val/` 由 train 正常样本固定种子切出，**仅用于确定图像/像素异常阈值**；
- 官方 `test/`（含 good 与各类缺陷及像素 Mask）只用于最终评测，不参与特征记忆、阈值或超参选择；
- 图像与 Mask 评测时统一 resize 到配置尺寸（图像双线性、Mask 最近邻），Pixel AUROC/AUPRO 在该分辨率计算，已在评测报告注明。

## 6. 来源与许可
- 数据集：MVTec Anomaly Detection（MVTec Software GmbH），官方下载页 https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads ；使用须遵守 MVTec AD 许可（研究/教学用途），不得将原始数据入库 Git。
- 本次由本机已有的官方完整副本导入 bottle、screw 两类，未联网下载。
