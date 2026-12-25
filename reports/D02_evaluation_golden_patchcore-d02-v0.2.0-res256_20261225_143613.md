# D02 MVTec 异常检测评测报告（golden）

- 生成时间：2026-12-25T14:36:22
- 数据集版本：v1.0；来源：`golden`；样本量：**100**
- 类别：bottle, screw；模型：`patchcore-d02-v0.2.0-res256`
- 评测分辨率：224×224（Mask 最近邻缩放）
- 预测明细：`experiments/predictions/D02_golden_patchcore-d02-v0.2.0-res256_20261225_143613.csv`

## 1. 核心指标

| Image AUROC | Pixel AUROC | AUPRO(FPR≤0.3) | 图像F1(异常) | Recall(异常) | Precision |
|---:|---:|---:|---:|---:|---:|
| 0.8901 | 0.9936 | 0.9096 | 0.6726 | 0.5067 | 1.0000 |

支持样本：normal=25，anomaly=75。

### 混淆矩阵（阈值来自正常 val 分位数，未使用 test 标签）

| 真实\预测 | normal | anomaly |
|---|---:|---:|
| **normal** | 25 (TN) | 0 (FP) |
| **anomaly** | 37 (FN) | 38 (TP) |

![score](figures/D02_scores_golden_patchcore-d02-v0.2.0-res256_20261225_143613.png)

![cm](figures/D02_cm_golden_patchcore-d02-v0.2.0-res256_20261225_143613.png)

## 2. 分类别指标

| 类别 | n | Image AUROC | 阈值 | TN | FP | FN | TP | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bottle | 28 | 1.0000 | 1.816 | 8 | 0 | 0 | 20 | 1.0000 |
| screw | 72 | 0.7797 | 2.279 | 17 | 0 | 37 | 18 | 0.3273 |

### 各缺陷类型召回（图像级）

| 缺陷类型 | 样本数 | 检出数 | Recall |
|---|---:|---:|---:|
| broken_large | 6 | 6 | 1.0000 |
| broken_small | 7 | 7 | 1.0000 |
| contamination | 7 | 7 | 1.0000 |
| manipulated_front | 11 | 0 | 0.0000 |
| scratch_head | 13 | 4 | 0.3077 |
| scratch_neck | 11 | 5 | 0.4545 |
| thread_side | 12 | 3 | 0.2500 |
| thread_top | 8 | 6 | 0.7500 |

## 3. 定位质量与 Badcase

- 漏检 FN：**37**；误报 FP：**0**；图像判对但 IoU<0.1 的定位偏差候选：**4**；已落盘证据组：12（每类最多 8 组）。
- 证据目录：`badcases/D02/20261225_143613/`，汇总库 `badcases/D02/badcase_records.jsonl`；每组含原图、GT Mask、热力图、record.json（分数/IoU/待验证根因/优化方向）。

![cases](figures/D02_cases_golden_patchcore-d02-v0.2.0-res256_20261225_143613.png)

## 4. 口径与局限（必须如实说明）

- Image AUROC 只依赖分数排序，与阈值无关；F1/Recall/混淆矩阵依赖阈值，阈值由未进入记忆库的正常 val 分数 99% 分位（像素为 99.9%）确定。每类 val 仅约 30~50 张，高分位接近 val 最大值，阈值可能偏高并导致漏检，这是当前 Baseline 的真实局限，未通过偷看 test 标签调阈值来美化。
- Pixel AUROC/AUPRO 在 224×224 缩放分辨率计算；AUPRO 为按缺陷连通域重叠率在 FPR≤0.3 区间积分的教学实现，与 MVTec 官方原始分辨率 AUPRO 可能有小幅数值差异。
- 记忆库采用随机均匀子采样（每类 20000 patch）替代计算昂贵的 greedy coreset，可能损失少量正常模式覆盖。

## 5. Golden Test Set 审核状态

- Golden 版本：v1.0，共 100 条；
- 人工审核：**pending**，建议抽检 20 条，当前已记录 0 条。
- 审核完成前，不声称 Golden 标签已全部人工核验。

## 6. 复现方式

```bash
python scripts/prepare_d02.py
python scripts/train_d02.py
python scripts/evaluate_d02.py --source golden
```

## 7. 真实性声明

全部指标来自 PatchCore 对未参与记忆库拟合的 test/Golden 样本的真实推理，逐条分数与预测保存在上述 CSV，未使用 Mock 数据、训练集结果或编造指标。Badcase 根因为待人工验证的假设。
