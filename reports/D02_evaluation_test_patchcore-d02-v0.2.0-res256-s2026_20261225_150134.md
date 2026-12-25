# D02 MVTec 异常检测评测报告（test）

- 生成时间：2026-12-25T15:01:53
- 数据集版本：v1.0；来源：`test`；样本量：**243**
- 类别：bottle, screw；模型：`patchcore-d02-v0.2.0-res256-s2026`
- 评测分辨率：224×224（Mask 最近邻缩放）
- 预测明细：`experiments/predictions/D02_test_patchcore-d02-v0.2.0-res256-s2026_20261225_150134.csv`

## 1. 核心指标

| Image AUROC | Pixel AUROC | AUPRO(FPR≤0.3) | 图像F1(异常) | Recall(异常) | Precision |
|---:|---:|---:|---:|---:|---:|
| 0.9256 | 0.9919 | 0.9090 | 0.6568 | 0.4890 | 1.0000 |

支持样本：normal=61，anomaly=182。

### 混淆矩阵（阈值来自正常 val 分位数，未使用 test 标签）

| 真实\预测 | normal | anomaly |
|---|---:|---:|
| **normal** | 61 (TN) | 0 (FP) |
| **anomaly** | 93 (FN) | 89 (TP) |

![score](figures/D02_scores_test_patchcore-d02-v0.2.0-res256-s2026_20261225_150134.png)

![cm](figures/D02_cm_test_patchcore-d02-v0.2.0-res256-s2026_20261225_150134.png)

## 2. 分类别指标

| 类别 | n | Image AUROC | 阈值 | TN | FP | FN | TP | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bottle | 83 | 1.0000 | 1.837 | 20 | 0 | 0 | 63 | 1.0000 |
| screw | 160 | 0.8309 | 2.403 | 41 | 0 | 93 | 26 | 0.2185 |

### 各缺陷类型召回（图像级）

| 缺陷类型 | 样本数 | 检出数 | Recall |
|---|---:|---:|---:|
| broken_large | 20 | 20 | 1.0000 |
| broken_small | 22 | 22 | 1.0000 |
| contamination | 21 | 21 | 1.0000 |
| manipulated_front | 24 | 1 | 0.0417 |
| scratch_head | 24 | 3 | 0.1250 |
| scratch_neck | 25 | 17 | 0.6800 |
| thread_side | 23 | 1 | 0.0435 |
| thread_top | 23 | 4 | 0.1739 |

## 3. 定位质量与 Badcase

- 漏检 FN：**93**；误报 FP：**0**；图像判对但 IoU<0.1 的定位偏差候选：**6**；已落盘证据组：14（每类最多 8 组）。
- 证据目录：`badcases/D02/20261225_150134/`，汇总库 `badcases/D02/badcase_records.jsonl`；每组含原图、GT Mask、热力图、record.json（分数/IoU/待验证根因/优化方向）。

![cases](figures/D02_cases_test_patchcore-d02-v0.2.0-res256-s2026_20261225_150134.png)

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
python scripts/evaluate_d02.py --source test
```

## 7. 真实性声明

全部指标来自 PatchCore 对未参与记忆库拟合的 test/Golden 样本的真实推理，逐条分数与预测保存在上述 CSV，未使用 Mock 数据、训练集结果或编造指标。Badcase 根因为待人工验证的假设。
