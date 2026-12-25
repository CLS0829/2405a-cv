# D03 铸件分类评测报告（test_clean）

- 生成时间：2026-12-24T16:28:45
- 数据集版本：v1.0；样本来源：`test_clean`；样本量：**651**
- 模型版本：`resnet18-d03-v0.1.0`
- NG 判定阈值：0.5
- 预测明细（可复算）：`experiments/predictions/D03_test_clean_resnet18-d03-v0.1.0_20261224_162838.csv`

## 1. 核心指标（NG 为正类）

| Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.9954 | 1.0000 | 0.9934 | 0.9967 |

支持样本数：OK=198，NG=453。

## 2. 混淆矩阵

| 真实\预测 | 预测 OK | 预测 NG |
|---|---:|---:|
| **真实 OK** | 198 (TN) | 0 (FP误报) |
| **真实 NG** | 3 (FN漏检) | 450 (TP) |

![confusion](figures/D03_cm_test_clean_resnet18-d03-v0.1.0_20261224_162838.png)

## 3. Badcase 统计

- 误报 FP（OK→NG）：**0**
- 漏检 FN（NG→OK）：**3**
- 每条错误样本的原图、预测、GT、证据与待验证根因见 `badcases/D03/20261224_162838/`，汇总见 `badcases/D03/badcase_records.jsonl`。

### 高置信度错误 Top（最多20条）

| case_id | 真实 | 预测 | NG概率 | 置信度 | 路径 |
|---|---|---|---:|---:|---|
| D03_TESTCLEAN_0080 | NG | OK | 0.078 | 0.922 | `datasets/D03_Casting/raw/casting_data/casting_data/test/def_front/cast_def_0_150.jpeg` |
| D03_TESTCLEAN_0122 | NG | OK | 0.100 | 0.900 | `datasets/D03_Casting/raw/casting_data/casting_data/test/def_front/cast_def_0_1591.jpeg` |
| D03_TESTCLEAN_0185 | NG | OK | 0.251 | 0.749 | `datasets/D03_Casting/raw/casting_data/casting_data/test/def_front/cast_def_0_2102.jpeg` |

## 4. Golden Test Set 审核状态

- Golden 版本：v1.0，共 100 条；
- 标签依据：Kaggle 官方 ok_front/def_front 目录标签；
- 人工审核：**pending**，建议至少抽检 20 条，当前已记录审核 0 条。
- 审核完成前，上述指标是模型对“官方目录标签”的真实预测结果，但不能声称 Golden 标签已全部人工核验。

## 5. 复现方式

```bash
# 重新推理并评测（需要权重）
python scripts/evaluate_d03.py --source test_clean

# 不加载模型，仅用已保存预测 CSV 复算指标（TC23）
python scripts/evaluate_d03.py --from-predictions experiments/predictions/D03_test_clean_resnet18-d03-v0.1.0_20261224_162838.csv
```

## 6. 结论真实性声明

本报告全部指标由模型对未参与训练的测试/Golden 样本的真实预测计算得到，预测逐条保存在上述 CSV，未使用 Mock 数据或训练集结果冒充测试结果。Badcase 根因为待人工验证的假设，不作为最终定论。
