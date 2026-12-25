# D02 MVTec Golden Test Set 变更记录

## v1.0 (初始版本)
- 构建时间：2026-12-25T13:42:46
- 样本量：100（正常 25、异常 75），仅来自官方 test，种子 20261225。
- 场景覆盖：GT05 正常 25 张、GT06 局部异常 24 张、GT07 微小异常 41 张、大面积异常 10 张。
- 微小异常定义：官方 Mask 面积占比 ≤ 0.003；局部异常：≤ 0.05；其余为大面积异常。分层只使用 GT，不使用模型预测。
- 每条异常样本保留官方像素 Mask，用于 Pixel AUROC/AUPRO/IoU 定位评测。
- review_status=pending_human_review；人工至少抽检 20 条（20%），并在 `golden_test_set/review/D02_human_review.csv` 填写图像标签与 Mask 一致性结论；签字完成前不得声称 Golden 已全部人工核验。
