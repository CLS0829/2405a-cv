# 工单03-3 视觉与音频多模态融合质量判定 — 设计与接口

- 分支：`feature/03-3-fusion`（从 `feature/03-1-vision` @ `49139ac` 切出，复用工单02 同一仓库）
- 规则版本：`fusion_rules.v1.0`；关联 Schema：`inspection_pair.v1.0`
- 更新日期：2026-12-28

> 诚信前提：截至本版本，`datasets/D04_MIMII_Pump`、`D05_MIMII_DUE` 仍为空骨架，
> 也不存在 D03 铸件图像与 D04 音频的同产品/同批次同步采集配对。因此本模块交付的是
> **可运行、可测试、可追溯的关联契约、融合规则、决策基线、特征模型骨架与网页**，
> 所有内置演示均为显式 `synthetic` 构造，**不代表真实多模态融合准确率/增益**；
> 未做随机拼接 D03×D04 冒充真实配对，也未编造融合指标。

---

## 1. 统一关联 ID 与配对类型

`src/fusion/schema.py`

| 字段 | 含义 |
|---|---|
| `inspection_id` | 一次质检事件唯一 ID（必填） |
| `product_id` / `batch_id` | 产品/批次 ID；跨产品证据禁止融合（M08） |
| `timestamp` | 采集/检测时间 |
| `pairing_type` | `real`（真实关联）或 `synthetic`（人工/模拟构造） |
| `correlation_evidence` | `real` 配对必填：同批次、同一采集工位、时间窗等可核查依据 |
| `visual_result_id` / `measurement_result_id` / `audio_result_id` | 各模态结果 ID，可回溯原始模型输出 |

每个模态用 `ModalityResult` 表达：

- `status`：`OK / NG / UNKNOWN`；
- `source_id`、`model_version`：来源结果与模型版本；
- `confidence`：判定置信度 `[0,1]`；
- `anomaly_score`：异常分数（音频重构误差/距离等），**与 confidence 不同义、分开存放**；
- `available=False` 或 `status=UNKNOWN`：显式表达缺失/不可判定（M07），不允许静默忽略；
- `evidence`：保留原始结构化结果（缺陷框、测量项、音频分数等），不只存最终 OK/NG。

`InspectionLink` + 三个 `ModalityResult` 组成 `FusionRequest`；输出为 `FusionResponse`，
包含 `quality_status ∈ OK/NG/REVIEW`、各模态状态、`conflict_detected`、
`conflict_reasons`、`review_reasons`、`decision_path`、`fusion_confidence`、
`evidence_sources` 与回显的 `modalities` 原始结果。

### 配对清单隔离

`src/fusion/association.py::partition_links` 把关联记录分为三桶：

- `real`：关联证据齐全且至少两个模态结果；
- `synthetic`：模拟配对，带隔离原因，不计入真实效果；
- `incomplete`：缺关联证据或可关联结果少于 2 个，进入未配对隔离，不参与真实融合验收。

---

## 2. 规则融合（主判定，可解释）

`src/fusion/rules.py::fuse`。规则按优先级执行，每一步都写入 `decision_path`：

| 编号 | 规则 | 结论 |
|---|---|---|
| R01 | inspection/product/result ID 与 real 关联证据校验通过 | 继续 |
| R02 | 视觉高置信 NG 且带检测/分类证据 | 硬 NG 候选 |
| R03 | **已真实标定、非仿真来源**的关键尺寸超差 | 确定性 NG |
| R04 | 两个及以上模态一致高置信 NG | NG |
| R05 | 视觉 OK × 音频 NG 的跨模态冲突（M02） | **REVIEW** |
| R06 | 视觉 NG × 音频 OK：保留视觉证据，视觉硬证据优先拦截，冲突留痕（M03） | NG + conflict |
| R07 | 任一可用模态 `confidence < low_conf_threshold`（默认 0.60，M06） | REVIEW 候选 |
| R08 | 完整模态模式下缺音频/视觉/尺寸或 UNKNOWN（M07） | 无硬 NG 时 REVIEW |
| R09 | 尺寸判超差但未标定或来源为 synthetic | REVIEW（需计量确认，不自动定真实超差罪） |
| R10 | 所有适用模态高置信正常、无冲突无缺失（M04） | OK |
| R11 | 信息不足的兜底 | REVIEW |
| R12 | `require_all_modalities=False` 单模态降级模式 | 缺失仅标注，不强制复核 |

其他约定：

- **M05** 双异常一致 → NG；**M10** 同输入重复融合结果完全确定一致（无随机数）。
- **M08** 任一模态 `evidence.product_id` 与主 `product_id` 不一致，抛
  `ProductMismatchError`，API 返回 **409**，不产出融合结论，调用方应转异常队列。
- **M09** `synthetic` 输入在响应中 `synthetic=true`，并在 `message` 明确
  “仅用于流程演示，不计入真实多模态效果”。
- `fusion_confidence` 取所有可用模态置信度的**最小值（保守短板）**，它是规则聚合的
  门控量，**不是校准后的模型概率**。
- 音频异常阈值不在本模块臆造：音频 NG 只能来自上游真实模型；`anomaly_score` 仅留痕。
- 0.60 低置信阈值是初始值，需在拿到验证集后校准并记录，不得用测试集调参。

---

## 3. 决策级加权融合基线（对照）

`src/fusion/decision.py::weighted_decision`

- 初始权重 `visual=0.40 / measurement=0.30 / audio=0.30`；
- `ng_score = NG加权强度 / (NG+OK加权强度)`，阈值 0.5；
- 未标定/仿真测量与无置信度模态不参与投票，无有效票时返回 `UNKNOWN`。

它只作为**可复现对照**：纯加权会把“视觉高置信 OK + 音频高置信 NG”这类语义冲突
压成一个分数（测试中该样例 `ng_score≈0.284` 仍可能给 OK），无法表达“转人工”。
因此安全判定以 `rules.fuse` 为准；权重需真实配对验证集搜索，当前不宣称最优。

---

## 4. 特征级融合网络骨架（可训练/可推理，未训练）

`src/fusion/feature_model.py::ConcatFusionNet`

- 视觉/音频/尺寸 embedding 各自线性投影到同一维度，与 3 个“模态有效 mask”位拼接，
  经 MLP 输出 OK/NG 两类 logits；
- 缺失模态传 `None` 或 `mask=0` 时特征置零并由 mask 位告知网络“缺失”，
  不把缺失误当成数值 0；
- 提供真实的 `train_step`（CrossEntropy + 反向 + 梯度裁剪 + 参数更新）、
  `predict_proba`、`save_weights/load_weights`（含维度与结构超参）。

**该网络随机初始化、未用任何真实配对训练，`predict_proba` 输出无诊断含义，
不得作为预测结果或准确率引用。** 真实训练需等配对数据并划分 train/val/test。

---

## 5. HTTP 接口

`src/api/main.py`

### `GET /api/v1/fusion/rules`
返回规则版本、模态、综合状态枚举、默认低置信阈值、配对类型。

### `POST /api/v1/fusion/inspect`
请求体为 `FusionRequest`（结构见 `schema.py` / 网页 JSON 编辑器）。

- 成功 `200`：返回 `FusionResponse`；
- 产品不一致 `409`：`detail.code = PRODUCT_MISMATCH`（M08）；
- 真实配对缺关联证据 / 结果 ID 不一致 `422`：`INVALID_PAIRING`；
- 其他融合输入错误 `400`；请求体结构不合法由 FastAPI 返回 `422`。

启动：

```powershell
cd C:\Users\caolisheng\Desktop\工单\工单02
$env:PYTHONPATH="."
D:\Miniconda3\envs\yolo\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

网页：`http://127.0.0.1:8000/fusion.html`（侧边栏“多模态融合”）。
左侧一键填充 M01–M10/尺寸场景，中间可改 JSON 重放，右侧展示综合状态、
冲突与复核原因、编号决策路径、证据来源表与完整响应；“连续调用2次”验证 M10 稳定性。
支持 `?scene=M02` 深链自动执行。

---

## 6. M01–M10 覆盖矩阵

| 编号 | 场景 | 期望 | 测试 |
|---|---|---|---|
| M01 | 真实配对关联、来源可追溯 | 透传 ID 与证据来源 | `test_m01_real_pairing_linked_and_traceable` |
| M02 | 视觉正常 + 音频异常 | REVIEW + conflict | `test_m02_visual_ok_audio_ng_conflict_review` |
| M03 | 视觉异常 + 音频正常 | NG，保留视觉证据 | `test_m03_visual_ng_audio_ok_ng_with_evidence` |
| M04 | 三模态一致正常 | OK | `test_m04_all_normal_ok` |
| M05 | 双模态异常 | NG | `test_m05_both_ng` |
| M06 | 视觉低置信 | REVIEW | `test_m06_low_confidence_review` |
| M07 | 缺音频 / 单模态降级 | 完整模式 REVIEW；降级模式留痕可出结论 | `test_m07_missing_audio_review_then_degraded_mode` |
| M08 | product_id 不一致 | 抛错 / HTTP 409 | `test_m08_product_mismatch_rejected`、`test_product_mismatch_409` |
| M09 | synthetic 配对 | 显式标记且与 real 清单隔离 | `test_m09_synthetic_marked_and_partitioned`、`test_synthetic_marked` |
| M10 | 同输入重复 | 结果完全一致 | `test_m10_deterministic` |

另含：已标定尺寸超差硬 NG、未标定尺寸异常转 REVIEW、real 缺证据拒绝、
结果 ID 不一致拒绝，以及加权基线 5 条、特征网络 4 条。

---

## 7. 复现命令

```powershell
cd C:\Users\caolisheng\Desktop\工单\工单02
$env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"
D:\Miniconda3\envs\yolo\python.exe -m pytest tests/test_fusion_rules.py tests/test_fusion_api.py tests/test_fusion_advanced.py -v
```

## 8. 待真实数据/人工完成（不得提前宣称）

1. D04/D05 音频到位后接入真实音频模型，`audio.status/anomaly_score/confidence`
   才能来自真实预测；当前音频模型版本字段仅为占位标识。
2. 建立 D03×D04 **真实配对清单**（同产品/批次/采集事件），用 `partition_links`
   隔离 synthetic 与未配对数据；在真实配对测试集上评估规则/加权/特征融合的
   混淆矩阵、冲突复核命中率与增益，禁止用随机拼接样本报告真实指标。
3. 用验证集校准低置信阈值、融合权重与特征网络；特征网络需真实训练后才可推理出结论。
4. 融合判定落库/对接工单03-4 诊断 Agent（当前响应已可直接作为其 `fusion_result` 输入）。
5. 人工 Code Review 签字、AI 使用记录与提交过程材料按课程要求补齐（AI 不代签）。
