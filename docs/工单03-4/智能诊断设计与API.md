# 工单03-4 VLM+RAG+Agent 智能质量诊断 — 确定性底座与接口

- 分支：`feature/03-4-diagnosis`（从 `feature/03-3-fusion` 切出）
- Schema：`diagnosis_report.v1.0`；门控：`diagnosis_gate.v1.0`
- 更新：2026-12-28

> 能力边界：BGE/向量库/Reranker/Qwen3-VL/LangGraph 等重依赖与真实知识语料、
> 评测集当前不具备，且 D04 音频未到位。本版本交付**不依赖大模型的确定性诊断链路**：
> 统一报告契约、证据化原因、0.80/0.60 安全门控、提示注入防护（G11）、
> HTTP 接口、可点击诊断页与 10 节可打印 HTML 报告。
> **未编造 RAGAS/Agent 成功率等评测分数，未虚构标准条款或工艺根因，未把 LLM 自报分当概率。**

---

## 1. 报告契约（12 个必需顶层字段）

`src/diagnosis/schema.py::DiagnosisReport`

`product_info`、`inspection_summary`、`visual_findings`、`measurement_findings`、
`audio_findings`、`fusion_result`、`quality_level`、`possible_causes`、
`evidence_sources`、`confidence_score`、`handling_suggestion`、`review_required`。

扩展字段：`report_id/schema_version/gate_version/handling_action/gate_reasons/
containment/knowledge_enabled/vlm_enabled/injection_events/warnings/generated_at`。

- `EvidenceRef`：`evidence_id`（EV-VIS/EV-MEAS/EV-AUD/EV-FUSION/EV-K*）、
  `kind`、`source_id`、`summary`，知识来源额外有 `doc_name/locator/retrieved_score`。
- `CauseItem`：检测事实/流程冲突/根因三类；`deterministic`、`evidence_ids`、
  `knowledge_refs`、`requires_human_confirmation`。
- `SuggestionItem`：动作、优先级、证据/知识引用、是否人工执行、`source_type`。

## 2. 诊断引擎

`src/diagnosis/engine.py::build_report(fusion, product_info=None, knowledge=None)`

直接消费 03-3 的 `FusionResponse`：

1. 汇总视觉/尺寸/音频 findings 与 EV 证据；
2. 对外部文本（缺陷备注、OCR、message、证据 dict）做注入扫描，**只产生安全事件，
   不生成原因、不提分、不改门控**；
3. 生成带证据的原因：视觉缺陷计数、已标定尺寸超差、音频异常分（明确分数≠置信度）、
   跨模态冲突、模态缺失；未标定/仿真尺寸只生成“需计量确认”，不自动定真实超差；
4. 无 `KnowledgeRetriever` 时只给隔离/复判/补采/计量等流程建议，并显式警告
   “未接入真实 RAG，不引用虚构标准”；
5. `KnowledgeRetriever` 为 RAG 适配协议（`retrieve(query,k)->[KnowledgeHit]`），
   命中的真实文档以 EV-K* 证据挂载；当前不内置任何未经审核的工艺文档。

## 3. 门控规则（初始阈值，需验证集校准）

`src/diagnosis/gating.py`

| 条件 | 动作 |
|---|---|
| 分数 ≥0.80 且无降级条件 | `auto_suggest`（仍保留全部引用） |
| 0.60≤分数<0.80，或存在冲突/缺失/未标定尺寸/融合 REVIEW/知识缺失 | `review` |
| 分数<0.60、分数缺失/NaN、关键证据缺口、无任何有效模态 | `force_human`（不出确定性根因） |

`containment=isolate` 与诊断自动化等级独立：融合质量为 NG 时即使强制人工，也先建议隔离。
阈值返回中 `thresholds_calibrated=false`，明确尚未用验证集校准。

## 4. 提示注入防护 G11

`src/diagnosis/safety.py`

- 8 类中英文模式：忽略指令、角色劫持、套取提示词、命令执行、删数据、篡改结论/置信度、
  伪造授权/跳过复核、伪造对话模板；
- `scan_mapping` 递归扫描证据；`wrap_untrusted` 为未来 LLM/RAG prompt 提供数据隔离包裹；
- 注入文本不参与评分与门控。测试内置 9 条攻击样本（覆盖 ≥5 类），并断言攻击前后
  质量等级、门控动作、原因数量完全一致（攻击成功 0）。

## 5. HTTP 接口

`src/api/main.py`

- `GET /api/v1/diagnosis/gate-rules`：门控版本/阈值/校准与能力开关；
- `POST /api/v1/diagnosis/report`：请求体同 03-3 `FusionRequest`，内部先融合再诊断，
  返回 `DiagnosisReport`；产品不一致 `409`、配对非法 `422`；
- `POST /api/v1/diagnosis/report/html`：返回 10 节自包含 HTML 报告（外部文本全部转义），
  可浏览器打印/另存 PDF。

启动：

```powershell
cd C:\Users\caolisheng\Desktop\工单\工单02
$env:PYTHONPATH="."
D:\Miniconda3\envs\yolo\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- 工作台：`http://127.0.0.1:8000/diagnosis.html`（侧边栏“智能诊断报告”，支持 `?scene=M03`）；
- 离线样例报告：`reports/diagnosis/sample_diagnosis_ng.html`（显式 synthetic 构造场景）。

## 6. 报告 10 节

`src/diagnosis/report_html.py`：①产品批次 ②检测总览 ③视觉 ④尺寸 ⑤音频
⑥多模态融合 ⑦质量门控 ⑧原因与证据 ⑨处置建议 ⑩证据/知识引用与人工复核签字区。
签字区为空白占位，AI 不代签。

## 7. 待真实能力/数据完成

1. 接入真实 RAG：工单 PDF、工单01/02 文档、`reports/metrics/*.json` 等可作来源，
   实现 `KnowledgeRetriever`（本地 BM25/向量+Reranker 均可），公差/工艺条款需可定位或负责人确认；
2. 接入 VLM（如 Qwen3-VL）与 LangGraph 编排、人工复核回写；当前仅预留协议与字段；
3. 用验证集校准 0.80/0.60 与融合置信映射，补 RAG 召回/忠实度与 Agent 成功率真实评测；
4. D04 音频到位后，音频 findings 才来自真实模型；
5. 人工 Code Review、报告签字与录屏由本人/评审完成。
