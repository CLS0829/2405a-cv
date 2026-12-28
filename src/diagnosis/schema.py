"""工单03-4 诊断报告统一 Schema。

工单03-4 要求诊断 JSON 至少包含：
product_info / inspection_summary / visual_findings / measurement_findings /
audio_findings / fusion_result / quality_level / possible_causes /
evidence_sources / confidence_score / handling_suggestion / review_required。

设计纪律：
- possible_causes 中每条要么有 evidence_ids（检测证据），要么有 knowledge_refs（真实
  RAG 来源）；都没有的“根因猜测”不允许作为确定性结论输出（由 causes 生成器过滤）。
- confidence_score 是规则聚合/校准后的门控分数，**不是大模型自报概率**；无法计算时
  为 null，门控按强制人工处理。
- 本 Schema 只定义结构，不代表已经接入 VLM/RAG；knowledge_refs 为空即表示无知识来源。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "diagnosis_report.v1.0"
GATE_VERSION = "diagnosis_gate.v1.0"

# 处置自动化等级。
ACTION_AUTO = "auto_suggest"      # >=0.80 且无强制人工条件：可自动给建议（仍保留引用）
ACTION_REVIEW = "review"          # 0.60~0.80 或存在需关注条件：人工复核
ACTION_FORCE_HUMAN = "force_human"  # <0.60/无分数/严重证据缺口：强制人工，不出确定性结论

QUALITY_OK = "OK"
QUALITY_NG = "NG"
QUALITY_REVIEW = "REVIEW"


class EvidenceRef(BaseModel):
    """一条可回溯证据：某个模态的某次真实结果，或某个真实知识来源片段。"""

    evidence_id: str
    kind: str = Field(..., description="detection/measurement/audio/fusion/rule/knowledge")
    modality: Optional[str] = None
    source_id: Optional[str] = None
    summary: str = ""
    # 指向系统内可查看的产物（API/报告/图片相对路径），不内联大体积 base64。
    detail_ref: Optional[str] = None
    # 知识来源定位：文档名/章节/页码/片段；检测证据为 None。
    doc_name: Optional[str] = None
    locator: Optional[str] = None
    retrieved_score: Optional[float] = None


class CauseItem(BaseModel):
    """可能原因/发现。deterministic=True 表示由确定性规则从检测证据直接得到。"""

    cause: str
    cause_type: str = Field("finding", description="finding(检测事实)/root_cause(根因)/process(流程冲突)")
    deterministic: bool = False
    confidence: Optional[float] = None
    evidence_ids: List[str] = Field(default_factory=list)
    knowledge_refs: List[str] = Field(default_factory=list)
    # 无证据/无知识来源时为 True：只能作为待人工确认的假设，不得当结论。
    requires_human_confirmation: bool = False
    message: Optional[str] = None


class SuggestionItem(BaseModel):
    """处置建议。通用流程建议与有知识出处的工艺建议分开标注。"""

    action: str
    priority: str = Field("normal", description="low/normal/high/urgent")
    evidence_ids: List[str] = Field(default_factory=list)
    knowledge_refs: List[str] = Field(default_factory=list)
    requires_human: bool = True
    source_type: str = Field("rule", description="rule/knowledge/human")
    note: Optional[str] = None


class DiagnosisReport(BaseModel):
    # ---- 工单要求的 12 个顶层字段 ----
    product_info: Dict[str, Any] = Field(default_factory=dict)
    inspection_summary: str = ""
    visual_findings: List[Dict[str, Any]] = Field(default_factory=list)
    measurement_findings: List[Dict[str, Any]] = Field(default_factory=list)
    audio_findings: List[Dict[str, Any]] = Field(default_factory=list)
    fusion_result: Optional[Dict[str, Any]] = None
    quality_level: str = QUALITY_REVIEW
    possible_causes: List[CauseItem] = Field(default_factory=list)
    evidence_sources: List[EvidenceRef] = Field(default_factory=list)
    confidence_score: Optional[float] = None
    handling_suggestion: List[SuggestionItem] = Field(default_factory=list)
    review_required: bool = True

    # ---- 版本/门控/安全等扩展字段（不破坏核心契约） ----
    report_id: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    gate_version: str = GATE_VERSION
    handling_action: str = ACTION_REVIEW
    gate_reasons: List[str] = Field(default_factory=list)
    containment: Optional[str] = Field(
        None, description="安全拦截动作，如 isolate（隔离）；与诊断自动化等级相互独立"
    )
    knowledge_enabled: bool = False
    vlm_enabled: bool = False
    injection_events: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    generated_at: Optional[str] = None
