"""工单03-4 VLM+RAG+Agent 智能质量诊断 —— 确定性安全底座。

在 BGE/向量库/Reranker/Qwen-VL/LangGraph 等重依赖与真实知识来源尚未就位时，
本包先交付不依赖大模型的部分：

- schema：诊断报告/原因/建议/证据的统一契约（工单要求的 12 个顶层字段）；
- gating：0.80/0.60 置信门控、冲突/缺数据/关键尺寸规则的强制人工策略；
- safety：外部文本提示注入检测与不可信数据隔离（G11）。

生成“可能原因/处置建议”时坚持：每条确定性原因必须挂检测证据，每条知识性结论
必须挂真实 RAG 来源；两者都没有时只能转人工，不编造标准条款或根因。
"""
from .schema import (
    SCHEMA_VERSION, GATE_VERSION,
    ACTION_AUTO, ACTION_REVIEW, ACTION_FORCE_HUMAN,
    EvidenceRef, CauseItem, SuggestionItem, DiagnosisReport,
)
from .gating import evaluate_handling, confidence_action
from .safety import (
    scan_external_text, scan_mapping, wrap_untrusted, InjectionEvent,
)
from .engine import build_report, KnowledgeHit

__all__ = [
    "SCHEMA_VERSION", "GATE_VERSION",
    "ACTION_AUTO", "ACTION_REVIEW", "ACTION_FORCE_HUMAN",
    "EvidenceRef", "CauseItem", "SuggestionItem", "DiagnosisReport",
    "evaluate_handling", "confidence_action",
    "scan_external_text", "scan_mapping", "wrap_untrusted", "InjectionEvent",
    "build_report", "KnowledgeHit",
]
