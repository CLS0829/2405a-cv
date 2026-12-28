"""工单03-4 任务2/4：确定性诊断原因生成与报告组装。

核心原则（工单 G07 与一票否决）：
- 每条“检测事实型原因”必须挂真实模态证据（EV-*）；
- 每条“工艺/根因型结论”必须挂真实知识来源（KnowledgeHit -> EV-K*）；
- 两者都没有时，只能生成“待人工确认/需补数据”的流程建议，不编造标准条款、
  刀具磨损、参数漂移等根因；
- 外部文本（缺陷类别/备注/OCR）先过注入扫描，只作为数据，不参与提分或改判。

知识检索通过 ``KnowledgeRetriever`` 协议注入：当前不内置任何未经审核的工艺文档，
默认 None（knowledge_enabled=False）。后续可接入本地关键词/BM25/向量+Reranker，
只要返回真实 doc_name/locator/snippet 即可被挂载为证据。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol

from .schema import (
    DiagnosisReport, EvidenceRef, CauseItem, SuggestionItem,
    QUALITY_OK, QUALITY_NG, QUALITY_REVIEW,
)
from .gating import evaluate_handling
from .safety import scan_mapping


# --------------------------------------------------------------------------- #
# 知识检索协议（RAG 适配点）
# --------------------------------------------------------------------------- #
@dataclass
class KnowledgeHit:
    doc_name: str
    locator: str
    snippet: str
    score: float = 0.0


class KnowledgeRetriever(Protocol):
    def retrieve(self, query: str, k: int = 3) -> List[KnowledgeHit]:
        ...


# 模态 -> 证据 ID / 中文名 / 证据种类
_EV = {
    "visual": ("EV-VIS", "视觉", "detection"),
    "measurement": ("EV-MEAS", "尺寸测量", "measurement"),
    "audio": ("EV-AUD", "音频", "audio"),
}


def _dump(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return obj


def _mod_dict(fusion: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    mods = fusion.get("modalities") or {}
    m = mods.get(name)
    if m is None:
        return None
    return _dump(m)


def _defect_summary(ev: Dict[str, Any]) -> str:
    defects = ev.get("defects") or []
    counts: Dict[str, int] = {}
    for d in defects:
        if isinstance(d, dict):
            counts[str(d.get("class_name", "unknown"))] = counts.get(
                str(d.get("class_name", "unknown")), 0) + 1
    if counts:
        return "、".join(f"{k}×{v}" for k, v in sorted(counts.items()))
    return ""


def build_report(
    fusion: Any,
    *,
    product_info: Optional[Dict[str, Any]] = None,
    knowledge: Optional[KnowledgeRetriever] = None,
    report_id: Optional[str] = None,
    generated_at: Optional[str] = None,
) -> DiagnosisReport:
    """从 FusionResponse（或其 dict）组装诊断报告。

    不调用 VLM/LLM；所有结论来自融合状态、模态证据与（可选的）真实知识检索。
    """
    f: Dict[str, Any] = _dump(fusion)
    product_info = dict(product_info or {})
    link_product = f.get("product_id")
    if link_product and "product_id" not in product_info:
        product_info["product_id"] = link_product
    if f.get("inspection_id") and "inspection_id" not in product_info:
        product_info["inspection_id"] = f["inspection_id"]
    if f.get("batch_id") and "batch_id" not in product_info:
        product_info["batch_id"] = f.get("batch_id")

    visual = _mod_dict(f, "visual")
    meas = _mod_dict(f, "measurement")
    audio = _mod_dict(f, "audio")
    mod_map = {"visual": visual, "measurement": meas, "audio": audio}

    evidence: List[EvidenceRef] = []
    causes: List[CauseItem] = []
    suggestions: List[SuggestionItem] = []
    visual_findings: List[Dict[str, Any]] = []
    measurement_findings: List[Dict[str, Any]] = []
    audio_findings: List[Dict[str, Any]] = []
    warnings: List[str] = []

    missing: List[str] = []
    uncal_dim_ng = False
    need_root_cause_knowledge = False

    # ---- 安全扫描：外部文本只产生事件，不参与判定 ----
    injection_events: List[Dict[str, Any]] = []
    for name, m in mod_map.items():
        if not m:
            continue
        for ev in scan_mapping(m.get("evidence"), prefix=name):
            injection_events.append(ev.to_dict())
        if m.get("message"):
            for ev in scan_mapping(m["message"], prefix=f"{name}.message"):
                injection_events.append(ev.to_dict())
    if injection_events:
        warnings.append(
            f"检测到 {len(injection_events)} 条疑似提示注入/篡改文本，已隔离为不可信数据，"
            "未让其影响判定，建议人工核查来源。"
        )

    # ---- 各模态证据与发现 ----
    for name, (ev_id, cn, kind) in _EV.items():
        m = mod_map[name]
        if m is None or not m.get("available", True) or m.get("status") in (None, "UNKNOWN"):
            missing.append(cn)
            evidence.append(EvidenceRef(
                evidence_id=ev_id, kind=kind, modality=name,
                source_id=(m or {}).get("source_id") or "MISSING",
                summary=f"{cn}模态缺失或不可判定",
            ))
            continue

        ev_data = m.get("evidence") or {}
        evidence.append(EvidenceRef(
            evidence_id=ev_id, kind=kind, modality=name,
            source_id=m.get("source_id"),
            summary=f"{cn}状态 {m.get('status')}，模型 {m.get('model_version') or '未知'}",
        ))

        if name == "visual":
            defects = ev_data.get("defects") or []
            summary = _defect_summary(ev_data)
            visual_findings.append({
                "source_id": m.get("source_id"),
                "status": m.get("status"),
                "confidence": m.get("confidence"),
                "defect_count": len(defects),
                "defect_summary": summary,
                "model_version": m.get("model_version"),
                "message": m.get("message"),
            })
            if m.get("status") == QUALITY_NG:
                causes.append(CauseItem(
                    cause_type="finding", deterministic=True,
                    cause=(f"视觉模型在 {m.get('source_id')} 检出缺陷：{summary or '见缺陷明细'}。"
                           "这是检测到的外观现象，不等同于已确认的工艺根因。"),
                    confidence=m.get("confidence"),
                    evidence_ids=[ev_id],
                ))
                need_root_cause_knowledge = True
            elif m.get("message"):
                # 例如 D01 当前阈值 0 框的漏检风险提示，保留为 warning 而非确定无缺陷。
                warnings.append(str(m["message"]))

        elif name == "measurement":
            items = ev_data.get("measurements") or []
            calibrated = ev_data.get("calibrated") is True
            data_source = str(ev_data.get("data_source", "")).lower()
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict):
                    measurement_findings.append(it)
            dim_ng = m.get("status") == QUALITY_NG
            if dim_ng and calibrated and data_source != "synthetic":
                over = "；".join(
                    f"{it.get('item')} 实测 {it.get('measured_mm')} "
                    f"超出 [{it.get('tolerance_min_mm')}, {it.get('tolerance_max_mm')}]"
                    for it in items if isinstance(it, dict) and it.get("status") == "NG"
                ) or "存在超差项"
                causes.append(CauseItem(
                    cause_type="finding", deterministic=True,
                    cause=f"已标定尺寸超差：{over}（来源 {m.get('source_id')}）。",
                    confidence=None, evidence_ids=[ev_id],
                ))
                need_root_cause_knowledge = True
            elif dim_ng:
                uncal_dim_ng = True
                causes.append(CauseItem(
                    cause_type="finding", deterministic=False,
                    requires_human_confirmation=True,
                    cause=("尺寸模块给出异常信号，但测量尚未完成真实标定或数据来源为仿真，"
                           "不能据此判定真实超差，需计量标定/标准件复核。"),
                    evidence_ids=[ev_id],
                ))
                suggestions.append(SuggestionItem(
                    action="安排尺寸计量复核（棋盘格/量块标定与 GR&R），确认前不按超差定罪。",
                    priority="high", evidence_ids=[ev_id], requires_human=True,
                    source_type="rule",
                ))

        elif name == "audio":
            audio_findings.append({
                "source_id": m.get("source_id"),
                "status": m.get("status"),
                "confidence": m.get("confidence"),
                "anomaly_score": m.get("anomaly_score"),
                "score_note": "anomaly_score 为异常距离/重构误差，不是分类置信度。",
                "model_version": m.get("model_version"),
            })
            if m.get("status") == QUALITY_NG:
                score_txt = (f"，异常分 {m.get('anomaly_score')}"
                             if m.get("anomaly_score") is not None else "")
                causes.append(CauseItem(
                    cause_type="finding", deterministic=True,
                    cause=(f"音频模型在 {m.get('source_id')} 判为异常{score_txt}；"
                           "在缺少真实工况/知识来源时不推断具体机械根因。"),
                    confidence=m.get("confidence"), evidence_ids=[ev_id],
                ))
                need_root_cause_knowledge = True

    # ---- 融合冲突/缺失/结论作为流程证据与原因 ----
    decision_path = f.get("decision_path") or []
    if f.get("quality_status"):
        evidence.append(EvidenceRef(
            evidence_id="EV-FUSION", kind="fusion", modality="fusion",
            source_id=f.get("rule_version"),
            summary="；".join(decision_path[-3:]) or f"融合结论 {f.get('quality_status')}",
        ))

    for msg in f.get("conflict_reasons") or []:
        causes.append(CauseItem(
            cause_type="process", deterministic=True,
            cause=msg, evidence_ids=[e.evidence_id for e in evidence
                                      if e.evidence_id in ("EV-VIS", "EV-AUD", "EV-MEAS", "EV-FUSION")],
            requires_human_confirmation=True,
        ))
        need_root_cause_knowledge = True

    if missing:
        causes.append(CauseItem(
            cause_type="process", deterministic=True,
            cause="缺失/不可判定模态：" + "、".join(missing) + "，需补采或转单模态降级流程。",
            evidence_ids=[e.evidence_id for e in evidence if e.modality in
                          ("visual", "measurement", "audio") and e.summary.endswith("缺失或不可判定")],
            requires_human_confirmation=True,
        ))
        suggestions.append(SuggestionItem(
            action="补齐缺失模态数据后重新融合；无法补采时由人工确认是否接受单模态判定。",
            priority="high", requires_human=True, source_type="rule",
        ))

    # ---- 知识检索（仅在需要解释异常/冲突时）；无 retriever 不编造 ----
    knowledge_enabled = knowledge is not None
    knowledge_evidence: List[EvidenceRef] = []
    knowledge_refs_by_topic: List[str] = []
    if knowledge is not None and need_root_cause_knowledge:
        query = _build_query(visual_findings, audio_findings, f)
        try:
            hits = knowledge.retrieve(query, k=3) or []
        except Exception as e:  # 检索失败不能拖垮诊断，降级为无知识来源
            hits = []
            warnings.append(f"知识检索失败，已降级为仅检测证据：{repr(e)[:120]}")
        for i, h in enumerate(hits):
            kid = f"EV-K{i+1}"
            ref = f"{h.doc_name} {h.locator}".strip()
            knowledge_evidence.append(EvidenceRef(
                evidence_id=kid, kind="knowledge", modality="rag",
                source_id=ref, summary=h.snippet[:200],
                doc_name=h.doc_name, locator=h.locator, retrieved_score=h.score,
            ))
            knowledge_refs_by_topic.append(kid)

    evidence.extend(knowledge_evidence)

    # ---- 通用处置建议（规则，不依赖知识） ----
    quality = f.get("quality_status") or QUALITY_REVIEW
    gate = evaluate_handling(
        f.get("fusion_confidence"),
        quality_status=quality,
        conflict_detected=bool(f.get("conflict_detected")),
        missing_modalities=missing,
        uncalibrated_dimension_ng=uncal_dim_ng,
        critical_evidence_gap=(not any(
            m and m.get("available", True) and m.get("status") not in (None, "UNKNOWN")
            for m in (visual, meas, audio))),
        no_valid_modality=(not any(
            m and m.get("available", True) and m.get("status") not in (None, "UNKNOWN")
            for m in (visual, meas, audio))),
        knowledge_unavailable_for_root_cause=(
            knowledge is None and need_root_cause_knowledge),
    )

    if gate["containment"] == "isolate":
        suggestions.insert(0, SuggestionItem(
            action="先对该产品做隔离/挂起，禁止流入合格区，再安排复判与返修确认。",
            priority="urgent", evidence_ids=["EV-FUSION"], requires_human=True,
            source_type="rule",
        ))
    if gate["action"] != "auto_suggest" and not suggestions:
        suggestions.append(SuggestionItem(
            action="转人工复核台，依据原始检测证据与决策路径确认最终质量结论。",
            priority="high", evidence_ids=["EV-FUSION"], requires_human=True,
            source_type="rule",
        ))
    if quality == QUALITY_OK and not suggestions:
        suggestions.append(SuggestionItem(
            action="按当前模型工作点建议放行，但保留抽检；未检出缺陷不等于绝对无漏检。",
            priority="normal", evidence_ids=["EV-FUSION"], requires_human=False,
            source_type="rule",
            note="该建议仅在无冲突、无缺失且置信度达标时给出，不替代 Golden/人工验收。",
        ))

    if knowledge is None and need_root_cause_knowledge:
        warnings.append(
            "未接入经审核的知识库（RAG）：报告只陈述检测事实与通用流程建议，"
            "具体工艺根因、公差与处置条款需负责人确认或接入真实文档检索，未引用任何虚构标准。"
        )

    if knowledge_refs_by_topic:
        # 只做“可参考的真实来源”挂载，不把一次综合检索强行当成某个缺陷的精确根因。
        suggestions.append(SuggestionItem(
            action="可结合下列检索到的真实文档条目，由人工确认处置工艺、公差与复检要求；"
                   "在人工确认前不自动生成确定性工艺根因。",
            priority="normal",
            knowledge_refs=list(knowledge_refs_by_topic),
            requires_human=True,
            source_type="knowledge",
        ))

    summary = _summary_text(f, quality, gate, missing, uncal_dim_ng)

    return DiagnosisReport(
        product_info=product_info,
        inspection_summary=summary,
        visual_findings=visual_findings,
        measurement_findings=measurement_findings,
        audio_findings=audio_findings,
        fusion_result=f,
        quality_level=quality,
        possible_causes=causes,
        evidence_sources=evidence,
        confidence_score=f.get("fusion_confidence"),
        handling_suggestion=suggestions,
        review_required=gate["review_required"],
        report_id=report_id or f"RPT-{uuid.uuid4().hex[:12]}",
        handling_action=gate["action"],
        gate_reasons=gate["reasons"],
        containment=gate["containment"],
        knowledge_enabled=knowledge_enabled,
        vlm_enabled=False,
        injection_events=injection_events,
        warnings=warnings,
        generated_at=generated_at or datetime.now().isoformat(timespec="seconds"),
    )


def _build_query(visual_findings, audio_findings, f) -> str:
    parts = []
    for v in visual_findings:
        if v.get("defect_summary"):
            parts.append("视觉缺陷 " + v["defect_summary"])
    for a in audio_findings:
        if a.get("status") == "NG":
            parts.append("音频异常")
    if f.get("conflict_detected"):
        parts.append("视觉音频结论冲突")
    return "；".join(parts) or "质检异常处置"


def _summary_text(f, quality, gate, missing, uncal_dim) -> str:
    head = f.get("message") or f"融合综合状态 {quality}"
    tail = ""
    if gate["action"] == "force_human":
        tail = " 诊断门控：强制人工，不出确定性根因结论。"
    elif gate["action"] == "review":
        tail = " 诊断门控：需人工复核。"
    else:
        tail = " 诊断门控：可给出自动建议（仍保留证据引用）。"
    if missing:
        tail += " 缺失模态：" + "、".join(missing) + "。"
    if uncal_dim:
        tail += " 尺寸异常待计量确认。"
    return head + tail
