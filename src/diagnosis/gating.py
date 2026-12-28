"""工单03-4 任务3：诊断置信门控与强制人工规则。

初始阈值（工单03-4 建议值，**必须用验证集校准后才能作为正式验收阈值**）：
- score >= 0.80 且无强制人工条件：可自动给出建议，但必须保留证据/知识引用；
- 0.60 <= score < 0.80：转人工复核；
- score < 0.60 或无法计算（None）：强制人工，不输出确定性根因结论。

另外，无论分数高低，以下情况强制降级到 REVIEW/FORCE_HUMAN：
- 模态冲突（如视觉正常但音频异常）；
- 关键模态缺失/UNKNOWN；
- 尺寸超差但未完成真实标定（不能自动定真实超差罪）；
- 关键证据缺口（没有任何有效模态，或结论既无检测证据也无知识来源）；
- 提示注入事件不改变质量判定，只产生安全告警并要求人工关注（见 safety.py）。

注意：``score`` 不能是大模型“自报置信度”。它应由规则聚合/校准后的融合置信度
或验证集校准过的置信度映射得到；当前无校准时可能为 None，此时按强制人工处理。
"""
from __future__ import annotations

from typing import List, Optional

from .schema import (
    ACTION_AUTO, ACTION_REVIEW, ACTION_FORCE_HUMAN,
    QUALITY_REVIEW, QUALITY_NG,
)

AUTO_THRESHOLD = 0.80
REVIEW_THRESHOLD = 0.60

# 严重到“强制人工且不出确定性结论”的原因代码。
_FORCE_CODES = {
    "SCORE_LOW", "SCORE_MISSING", "CRITICAL_EVIDENCE_GAP", "NO_VALID_MODALITY",
}
# 即使分数高也不能自动放行的原因代码（至少转人工复核）。
REVIEW_CODES = {
    "MODALITY_CONFLICT",
    "MODALITY_MISSING",
    "UNCALIBRATED_DIMENSION_NG",
    "FUSION_REVIEW",
    "KNOWLEDGE_UNAVAILABLE",
}


def confidence_action(score: Optional[float]) -> str:
    """仅按分数映射自动化等级；None 视为无法评估 -> 强制人工。"""
    if score is None:
        return ACTION_FORCE_HUMAN
    try:
        s = float(score)
    except (TypeError, ValueError):
        return ACTION_FORCE_HUMAN
    if s != s or s in (float("inf"), float("-inf")):  # NaN/Inf
        return ACTION_FORCE_HUMAN
    if s >= AUTO_THRESHOLD:
        return ACTION_AUTO
    if s >= REVIEW_THRESHOLD:
        return ACTION_REVIEW
    return ACTION_FORCE_HUMAN


def evaluate_handling(
    score: Optional[float],
    *,
    quality_status: Optional[str] = None,
    conflict_detected: bool = False,
    missing_modalities: Optional[List[str]] = None,
    uncalibrated_dimension_ng: bool = False,
    critical_evidence_gap: bool = False,
    no_valid_modality: bool = False,
    knowledge_unavailable_for_root_cause: bool = False,
) -> dict:
    """综合分数与安全规则给出处置等级、原因列表与拦截建议。

    返回：
        {
          "action": auto_suggest|review|force_human,
          "reasons": [可读原因...],
          "codes": [机器可读代码...],
          "review_required": bool,
          "containment": "isolate"|None,
        }

    ``containment`` 与诊断自动化等级独立：若融合质量状态为 NG（存在硬异常证据），
    即使需要人工复核，也建议先隔离，避免问题件流出。
    """
    codes: List[str] = []
    reasons: List[str] = []

    base_action = confidence_action(score)

    if score is None:
        codes.append("SCORE_MISSING")
        reasons.append("缺少经校准的综合置信分数，按强制人工处理，不输出确定性根因。")
    elif base_action == ACTION_FORCE_HUMAN:
        codes.append("SCORE_LOW")
        reasons.append(f"综合置信度 {score:.2f} 低于复核线 {REVIEW_THRESHOLD:.2f}，强制人工。")
    elif base_action == ACTION_REVIEW:
        codes.append("SCORE_REVIEW_BAND")
        reasons.append(
            f"综合置信度 {score:.2f} 位于 {REVIEW_THRESHOLD:.2f}~{AUTO_THRESHOLD:.2f}，转人工复核。"
        )

    if conflict_detected:
        codes.append("MODALITY_CONFLICT")
        reasons.append("存在跨模态结论冲突（如视觉正常但音频异常），需人工/复采确认。")

    if missing_modalities:
        codes.append("MODALITY_MISSING")
        reasons.append("关键模态缺失或不可判定：" + "、".join(missing_modalities) + "，不能按全检合格放行。")

    if uncalibrated_dimension_ng:
        codes.append("UNCALIBRATED_DIMENSION_NG")
        reasons.append("尺寸异常但测量未完成真实标定/来源为仿真，需计量确认后才能作为真实超差结论。")

    if quality_status == QUALITY_REVIEW:
        codes.append("FUSION_REVIEW")
        reasons.append("融合层已给出 REVIEW 待复核结论，诊断层不得自动改判为合格。")

    if knowledge_unavailable_for_root_cause:
        codes.append("KNOWLEDGE_UNAVAILABLE")
        reasons.append("根因/工艺建议缺少真实 RAG 知识来源，仅能给通用流程建议或转人工确认。")

    if critical_evidence_gap:
        codes.append("CRITICAL_EVIDENCE_GAP")
        reasons.append("关键诊断结论缺少检测证据或知识来源，禁止生成确定性原因。")

    if no_valid_modality:
        codes.append("NO_VALID_MODALITY")
        reasons.append("没有任何有效模态结果，无法形成数据支撑的诊断，强制人工/重新采集。")

    # 汇总最终等级：
    # 1) 严重缺口或低分/无分 -> FORCE_HUMAN；
    # 2) 否则只要存在复核级条件，或分数本身在复核带 -> REVIEW；
    # 3) 其余（高分且无任何降级条件）才允许 AUTO_SUGGEST。
    force = (
        base_action == ACTION_FORCE_HUMAN
        or critical_evidence_gap
        or no_valid_modality
    )
    review_only_codes = any(c in REVIEW_CODES for c in codes)

    if force:
        action = ACTION_FORCE_HUMAN
    elif base_action == ACTION_REVIEW or review_only_codes:
        action = ACTION_REVIEW
    else:
        action = ACTION_AUTO

    # 高分也不能抵消严重缺口（上面 force 已处理）；补一条说明避免误读。
    if action != ACTION_AUTO and base_action == ACTION_AUTO and not force:
        reasons.append("虽然置信度达到自动建议线，但存在需人工确认的规则条件，降级为复核。")

    containment = "isolate" if quality_status == QUALITY_NG else None

    return {
        "action": action,
        "reasons": reasons,
        "codes": codes,
        "review_required": action != ACTION_AUTO,
        "containment": containment,
        "thresholds": {
            "auto": AUTO_THRESHOLD,
            "review": REVIEW_THRESHOLD,
            "calibrated": False,  # 初始阈值，尚未用验证集校准
        },
    }
