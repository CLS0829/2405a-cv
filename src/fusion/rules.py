"""工单03-3 任务3/任务4：可解释的确定性规则融合 + 决策融合。

为什么先用规则而不是黑盒加权平均：
- 工单03-3 要求冲突、低置信、缺模态、product_id 不一致都有明确处理，且能解释；
- 当前没有真实配对数据，无法训练/校准学习型融合权重，任何“融合准确率”都不可信；
- 规则版本化（RULE_VERSION），阈值集中在 FusionRequest，后续可用验证集校准并留痕。

规则优先级（摘要，完整编号会写入 decision_path）：
1. 关联/产品/结果ID 校验不通过直接抛错，不产出结论（M01/M08）。
2. 已标定的关键尺寸超差、高置信视觉缺陷、多模态一致 NG 属于可拦截硬证据 -> NG。
3. 视觉OK×音频NG 等跨模态冲突、低置信、完整模式下缺模态、未标定尺寸异常 -> REVIEW。
4. 所有适用模态高置信正常且无冲突 -> OK；信息不足兜底 REVIEW。

注意：音频异常阈值不在本模块臆造。音频 NG 状态只能来自上游真实模型输出；
anomaly_score 原样保留用于追溯，不与 confidence 混用。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .schema import (
    RULE_VERSION, MODALITIES,
    STATUS_OK, STATUS_NG, STATUS_UNKNOWN,
    QUALITY_OK, QUALITY_NG, QUALITY_REVIEW,
    PAIR_SYNTHETIC,
    FusionRequest, FusionResponse, ModalityResult, EvidenceSource,
)
from .association import (
    validate_link, assert_product_consistency, check_result_ids,
)


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _measurement_desc(m: ModalityResult) -> str:
    """从测量 evidence 里取可读描述；没有就用 source_id。"""
    ev = m.evidence if isinstance(m.evidence, dict) else {}
    items = ev.get("measurements") or ev.get("items") or []
    names = []
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and it.get("item"):
                names.append(str(it["item"]))
    if names:
        return f"{m.source_id} 测量项 {','.join(names[:3])}"
    return f"{m.source_id} 尺寸超差"


def fuse(req: FusionRequest) -> FusionResponse:
    """对一次关联质检事件执行规则融合，返回带完整证据链的 FusionResponse。"""
    link = req.link
    validate_link(link)

    modalities: Dict[str, Optional[ModalityResult]] = {
        "visual": req.visual,
        "measurement": req.measurement,
        "audio": req.audio,
    }
    assert_product_consistency(link, modalities)
    check_result_ids(link, modalities)

    if not req.allow_synthetic and link.pairing_type != "real":
        from .schema import InvalidPairingError
        raise InvalidPairingError("当前配置不接受 synthetic 模拟配对参与融合")

    thr = req.low_conf_threshold
    path: List[str] = [
        f"R01 关联校验通过 inspection={link.inspection_id} "
        f"product={link.product_id} pairing={link.pairing_type}"
    ]
    conflict_reasons: List[str] = []
    review_reasons: List[str] = []
    hard_ng: List[str] = []
    missing_notes: List[str] = []

    assessed: Dict[str, dict] = {}
    ng_names: List[str] = []
    ok_names: List[str] = []

    # ---------- 1. 逐模态归一化与单模态规则 ----------
    for name in MODALITIES:
        m = modalities[name]

        if m is None or not m.available or m.status == STATUS_UNKNOWN:
            if m is None:
                why = "未返回该模态结果"
            elif not m.available:
                why = "该模态被标记为不可用"
            else:
                why = "状态为 UNKNOWN，无法据此判定"
            missing_notes.append(f"{name} {why}，不能按合格处理（M07）")
            assessed[name] = {"present": False, "status": STATUS_UNKNOWN,
                              "conf": None, "low": False}
            path.append(f"R08 {name} 缺失/不可判定")
            continue

        conf = m.confidence
        if conf is not None and not (0.0 <= float(conf) <= 1.0):
            path.append(f"{name} confidence={conf} 超出[0,1]，按缺失置信度处理")
            conf = None

        is_low = conf is not None and conf < thr
        assessed[name] = {
            "present": True, "status": m.status, "conf": conf, "low": is_low,
        }
        if is_low:
            review_reasons.append(
                f"{name} 置信度 {conf:.2f} 低于门控 {thr:.2f}，低置信结论转人工复核（M06）"
            )
            path.append(f"R07 {name} 低置信 conf={conf:.2f} -> REVIEW 候选")

        if m.status == STATUS_NG:
            ng_names.append(name)
            if name == "measurement":
                ev = m.evidence if isinstance(m.evidence, dict) else {}
                calibrated = ev.get("calibrated") is True
                synthetic_source = str(ev.get("data_source", "")).lower() == "synthetic"
                if calibrated and not synthetic_source and not is_low:
                    hard_ng.append(f"已标定关键尺寸超差：{_measurement_desc(m)}")
                    path.append("R03 已标定且非仿真来源的尺寸超差 -> 确定性 NG")
                else:
                    review_reasons.append(
                        "尺寸判为超差，但测量尚未完成真实标定或来源为仿真数据，"
                        "需计量/人工确认，不直接作为真实超差定罪（R09）"
                    )
                    path.append("R09 尺寸异常但标定/来源可信度不足 -> REVIEW 候选")
            elif name == "visual":
                if not is_low:
                    hard_ng.append(f"视觉检出缺陷证据（来源 {m.source_id}）")
                    path.append("R02 视觉高置信 NG 且带检测/分类证据 -> 硬 NG 候选")
            elif name == "audio":
                score_txt = f"anomaly_score={m.anomaly_score}" if m.anomaly_score is not None \
                    else "anomaly_score=null"
                path.append(
                    f"audio 判 NG（{score_txt}，confidence={conf}），进入跨模态一致性规则"
                )
        elif m.status == STATUS_OK:
            ok_names.append(name)

    # ---------- 2. 跨模态冲突规则 ----------
    vis = assessed.get("visual", {})
    aud = assessed.get("audio", {})
    meas = assessed.get("measurement", {})

    if (vis.get("present") and vis["status"] == STATUS_OK
            and aud.get("present") and aud["status"] == STATUS_NG):
        msg = "视觉判定正常但音频判定异常，跨模态结论冲突，默认转人工复核（R05/M02）"
        conflict_reasons.append(msg)
        review_reasons.append(msg)
        path.append("R05 视觉OK × 音频NG 冲突 -> REVIEW")

    if (vis.get("present") and vis["status"] == STATUS_NG
            and aud.get("present") and aud["status"] == STATUS_OK):
        msg = ("视觉异常与音频正常冲突；保留视觉缺陷原始证据，"
               "按视觉硬证据优先拦截并记录冲突（R06/M03）")
        conflict_reasons.append(msg)
        path.append("R06 视觉NG × 音频OK，视觉证据优先 -> NG（冲突留痕）")

    if (meas.get("present") and meas["status"] == STATUS_NG
            and ("visual" in ok_names or "audio" in ok_names)):
        conflict_reasons.append(
            "尺寸异常与视觉/音频正常结论不一致，已按尺寸确定性/复核规则分别处理并留痕"
        )

    # 多模态一致高置信 NG（M05）：至少两个有效、非低置信的 NG 信号。
    confident_ng = [
        n for n in ng_names
        if assessed[n].get("present") and not assessed[n].get("low")
        and not (
            n == "measurement"
            and not (
                modalities[n].evidence.get("calibrated") is True
                and str(modalities[n].evidence.get("data_source", "")).lower() != "synthetic"
            )
        )
    ]
    if len(confident_ng) >= 2:
        hard_ng.append(f"多模态一致判 NG：{','.join(confident_ng)}")
        path.append(f"R04 多模态一致高置信 NG（{','.join(confident_ng)}）-> NG")

    # ---------- 3. 缺失模态门控（M07） ----------
    missing = [n for n in MODALITIES if not assessed[n].get("present")]
    any_present = any(assessed[n].get("present") for n in MODALITIES)
    if req.require_all_modalities:
        for note in missing_notes:
            review_reasons.append(note)
        if missing:
            path.append(
                f"R08 完整模态模式：{','.join(missing)} 缺失/不可判定，"
                "无硬 NG 时不得判 OK"
            )
    else:
        if missing:
            path.append(
                f"R12 单模态降级模式：{','.join(missing)} 缺失仅记录，不强制复核"
            )
        if not any_present:
            review_reasons.append("降级模式下也没有任何有效模态结果，无法判定（R11）")

    # ---------- 4. 最终综合状态 ----------
    if hard_ng:
        quality = QUALITY_NG
        path.append("最终：存在可拦截的确定性异常证据 -> NG")
        if conflict_reasons or any(assessed[n].get("low") for n in MODALITIES) or (
            req.require_all_modalities and missing
        ):
            path.append("同时存在冲突/低置信/缺失，建议人工复核，但不解除 NG 拦截")
    elif review_reasons:
        quality = QUALITY_REVIEW
        path.append("最终：存在冲突/低置信/缺失/未标定异常等待决项 -> REVIEW")
    else:
        if req.require_all_modalities:
            expected = list(MODALITIES)
        else:
            expected = [n for n in MODALITIES if modalities[n] is not None]
        all_ok = (
            any_present
            and all(
                assessed.get(n, {}).get("present")
                and assessed[n]["status"] == STATUS_OK
                and not assessed[n].get("low")
                for n in expected
            )
            and not conflict_reasons
        )
        if all_ok:
            quality = QUALITY_OK
            path.append("R10 所有适用模态高置信正常、无冲突无缺失 -> OK")
        else:
            quality = QUALITY_REVIEW
            review_reasons.append("信息不足以给出确定 OK/NG，兜底转人工复核（R11）")
            path.append("R11 兜底：条件不满足确定 OK -> REVIEW")

    # 保守聚合置信度：取可用模态置信度最小值（短板），明确不是校准概率。
    confs = [
        assessed[n]["conf"] for n in MODALITIES
        if assessed.get(n, {}).get("present") and assessed[n].get("conf") is not None
    ]
    fusion_confidence = min(confs) if confs else None

    # ---------- 5. 证据来源与中文结论 ----------
    result_ids = {
        "visual": link.visual_result_id,
        "measurement": link.measurement_result_id,
        "audio": link.audio_result_id,
    }
    sources: List[EvidenceSource] = []
    for name in MODALITIES:
        m = modalities[name]
        if m is not None:
            sources.append(EvidenceSource(
                modality=name,
                source_id=m.source_id,
                model_version=m.model_version,
                available=bool(m.available and m.status != STATUS_UNKNOWN),
            ))
        else:
            sources.append(EvidenceSource(
                modality=name,
                source_id=result_ids[name] or "MISSING",
                model_version=None,
                available=False,
            ))

    synthetic = link.pairing_type == PAIR_SYNTHETIC
    if quality == QUALITY_NG:
        head = f"综合判定 NG：{hard_ng[0]}"
    elif quality == QUALITY_REVIEW:
        head = f"综合判定待人工复核：{_dedupe(review_reasons)[0] if review_reasons else '证据不足'}"
    else:
        head = "综合判定 OK：各适用模态一致正常"

    if synthetic:
        head += "【注意：本结果基于 synthetic 模拟配对，仅用于流程演示，不计入真实多模态效果】"

    return FusionResponse(
        inspection_id=link.inspection_id,
        product_id=link.product_id,
        pairing_type=link.pairing_type,
        synthetic=synthetic,
        rule_version=RULE_VERSION,
        quality_status=quality,
        review_required=(quality == QUALITY_REVIEW) or bool(conflict_reasons),
        conflict_detected=bool(conflict_reasons),
        conflict_reasons=_dedupe(conflict_reasons),
        review_reasons=_dedupe(review_reasons),
        decision_path=path,
        fusion_confidence=fusion_confidence,
        modalities=modalities,
        evidence_sources=sources,
        message=head,
    )
