"""工单03-3 规则融合 M01-M10 验收测试（纯逻辑，不加载模型、不依赖音频数据）。

运行：
    set PYTHONPATH=.
    python -m pytest tests/test_fusion_rules.py -v
"""
from __future__ import annotations

import pytest

from src.fusion import (
    fuse, validate_link, partition_links,
    InspectionLink, ModalityResult, FusionRequest,
    ProductMismatchError, InvalidPairingError,
    QUALITY_OK, QUALITY_NG, QUALITY_REVIEW,
)


def make_link(pairing_type: str = "real", **over) -> InspectionLink:
    data = dict(
        inspection_id="INS-001",
        product_id="P-001",
        batch_id="B-001",
        timestamp="2026-12-28T10:00:00",
        pairing_type=pairing_type,
        correlation_evidence="同批次 B-001 且同一采集工位时间窗内" if pairing_type == "real" else None,
        visual_result_id="VIS-001",
        measurement_result_id="MEAS-001",
        audio_result_id="AUD-001",
    )
    data.update(over)
    return InspectionLink(**data)


def mod(status: str, source_id: str, confidence=None, anomaly_score=None,
        available: bool = True, **evidence) -> ModalityResult:
    return ModalityResult(
        status=status,
        source_id=source_id,
        model_version=f"{source_id}-model-v1",
        confidence=confidence,
        anomaly_score=anomaly_score,
        available=available,
        evidence=evidence,
    )


def req(link=None, visual=None, measurement=None, audio=None, **over) -> FusionRequest:
    return FusionRequest(
        link=link or make_link(),
        visual=visual,
        measurement=measurement,
        audio=audio,
        **over,
    )


def calibrated_measure(status="OK", source_id="MEAS-001"):
    return mod(status, source_id, confidence=None,
               calibrated=True, data_source="real",
               measurements=[{"item": "孔径", "measured_mm": 10.02}])


# M01：真实配对关联一致，证据来源可追溯
def test_m01_real_pairing_linked_and_traceable():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=calibrated_measure(),
        audio=mod("OK", "AUD-001", 0.9),
    ))
    assert r.inspection_id == "INS-001"
    assert r.product_id == "P-001"
    assert r.pairing_type == "real"
    assert r.synthetic is False
    ids = {(s.modality, s.source_id) for s in r.evidence_sources}
    assert ("visual", "VIS-001") in ids
    assert ("audio", "AUD-001") in ids
    assert all(s.model_version for s in r.evidence_sources if s.available)
    assert r.rule_version


# M02：视觉正常 + 音频异常 -> 冲突，默认待复核
def test_m02_visual_ok_audio_ng_conflict_review():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=calibrated_measure(),
        audio=mod("NG", "AUD-001", 0.9, anomaly_score=3.21),
    ))
    assert r.quality_status == QUALITY_REVIEW
    assert r.conflict_detected is True
    assert r.review_required is True
    assert any("音频" in x for x in r.conflict_reasons)
    # 原始音频异常分与置信度都保留，且不混用
    assert r.modalities["audio"].anomaly_score == 3.21
    assert r.modalities["audio"].confidence == 0.9


# M03：视觉异常 + 音频正常 -> NG，视觉证据保留
def test_m03_visual_ng_audio_ok_ng_with_evidence():
    r = fuse(req(
        visual=mod("NG", "VIS-001", 0.93,
                   defects=[{"class_name": "short", "confidence": 0.93}]),
        measurement=calibrated_measure(),
        audio=mod("OK", "AUD-001", 0.9),
    ))
    assert r.quality_status == QUALITY_NG
    assert r.conflict_detected is True
    assert r.modalities["visual"].source_id == "VIS-001"
    assert r.modalities["visual"].evidence["defects"][0]["class_name"] == "short"


# M04：三模态一致正常 -> OK
def test_m04_all_normal_ok():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=calibrated_measure(),
        audio=mod("OK", "AUD-001", 0.92),
    ))
    assert r.quality_status == QUALITY_OK
    assert r.conflict_detected is False
    assert r.review_required is False


# M05：视觉与音频一致异常 -> NG
def test_m05_both_ng():
    r = fuse(req(
        visual=mod("NG", "VIS-001", 0.93),
        measurement=calibrated_measure(),
        audio=mod("NG", "AUD-001", 0.9),
    ))
    assert r.quality_status == QUALITY_NG


# M06：视觉低置信 -> 待复核，不输出确定 OK
def test_m06_low_confidence_review():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.40),
        measurement=calibrated_measure(),
        audio=mod("OK", "AUD-001", 0.9),
    ))
    assert r.quality_status == QUALITY_REVIEW
    assert any("置信度" in x for x in r.review_reasons)
    assert r.fusion_confidence == pytest.approx(0.40)


# M07：完整模式缺音频 -> 待复核且不静默；降级单模态模式可出结论但留痕
def test_m07_missing_audio_review_then_degraded_mode():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=calibrated_measure(),
        audio=None,
    ))
    assert r.quality_status == QUALITY_REVIEW
    assert any("audio" in x for x in r.review_reasons)
    audio_src = next(s for s in r.evidence_sources if s.modality == "audio")
    assert audio_src.available is False

    r2 = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=None,
        audio=None,
        require_all_modalities=False,
    ))
    assert r2.quality_status == QUALITY_OK
    assert any("R12" in p for p in r2.decision_path)


# M08：product_id 不一致 -> 拒绝融合
def test_m08_product_mismatch_rejected():
    with pytest.raises(ProductMismatchError):
        fuse(req(
            visual=mod("OK", "VIS-001", 0.95, product_id="P-OTHER"),
            measurement=calibrated_measure(),
            audio=mod("OK", "AUD-001", 0.9),
        ))


# M09：synthetic 必须显式标记，且配对清单与 real 隔离
def test_m09_synthetic_marked_and_partitioned():
    link = make_link(pairing_type="synthetic", correlation_evidence=None)
    r = fuse(req(link=link,
                 visual=mod("OK", "VIS-001", 0.9),
                 measurement=calibrated_measure(),
                 audio=mod("OK", "AUD-001", 0.9)))
    assert r.synthetic is True
    assert r.pairing_type == "synthetic"
    assert any("synthetic" in x for x in [r.message])

    buckets = partition_links([
        make_link(pairing_type="real"),
        make_link(pairing_type="synthetic", correlation_evidence=None,
                  inspection_id="INS-S"),
        make_link(pairing_type="real", correlation_evidence=None,
                  inspection_id="INS-BAD"),
    ])
    assert len(buckets["real"]) == 1
    assert len(buckets["synthetic"]) == 1
    assert len(buckets["incomplete"]) == 1


# M10：相同输入重复融合结果稳定一致
def test_m10_deterministic():
    kw = dict(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=calibrated_measure(),
        audio=mod("NG", "AUD-001", 0.9, anomaly_score=2.0),
    )
    r1 = fuse(req(**kw)).model_dump()
    r2 = fuse(req(**kw)).model_dump()
    assert r1 == r2
    assert r1["decision_path"] == r2["decision_path"]


def test_calibrated_dimension_ng_is_hard_ng():
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=mod("NG", "MEAS-001", calibrated=True, data_source="real",
                        measurements=[{"item": "孔径"}]),
        audio=mod("OK", "AUD-001", 0.9),
    ))
    assert r.quality_status == QUALITY_NG


def test_uncalibrated_dimension_ng_goes_review_not_fake_hard_ng():
    # 当前测量模块为无真实 GT 的几何/仿真结果：未标 calibrated 不得自动定真实超差罪。
    r = fuse(req(
        visual=mod("OK", "VIS-001", 0.95),
        measurement=mod("NG", "MEAS-001", data_source="synthetic"),
        audio=mod("OK", "AUD-001", 0.9),
    ))
    assert r.quality_status == QUALITY_REVIEW
    assert any("标定" in x for x in r.review_reasons)


def test_real_link_without_correlation_evidence_rejected():
    with pytest.raises(InvalidPairingError):
        validate_link(make_link(pairing_type="real", correlation_evidence=None))


def test_registered_result_id_mismatch_rejected():
    with pytest.raises(InvalidPairingError):
        fuse(req(
            link=make_link(visual_result_id="VIS-WRONG"),
            visual=mod("OK", "VIS-001", 0.9),
            measurement=calibrated_measure(),
            audio=mod("OK", "AUD-001", 0.9),
        ))
