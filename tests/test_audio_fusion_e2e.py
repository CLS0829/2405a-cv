"""工单03-0 端到端联调：03-2 音频 JSON -> 03-3 融合 -> 03-4 诊断。

不依赖真实权重/音频：用符合音频 API 契约的结果字典验证字段贯通与冲突门控。
音频分数为接口契约样例（非模型实测指标），真实模型联调见 src/audio/e2e_demo.py。
"""
from __future__ import annotations

from src.audio.fusion_adapter import audio_to_modality
from src.fusion import fuse
from src.fusion.schema import FusionRequest
from src.diagnosis import build_report


def _audio(status: str, score: float, conf: float, raw: float, thr: float = 0.335):
    return {
        "sample_id": f"PUMP_{status}",
        "dataset_id": "D04",
        "model_version": "audio_ae_v1.0",
        "prediction": {
            "status": status,
            "anomaly_score": score,
            "confidence": conf,
            "raw_reconstruction_error": raw,
            "threshold": thr,
            "needs_review": conf < 0.3,
        },
        "features": {"sample_rate": 16000, "duration_seconds": 10.0, "n_mels": 64},
        "augmentation": "clean",
    }


def _request(audio_mod: dict, visual: dict | None = None, measurement: dict | None = None):
    return FusionRequest(
        link={
            "inspection_id": "E2E-001", "product_id": "PUMP-E2E",
            "batch_id": "B-E2E", "pairing_type": "synthetic",
            "correlation_evidence": "端到端契约测试：无真实D03×D04配对，标记synthetic",
            "audio_result_id": audio_mod["source_id"],
        },
        visual=visual,
        measurement=measurement,
        audio=audio_mod,
        require_all_modalities=True,
        allow_synthetic=True,
    )


def _ok_visual():
    return {
        "status": "OK", "source_id": "VIS-E2E", "model_version": "d01-test",
        "confidence": 0.95, "anomaly_score": None, "available": True, "evidence": {},
    }


def _ok_measure():
    return {
        "status": "OK", "source_id": "MEAS-E2E", "model_version": "measure-geo",
        "confidence": 0.9, "anomaly_score": None, "available": True,
        "evidence": {"calibrated": True, "data_source": "synthetic"},
    }


def test_audio_normal_flows_to_ok_when_all_high_conf():
    am = audio_to_modality(_audio("normal", 0.19, 0.62, 0.238))
    req = _request(am, _ok_visual(), _ok_measure())
    fusion = fuse(req)
    assert fusion.quality_status == "OK"
    assert fusion.modalities["audio"].source_id.startswith("AUD::")

    report = build_report(fusion)
    d = report.model_dump() if hasattr(report, "model_dump") else dict(report)
    # 03-4 十二顶层字段中的关键部分
    for key in ("product_info", "fusion_result", "quality_level",
                "evidence_sources", "handling_suggestion", "review_required"):
        assert key in d
    # 音频证据可追溯
    ev_ids = [e.get("evidence_id") for e in d["evidence_sources"]]
    assert any("AUD" in str(x) for x in ev_ids)


def test_audio_abnormal_vs_visual_ok_becomes_conflict_review():
    # 高异常音频分 + 高置信视觉正常：03-3 R05 冲突 -> REVIEW，03-4 不直接自动定罪
    am = audio_to_modality(_audio("abnormal", 0.92, 0.84, 0.81))
    req = _request(am, _ok_visual(), _ok_measure())
    fusion = fuse(req)
    assert fusion.quality_status == "REVIEW"
    assert fusion.conflict_detected is True

    report = build_report(fusion)
    d = report.model_dump() if hasattr(report, "model_dump") else dict(report)
    assert d["review_required"] is True
    # 合成配对必须显式标记，不能冒充真实多模态
    assert d["fusion_result"]["pairing_type"] == "synthetic" or \
           d["fusion_result"].get("synthetic") is True
