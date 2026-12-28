"""把工单03-2 音频统一响应适配成工单03-3 融合层的 ModalityResult。

口径说明：
- 音频原始 status 为 normal/abnormal，融合层使用 OK/NG，这里做唯一映射；
- anomaly_score 透传“校准异常分”，不可直接当概率的说明随 evidence 保留，
  原始重构误差 raw_reconstruction_error 一并保留以便复算；
- confidence 是“分数离阈值边界的间隔”，在融合层作为“音频判定确定性”使用：
  越贴近阈值越低，低置信会触发融合/诊断的人工复核门控，方向与“不确定就转人工”一致；
  它同样不是校准概率。
"""
from __future__ import annotations

from typing import Optional

from ..fusion.schema import ModalityResult, STATUS_OK, STATUS_NG


def audio_to_modality(audio_result: dict, source_id: Optional[str] = None) -> dict:
    p = audio_result.get("prediction", {})
    status = STATUS_NG if p.get("status") == "abnormal" else STATUS_OK
    evidence = {
        "sample_id": audio_result.get("sample_id"),
        "raw_reconstruction_error": p.get("raw_reconstruction_error"),
        "threshold": p.get("threshold"),
        "needs_review": p.get("needs_review"),
        "augmentation": audio_result.get("augmentation", "clean"),
        "features": audio_result.get("features", {}),
        "score_calibration": audio_result.get("score_calibration"),
        "confidence_meaning": audio_result.get("confidence_meaning"),
        "inference_time_ms": audio_result.get("inference_time_ms"),
    }
    return ModalityResult(
        status=status,
        source_id=source_id or f"AUD::{audio_result.get('sample_id', 'unknown')}",
        model_version=audio_result.get("model_version"),
        confidence=p.get("confidence"),
        anomaly_score=p.get("anomaly_score"),
        available=True,
        message=(
            f"audio {p.get('status')} score={p.get('anomaly_score')} "
            f"raw={p.get('raw_reconstruction_error')} threshold={p.get('threshold')}"
        ),
        evidence=evidence,
    ).model_dump()
