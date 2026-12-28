"""工单03-0 端到端联调脚本（真实音频 -> 03-2 -> 03-3 -> 03-4）。

诚实边界：
    当前没有同一产品的 D03 图像 × D04 音频真实配对，因此本脚本只把**真实音频模型**
    接入融合/诊断；视觉与尺寸模态显式置为“缺失(available=False)”，由融合 M07/诊断门控
    给出补采/复核结论。不会用随机图像或构造视觉结果冒充真实多模态检测。
    “视OK×音NG 冲突”等完整多模态分支由 tests/test_audio_fusion_e2e.py 覆盖（契约样例）。

运行：
    python -m src.audio.e2e_demo
产物：
    reports/e2e/wo03_audio_e2e.json
    reports/e2e/wo03_audio_e2e_<sample>.html
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common.paths import REPORTS_DIR, ensure_dir
from .inference import get_predictor
from .fusion_adapter import audio_to_modality
from .dataset import load_manifest
from ..fusion import fuse
from ..fusion.schema import FusionRequest
from ..diagnosis import build_report
from ..diagnosis.report_html import render_html


def _missing(modality: str, source_id: str, message: str) -> dict:
    return {
        "status": "UNKNOWN", "source_id": source_id, "model_version": None,
        "confidence": None, "anomaly_score": None, "available": False,
        "message": message, "evidence": {},
    }


def run(limit_per_label: int = 1):
    predictor = get_predictor()
    manifest = load_manifest(Path(__file__).resolve().parents[2] /
                             "datasets/D04_MIMII_Pump/processed/manifest.csv")
    picked = []
    for label in ("normal", "anomaly"):
        for r in manifest:
            if r["split"] == "test" and r["domain"] == "source" and r["label"] == label:
                picked.append(r["sample_id"])
                break

    out_dir = ensure_dir(REPORTS_DIR / "e2e")
    cases = []
    for sid in picked[:limit_per_label * 2]:
        audio_result = predictor.predict_sample_id(sid)
        audio_mod = audio_to_modality(audio_result)

        req = FusionRequest(
            link={
                "inspection_id": f"E2E-{sid[:24]}",
                "product_id": "NO-REAL-PAIR-PENDING-D03",
                "batch_id": "D04-only",
                "pairing_type": "synthetic",
                "correlation_evidence": (
                    "无真实D03×D04同产品配对；仅D04音频为真实模型输出，"
                    "视觉/尺寸模态显式缺失，synthetic仅用于链路联调"
                ),
                "audio_result_id": audio_mod["source_id"],
            },
            visual=_missing("visual", "VIS-MISSING", "无同一产品真实图像，未接入"),
            measurement=_missing("measurement", "MEAS-MISSING", "无标定尺寸测量，未接入"),
            audio=audio_mod,
            require_all_modalities=True,
            allow_synthetic=True,
        )
        fusion = fuse(req)
        report = build_report(fusion)
        fd = fusion.model_dump()
        rd = report.model_dump() if hasattr(report, "model_dump") else dict(report)

        html = render_html(rd)
        html_path = out_dir / f"wo03_audio_e2e_{sid[:32]}.html"
        html_path.write_text(html, encoding="utf-8")

        cases.append({
            "sample_id": sid,
            "audio_status": audio_result["prediction"]["status"],
            "anomaly_score": audio_result["prediction"]["anomaly_score"],
            "fusion_quality_status": fd["quality_status"],
            "review_required": fd["review_required"],
            "conflict_detected": fd["conflict_detected"],
            "fusion_review_reasons": fd["review_reasons"],
            "diagnosis_action": rd.get("handling_action"),
            "diagnosis_review_required": rd.get("review_required"),
            "html_report": str(html_path),
        })
        print(f"[{sid}] audio={audio_result['prediction']['status']} "
              f"fusion={fd['quality_status']} review={fd['review_required']} "
              f"action={rd.get('handling_action')}")

    summary = {
        "note": "真实音频+缺失视觉/尺寸的端到端联调；非真实多模态配对效果评估",
        "model_version": predictor.model_version,
        "threshold": predictor.threshold,
        "cases": cases,
    }
    json_path = out_dir / "wo03_audio_e2e.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {json_path}")
    return summary


if __name__ == "__main__":
    run()
