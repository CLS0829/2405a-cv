"""工单03-3 融合 HTTP 接口测试（TestClient，不加载模型、不写业务库）。

运行：
    set PYTHONPATH=.
    python -m pytest tests/test_fusion_api.py -q
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP_DB = Path(tempfile.gettempdir()) / "qc_mvp_fusion_test.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()
os.environ["QC_MVP_DB"] = str(_TMP_DB)

from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import app  # noqa: E402

client = TestClient(app)


def _link(pairing="real", **over):
    data = {
        "inspection_id": "INS-API-1",
        "product_id": "P-1",
        "batch_id": "B-1",
        "pairing_type": pairing,
        "correlation_evidence": "同批次同工位" if pairing == "real" else None,
        "visual_result_id": "VIS-1",
        "measurement_result_id": "MEAS-1",
        "audio_result_id": "AUD-1",
    }
    data.update(over)
    return data


def _m(status, sid, conf=None, score=None, **ev):
    return {
        "status": status, "source_id": sid, "model_version": f"{sid}-m",
        "confidence": conf, "anomaly_score": score,
        "available": True, "evidence": ev,
    }


def _payload(**over):
    data = {
        "link": _link(),
        "visual": _m("OK", "VIS-1", 0.95),
        "measurement": _m("OK", "MEAS-1", calibrated=True, data_source="real"),
        "audio": _m("OK", "AUD-1", 0.9),
        "low_conf_threshold": 0.6,
        "require_all_modalities": True,
        "allow_synthetic": True,
    }
    data.update(over)
    return data


def test_rules_meta():
    r = client.get("/api/v1/fusion/rules")
    assert r.status_code == 200
    body = r.json()
    assert body["rule_version"].startswith("fusion_rules")
    assert set(body["modalities"]) == {"visual", "measurement", "audio"}


def test_fusion_ok():
    r = client.post("/api/v1/fusion/inspect", json=_payload())
    assert r.status_code == 200, r.text
    assert r.json()["quality_status"] == "OK"


def test_fusion_conflict_review():
    p = _payload(audio=_m("NG", "AUD-1", 0.9, 3.2))
    r = client.post("/api/v1/fusion/inspect", json=p)
    assert r.status_code == 200
    body = r.json()
    assert body["quality_status"] == "REVIEW"
    assert body["conflict_detected"] is True
    assert body["modalities"]["audio"]["anomaly_score"] == 3.2


def test_product_mismatch_409():
    p = _payload(visual=_m("OK", "VIS-1", 0.95, product_id="P-OTHER"))
    r = client.post("/api/v1/fusion/inspect", json=p)
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "PRODUCT_MISMATCH"


def test_real_without_evidence_422():
    p = _payload(link=_link(correlation_evidence=""))
    r = client.post("/api/v1/fusion/inspect", json=p)
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "INVALID_PAIRING"


def test_synthetic_marked():
    p = _payload(link=_link("synthetic", correlation_evidence=None))
    r = client.post("/api/v1/fusion/inspect", json=p)
    assert r.status_code == 200
    body = r.json()
    assert body["synthetic"] is True
    assert "synthetic" in body["message"]


def test_missing_link_body_422():
    r = client.post("/api/v1/fusion/inspect", json={"visual": {}})
    assert r.status_code == 422
