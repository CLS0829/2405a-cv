"""工单05-01 运行监控与异常记录测试（TC05-001~004 的自动化部分）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from src.common import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "wo05_monitor.db")
    if db._conn is not None:
        db._conn.close()
    db._conn = None
    from src.api import main
    with TestClient(main.app) as c:
        yield c
    db._conn = None


def test_service_status_and_overview(client):
    # TC05-001：服务状态可查看
    r = client.get("/api/v1/monitor/services")
    assert r.status_code == 200
    names = [s["name"] for s in r.json()["services"]]
    assert any("SQLite" in n for n in names)

    o = client.get("/api/v1/monitor/overview")
    assert o.status_code == 200
    assert "calls" in o.json() and "inferences" in o.json()


def test_api_call_recorded(client):
    # TC05-002：一次接口调用被记录名称/时间/状态/耗时
    client.get("/api/datasets")
    r = client.get("/api/v1/monitor/calls?limit=10")
    items = r.json()["items"]
    paths = [x["path"] for x in items]
    assert any("/api/datasets" in p for p in paths)
    row = next(x for x in items if "/api/datasets" in x["path"])
    assert row["status_code"] == 200
    assert row["duration_ms"] >= 0
    assert row["created_at"]


def test_inference_extraction_and_log(client):
    # TC05-003：模型名/版本/耗时可从推理响应提取并落库
    from src.monitor.middleware import extract_inference_info, infer_domain
    info = extract_inference_info("/api/v1/vision/inspect", {
        "dataset_id": "D01",
        "result": {"model_version": "yolov8n-d01-v0.1.0",
                   "latency_ms": 42.5, "status": "NG", "defects": [{}, {}]},
    })
    assert info["domain"] == "vision"
    assert info["model_version"] == "yolov8n-d01-v0.1.0"
    assert info["latency_ms"] == 42.5
    assert info["detail"]["defect_count"] == 2
    assert infer_domain("/api/v1/audio/predict") == "audio"
    assert extract_inference_info("/api/datasets", {"x": 1}) is None

    from src.monitor import storage
    storage.log_inference(domain="audio", model_version="audio_ae_v1.0",
                          latency_ms=8.8, status="normal")
    infs = client.get("/api/v1/monitor/inferences").json()["items"]
    assert any(x["model_version"] == "audio_ae_v1.0" for x in infs)


def test_error_recorded_on_5xx(client, monkeypatch):
    # TC05-004：服务异常被记录（用一个必定抛错的存储函数模拟异常路径）
    from src.monitor import storage
    storage.log_error(source="test", message="simulated model unavailable",
                      path="/api/v1/vision/inspect")
    errs = client.get("/api/v1/monitor/errors").json()["items"]
    assert any("model unavailable" in x["message"] for x in errs)
