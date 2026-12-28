"""工单04 部署：存活/就绪/版本/指标端点测试（DEP-01 健康检查的自动化部分）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from src.common import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "deploy_health.db")
    if db._conn is not None:
        db._conn.close()
    db._conn = None
    from src.api import main
    with TestClient(main.app) as c:
        yield c
    db._conn = None


def test_health_alive(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body and "uptime_seconds" in body and "git_commit" in body


def test_ready_database_ok(client):
    r = client.get("/api/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["checks"]["database"] == "ok"


def test_version_endpoint(client):
    r = client.get("/api/version")
    assert r.status_code == 200
    assert r.json()["app"]


def test_metrics_exposed_after_requests(client):
    client.get("/api/health")
    r = client.get("/metrics")
    assert r.status_code == 200
    text = r.text
    assert "qc_http_requests_total" in text
    assert "/api/health" in text
