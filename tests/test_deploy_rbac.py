"""工单04 部署：角色权限（管理员/质检员/审核员）中间件测试。

鉴权默认关闭；用环境变量在测试中开启，不影响其它测试模块。
不依赖具体业务路由是否存在：授权判定发生在路由之前，因此通过鉴权后
可能是 200/422/404，但绝不应是 401/403。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

TOKENS = "tok-view:viewer,tok-insp:inspector,tok-rev:reviewer,tok-admin:admin"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from src.common import db, settings
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "deploy_rbac.db")
    if db._conn is not None:
        db._conn.close()
    db._conn = None
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setenv("QC_API_TOKENS", TOKENS)
    monkeypatch.delenv("QC_ADMIN_TOKEN", raising=False)
    from src.api import main
    with TestClient(main.app) as c:
        yield c
    db._conn = None


def _h(token: str):
    return {"Authorization": f"Bearer {token}"}


def test_no_token_rejected_401(client):
    r = client.get("/api/datasets")
    assert r.status_code == 401
    assert r.json()["code"] == "UNAUTHORIZED"


def test_bad_token_rejected_401(client):
    r = client.get("/api/datasets", headers=_h("wrong"))
    assert r.status_code == 401


def test_viewer_can_read_but_not_submit_task(client):
    assert client.get("/api/datasets", headers=_h("tok-view")).status_code == 200
    # 业务写操作（提交融合/检测任务）至少需要质检员 inspector。
    r = client.post("/api/v1/fusion/inspect", json={}, headers=_h("tok-view"))
    assert r.status_code == 403
    assert r.json()["code"] == "FORBIDDEN"


def test_inspector_passes_authorization_for_business_write(client):
    # 空 body 会在参数校验阶段返回 422，证明已通过鉴权（不是 401/403）。
    r = client.post("/api/v1/fusion/inspect", json={}, headers=_h("tok-insp"))
    assert r.status_code not in (401, 403)


def test_review_action_requires_reviewer(client):
    path = "/api/d01/fp-review/save"
    assert client.post(path, json={}, headers=_h("tok-insp")).status_code == 403
    r = client.post(path, json={}, headers=_h("tok-rev"))
    assert r.status_code not in (401, 403)


def test_admin_action_requires_admin(client):
    path = "/api/admin/rollback"
    assert client.post(path, json={}, headers=_h("tok-rev")).status_code == 403
    r = client.post(path, json={}, headers=_h("tok-admin"))
    assert r.status_code not in (401, 403)


def test_public_health_without_token(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/metrics").status_code == 200
