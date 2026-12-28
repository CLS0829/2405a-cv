"""工单05-02 Badcase 收集/查询/人工复核/导入测试（TC05-005~008）。"""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from src.common import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "wo05_bc.db")
    if db._conn is not None:
        db._conn.close()
    db._conn = None
    from src.api import main
    with TestClient(main.app) as c:
        yield c
    db._conn = None


def _payload(**over):
    p = {
        "dataset_id": "D03", "case_id": "D03_FIXED_0001",
        "input_path": "datasets/x.jpeg", "problem_category": "视觉检测",
        "problem_type": "漏检FN", "model_version": "resnet18-d03-v0.1.0",
        "prediction": {"pred_label": "OK", "ng_prob": 0.04},
        "dataset_label": "NG",
    }
    p.update(over)
    return p


def test_create_query_filter_stats(client):
    # TC05-005 创建
    r = client.post("/api/v1/badcase-tickets", json=_payload())
    assert r.status_code == 200, r.text
    tid = r.json()["ticket_id"]
    assert tid.startswith("BC05-")

    # 幂等：同 模型+样本+类别 不重复建单
    r2 = client.post("/api/v1/badcase-tickets", json=_payload())
    assert r2.json()["ticket_id"] == tid

    # TC05-006 按类别查询
    lst = client.get("/api/v1/badcase-tickets?category=视觉检测").json()["items"]
    assert len(lst) == 1 and lst[0]["case_id"] == "D03_FIXED_0001"
    assert client.get("/api/v1/badcase-tickets?category=音频检测").json()["items"] == []

    st = client.get("/api/v1/badcase-tickets/stats").json()
    assert st["total"] == 1 and st["by_category"]["视觉检测"] == 1 and st["pending"] == 1


def test_invalid_category_rejected(client):
    r = client.post("/api/v1/badcase-tickets", json=_payload(problem_category="不存在"))
    assert r.status_code == 422


def test_human_review_save(client):
    # TC05-007 人工复核保存
    tid = client.post("/api/v1/badcase-tickets", json=_payload()).json()["ticket_id"]
    r = client.put(f"/api/v1/badcase-tickets/{tid}/review", json={
        "human_label": "NG-气孔", "human_decision": "correct_label",
        "root_cause": "轻微气孔特征弱，需补难例", "improvement": "补充边界样本",
        "status": "confirmed", "reviewer": "测试复核人",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "confirmed"
    assert body["human_decision"] == "correct_label"
    assert body["reviewer"] == "测试复核人"
    assert "气孔" in body["root_cause"]

    # 非法判定 422
    bad = client.put(f"/api/v1/badcase-tickets/{tid}/review",
                     json={"human_decision": "xxx"})
    assert bad.status_code == 422


def test_review_missing_ticket_404(client):
    assert client.put("/api/v1/badcase-tickets/NOPE/review",
                      json={"human_decision": "uncertain"}).status_code == 404


def test_import_from_error_csv(tmp_path, monkeypatch):
    # TC05-005 批量导入真实评测错误 CSV
    from src.common import db
    from src.quality import badcase_store as bc
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "wo05_import.db")
    db._conn = None
    bc._INITED_CONN = None
    csv = tmp_path / "bad.csv"
    pd.DataFrame([
        {"case_id": "C1", "path": "a.jpeg", "gt_label": "NG", "gt_idx": 1,
         "ng_tta": 0.1, "pred_idx_D": 0},
        {"case_id": "C2", "path": "b.jpeg", "gt_label": "OK", "gt_idx": 0,
         "ng_tta": 0.9, "pred_idx_D": 1},
    ]).to_csv(csv, index=False)
    res = bc.import_d03_error_csv(str(csv), "resnet18-d03-v0.1.0")
    assert res["created"] == 2
    # 再导一次幂等
    res2 = bc.import_d03_error_csv(str(csv), "resnet18-d03-v0.1.0")
    assert res2["created"] == 0 and res2["skipped_existing"] == 2
    items = bc.list_tickets()
    assert {x["problem_type"][:2] for x in items} == {"漏检", "误报"}
