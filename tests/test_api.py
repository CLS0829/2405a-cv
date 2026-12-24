"""API 契约与异常路径测试（对应 TC18/TC19/TC20/TC22/TC26）。

无真实模型/数据时，重点验证：参数校验、模型缺失错误、任务创建、
追溯查询结构，且服务不因推理异常崩溃。批量执行用桩替换，避免触发真实训练。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# 必须在导入 db 之前把数据库指向临时文件
_TMP_DB = Path(tempfile.gettempdir()) / "qc_mvp_test.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()
os.environ["QC_MVP_DB"] = str(_TMP_DB)

from fastapi.testclient import TestClient  # noqa: E402

from src.api import main  # noqa: E402
from src.common import db  # noqa: E402
from src.vision.predict_d03 import ModelNotFoundError  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    # 批量任务不在单测里真实运行
    monkeypatch.setattr(main, "_run_batch", lambda *a, **k: None)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_datasets_include_d03(client):
    r = client.get("/api/datasets")
    assert r.status_code == 200
    ids = [d["dataset_id"] for d in r.json()]
    assert {"D01", "D02", "D03", "D04", "D05"}.issubset(set(ids))


def test_create_task_requires_fields(client):
    # TC19：缺少必填 dataset_id -> 422，且不执行推理
    r = client.post("/api/tasks", json={"source": "test"})
    assert r.status_code == 422


def test_create_task_success_returns_id(client):
    # TC18：合法请求返回 task_id
    r = client.post("/api/tasks", json={"dataset_id": "D03", "source": "test"})
    assert r.status_code == 200
    body = r.json()
    assert body["task_id"]
    assert body["status"] in {"pending", "running", "success"}


def test_get_missing_task_404(client):
    r = client.get("/api/tasks/not-exist-id")
    assert r.status_code == 404


def test_predict_without_model_returns_structured_404(client, monkeypatch):
    # TC20：模型未就绪时返回明确错误，而不是 500 崩溃或假结果。
    # 本机可能已存在真实训练权重，因此显式把预测器替换为“模型缺失”，保证用例隔离。
    def _missing(*args, **kwargs):
        raise ModelNotFoundError("未找到 D03 模型权重（测试模拟）")

    monkeypatch.setattr(main, "_get_predictor", _missing)
    r = client.post("/api/predict/path",
                    json={"dataset_id": "D03", "input_path": "whatever.jpg"})
    assert r.status_code == 404
    assert "模型" in r.json()["detail"] or "model" in r.json()["detail"].lower()


def test_trace_predictions_empty_ok(client):
    # TC22：追溯接口可查询，返回列表结构（此时可能为空）
    r = client.get("/api/predictions")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_d01_predict_not_implemented_not_fake(client):
    # 未接入任务明确 501，绝不返回 Mock 检测结果
    r = client.post("/api/predict/path",
                    json={"dataset_id": "D01", "input_path": "x.jpg"})
    assert r.status_code == 501


def test_frontend_pages_served(client):
    # 五个工作台页面由后端静态托管，且标题正确（侧栏由 JS 注入，故校验 <title>）
    for path in ["/", "/index.html", "/datasets.html", "/inference.html",
                 "/analysis.html", "/evaluation.html"]:
        r = client.get(path)
        assert r.status_code == 200, path
        assert "工业质检" in r.text, path


def test_prediction_files_api_shape(client):
    # 批量预测批次接口返回列表（本机可能有真实 CSV，测试只约束结构与安全校验）
    r = client.get("/api/prediction-files")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

    bad = client.get("/api/prediction-rows", params={"file": "../etc/passwd"})
    assert bad.status_code in (400, 404)
