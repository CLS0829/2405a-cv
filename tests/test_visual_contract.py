"""工单03-1 任务⑤ 统一视觉 Schema 与 /api/v1/vision 接口测试。

覆盖：
- D02/D03 -> 统一契约映射（不适用字段为 null/[]，不伪造 bbox/尺寸）；
- 测量公差判定与缺值 UNKNOWN；
- V04/V06 单样本接口返回统一结构、V05 热力图 URL；
- V12 损坏图片返回 4xx 且服务不崩溃；未接入数据集 501 而非 Mock。

API 用桩预测器，不加载真实权重、不依赖 GPU。
"""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_TMP_DB = Path(tempfile.gettempdir()) / "qc_mvp_visual_test.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()
os.environ["QC_MVP_DB"] = str(_TMP_DB)

from fastapi.testclient import TestClient  # noqa: E402

from src.api import main  # noqa: E402
from src.schemas.visual_contract import (  # noqa: E402
    make_measurement,
    visual_from_d02,
    visual_from_d03,
)

CORE_KEYS = {
    "sample_id", "dataset_id", "task_type", "model_version",
    "inspection_result", "defects", "anomaly_score", "measurements",
}


def _png_bytes(color=(120, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 纯映射测试（无需模型/数据库）
# --------------------------------------------------------------------------- #
def test_d02_anomaly_mapping_has_core_schema_and_no_fake_box():
    out = {
        "case_id": "D02_TEST_1", "model_version": "patchcore-x",
        "label": "anomaly", "label_idx": 1, "anomaly_score": 3.21,
        "threshold_image": 2.0, "category": "screw", "latency_ms": 11.2,
        "heatmap_url": "/art/badcases/x.png",
    }
    r = visual_from_d02(out)
    d = r.model_dump() if hasattr(r, "model_dump") else r.dict()

    assert CORE_KEYS.issubset(d.keys())
    assert d["sample_id"] == "D02_TEST_1"
    assert d["dataset_id"] == "D02"
    assert d["task_type"] == "visual_inspection"
    assert d["inspection_result"]["status"] == "NG"
    assert d["anomaly_score"] == pytest.approx(3.21)
    assert d["threshold"] == pytest.approx(2.0)
    assert d["heatmap_url"] == "/art/badcases/x.png"
    # D02 无检测框/缺陷类别实例：defects 必须为空，不能用热力图伪造 bbox。
    assert d["defects"] == []
    assert d["measurements"] == []
    assert d["classification"] is None


def test_d02_normal_mapping_ok():
    r = visual_from_d02({"label": "normal", "label_idx": 0,
                         "anomaly_score": 0.8, "model_version": "m"})
    assert r.inspection_result.status == "OK"
    assert r.defects == []


def test_d03_ng_mapping_uses_null_bbox_and_keeps_probabilities():
    out = {
        "model_version": "resnet18-d03-v0.1.0", "label": "NG", "label_idx": 1,
        "confidence": 0.998, "ok_prob": 0.002, "ng_prob": 0.998,
        "threshold_ng": 0.5, "latency_ms": 5.0,
    }
    r = visual_from_d03(out, sample_id="CAST_1")
    d = r.model_dump() if hasattr(r, "model_dump") else r.dict()

    assert d["sample_id"] == "CAST_1"
    assert d["dataset_id"] == "D03"
    assert d["inspection_result"]["status"] == "NG"
    assert d["anomaly_score"] is None  # 分类概率不与异常距离分混用
    assert d["measurements"] == []
    assert len(d["defects"]) == 1
    defect = d["defects"][0]
    assert defect["class_name"] == "NG"
    assert defect["confidence"] == pytest.approx(0.998)
    # D03 无像素/框标注：bbox 必须为 null，Grad-CAM 不能被当成框/mask。
    assert defect["bbox"] is None
    assert d["classification"]["class_name"] == "NG"
    assert d["classification"]["probabilities"]["ng"] == pytest.approx(0.998)


def test_d03_ok_mapping_has_empty_defects():
    r = visual_from_d03({"label": "OK", "label_idx": 0, "confidence": 0.99,
                         "ok_prob": 0.99, "ng_prob": 0.01})
    assert r.inspection_result.status == "OK"
    assert r.defects == []


def test_measurement_tolerance_and_missing_value_not_fabricated():
    ok = make_measurement("length", 10.02, 10.0, 9.90, 10.10)
    ng = make_measurement("diameter", 10.20, 10.0, 9.90, 10.10)
    unknown = make_measurement("height", None, 10.0, 9.9, 10.1)

    assert ok.status == "OK"
    assert ng.status == "NG"
    assert unknown.status == "UNKNOWN"
    assert unknown.measured_mm is None

    # 非有限数值统一降级为 null，保证 JSON 可序列化且不伪造。
    bad = make_measurement("nan_item", float("nan"), 10.0, 9.9, 10.1)
    assert bad.measured_mm is None


def test_contract_json_serializable():
    import json
    r = visual_from_d03({"label": "NG", "label_idx": 1, "confidence": 0.9,
                          "ng_prob": 0.9, "ok_prob": 0.1})
    d = r.model_dump() if hasattr(r, "model_dump") else r.dict()
    json.dumps(d, ensure_ascii=False)  # 不抛异常即可


# --------------------------------------------------------------------------- #
# API 层（桩预测器，不加载真实模型）
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "_run_batch", lambda *a, **k: None)

    class _FakeD02:
        def predict_pil_with_map(self, img, category):
            return ({
                "model_version": "patchcore-test", "category": category,
                "label": "anomaly", "label_idx": 1, "anomaly_score": 3.21,
                "threshold_image": 2.0, "latency_ms": 5.0,
            }, np.zeros((16, 16), dtype=np.float32))

    class _FakeD03:
        def predict_pil(self, img):
            return {
                "model_version": "resnet18-test", "label": "NG", "label_idx": 1,
                "confidence": 0.99, "ok_prob": 0.01, "ng_prob": 0.99,
                "threshold_ng": 0.5, "latency_ms": 4.0,
            }

        def predict_path(self, p):
            return self.predict_pil(None)

    monkeypatch.setattr(main, "_get_d02_predictor", lambda mv=None: _FakeD02())
    monkeypatch.setattr(main, "_get_predictor", lambda mv=None: _FakeD03())
    monkeypatch.setattr(
        main, "_save_d02_heatmap",
        lambda img, am: ("badcases/test/x.png", "/art/badcases/test/x.png"))

    with TestClient(main.app) as c:
        yield c


def test_api_d02_unified_inspect(client):
    r = client.post(
        "/api/v1/vision/inspect",
        params={"dataset_id": "D02", "category": "bottle"},
        files={"file": ("bottle.png", _png_bytes(), "image/png")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert CORE_KEYS.issubset(body.keys())
    assert body["dataset_id"] == "D02"
    assert body["inspection_result"]["status"] == "NG"
    assert body["anomaly_score"] == pytest.approx(3.21)
    assert body["defects"] == []
    assert body["heatmap_url"].startswith("/art/")  # V05 热力图可访问 URL


def test_api_d03_unified_inspect(client):
    r = client.post(
        "/api/v1/vision/inspect",
        params={"dataset_id": "D03"},
        files={"file": ("cast.png", _png_bytes((30, 30, 30)), "image/png")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_id"] == "D03"
    assert body["inspection_result"]["status"] == "NG"
    assert body["defects"][0]["bbox"] is None
    assert body["classification"]["probabilities"]["ng"] == pytest.approx(0.99)


def test_v12_corrupt_image_returns_4xx_and_service_alive(client):
    r = client.post(
        "/api/v1/vision/inspect",
        params={"dataset_id": "D03"},
        files={"file": ("broken.png", b"this-is-not-a-real-image", "image/png")},
    )
    assert r.status_code in (400, 422)
    # 服务没有因为坏图崩溃，健康检查仍正常。
    assert client.get("/api/health").status_code == 200


def test_d01_unified_returns_501_not_fake(client):
    r = client.post(
        "/api/v1/vision/inspect",
        params={"dataset_id": "D01"},
        files={"file": ("x.png", _png_bytes(), "image/png")},
    )
    assert r.status_code == 501
    assert "error" in r.json()


def test_api_d03_path_unified_inspect(client, tmp_path):
    img_path = tmp_path / "cast.png"
    Image.new("RGB", (32, 32), (10, 10, 10)).save(img_path)
    r = client.post("/api/v1/vision/inspect/path", json={
        "dataset_id": "D03", "input_path": str(img_path), "case_id": "C1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sample_id"] == "C1"
    assert body["inspection_result"]["status"] == "NG"
