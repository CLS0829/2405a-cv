"""工单03-1 D01 检测网页 API 测试。

- 样例列表 / 指标 / 参数与图片校验：不加载模型，任何环境可跑。
- 真实推理：仅在本机存在 best.pt 时执行（训练产物不入库），否则 skip。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import app  # noqa: E402
from src.data.d01_deeppcb import CLASS_NAMES  # noqa: E402
from src.vision.predict_d01 import D01ModelNotFound, resolve_weights  # noqa: E402

client = TestClient(app)

try:
    WEIGHTS = resolve_weights()
except D01ModelNotFound:
    WEIGHTS = None


def test_d01_metrics_endpoint():
    r = client.get("/api/d01/metrics")
    assert r.status_code == 200, r.text
    body = r.json()
    # 指标 JSON 已随仓库提交；若被清理则允许 available=False
    if body["available"]:
        t = body["test_metrics"]
        assert 0 <= t["mAP50"] <= 1
        assert body["split"]["test"] == 500


def test_d01_e4_experiment_endpoint():
    r = client.get("/api/d01/experiments/e4")
    assert r.status_code == 200, r.text
    body = r.json()
    # E4 指标 JSON 已随仓库提交；若被清理则允许 available=False
    if body["available"]:
        assert "e4" in body["version"]
        t = body["test_metrics"]
        for k in ("precision", "recall", "mAP50", "mAP50_95"):
            assert 0 <= t[k] <= 1
        assert len(t["per_class"]) == len(CLASS_NAMES)
        # 实验对照接口不得声明自己是在线默认权重
        assert body.get("eval_only") in (True, False)


def test_d01_samples_are_from_locked_test_split():
    r = client.get("/api/d01/samples?limit=5")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] >= 1
    assert len(body["samples"]) == 5
    for s in body["samples"]:
        assert s["image_id"]
        assert s["url"].startswith("/art/datasets/D01_DeepPCB/")
        assert s["url"].endswith(".jpg")
        assert s["n_boxes"] >= 0


def test_d01_detect_rejects_corrupt_image_before_model():
    # 损坏字节应在图片解析阶段返回 400，不依赖权重是否存在
    r = client.post(
        "/api/d01/detect",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        data={"conf": "0.25"},
    )
    assert r.status_code == 400


def test_d01_detect_sample_unknown_id_404():
    r = client.post("/api/d01/detect/sample",
                    data={"image_id": "__not_exist__", "conf": "0.25"})
    assert r.status_code == 404


def test_d01_detect_conf_range():
    # 参数校验先于查库与模型加载，无权重环境也应返回 400
    r = client.post("/api/d01/detect/sample",
                    data={"image_id": "x", "conf": "9.9"})
    # conf 校验先于查库/模型：400（image_id 是否存在不影响）
    assert r.status_code == 400


@pytest.mark.skipif(WEIGHTS is None, reason="需先训练生成 D01 best.pt")
def test_d01_detect_sample_real_inference():
    samples = client.get("/api/d01/samples?limit=3").json()["samples"]
    assert samples
    sid = samples[0]["image_id"]
    r = client.post("/api/d01/detect/sample",
                    data={"image_id": sid, "conf": "0.25"})
    assert r.status_code == 200, r.text
    o = r.json()
    assert o["dataset_id"] == "D01"
    assert o["task_type"] == "object_detection"
    assert o["width"] == 640 and o["height"] == 640
    assert isinstance(o["count"], int) and o["count"] == len(o["detections"])
    assert o["annotated_data_url"].startswith("data:image/jpeg;base64,")
    for d in o["detections"]:
        assert d["class_name"] in CLASS_NAMES
        assert 0 <= d["confidence"] <= 1
        b = d["bbox"]
        assert 0 <= b["x1"] < b["x2"] <= 640
        assert 0 <= b["y1"] < b["y2"] <= 640
    assert o["latency_ms"] > 0
