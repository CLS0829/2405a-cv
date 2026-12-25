"""工单03-1 任务4/服务化：精密测量 API 测试（不加载任何模型权重）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import app
from src.vision.measurement import render_disc_part

client = TestClient(app)


def _png_bytes(image) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def _specs():
    return [
        {
            "item": "diameter_mm",
            "geometry": "diameter",
            "reference_mm": 12.0,
            "tolerance_min_mm": 11.8,
            "tolerance_max_mm": 12.2,
        }
    ]


def test_measurement_api_ok():
    img, _ = render_disc_part(12.0, scale_mm_per_pixel=0.05, seed=1)
    resp = client.post(
        "/api/v1/measurement/measure",
        files={"file": ("disc.png", _png_bytes(img), "image/png")},
        data={
            "specs": json.dumps(_specs()),
            "scale_mm_per_pixel": "0.05",
            "data_source": "synthetic",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["task_type"] == "precision_measurement"
    assert body["data_source"] == "synthetic"
    assert body["overall_status"] == "OK"
    m = body["measurements"][0]
    assert m["status"] == "OK"
    assert m["measured_mm"] is not None
    assert m["error_abs_mm"] is not None
    assert m["unit"] == "mm"


def test_measurement_api_missing_scale_is_unknown_not_fake():
    img, _ = render_disc_part(12.0, scale_mm_per_pixel=0.05, seed=1)
    resp = client.post(
        "/api/v1/measurement/measure",
        files={"file": ("disc.png", _png_bytes(img), "image/png")},
        data={"specs": json.dumps(_specs())},
    )
    assert resp.status_code == 200
    m = resp.json()["measurements"][0]
    assert m["status"] == "UNKNOWN"
    assert m["measured_mm"] is None


def test_measurement_api_bad_image_returns_400():
    resp = client.post(
        "/api/v1/measurement/measure",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
        data={"specs": json.dumps(_specs()), "scale_mm_per_pixel": "0.05"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_IMAGE"


def test_measurement_api_bad_specs_returns_400():
    img, _ = render_disc_part(12.0, scale_mm_per_pixel=0.05, seed=1)
    resp = client.post(
        "/api/v1/measurement/measure",
        files={"file": ("disc.png", _png_bytes(img), "image/png")},
        data={"specs": "not-json", "scale_mm_per_pixel": "0.05"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_SPECS"
