"""工单03-1 D01 误检人工复核：聚合逻辑、结论存储与 API 测试。

全部使用 tmp_path 构造的小型 CSV/JSON，不加载 YOLO，也不写真实
reports/analysis/d01_fp_reviews.json（避免测试伪造人工复核记录）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api import main  # noqa: E402
from src.evaluation.d01_fp_review import (  # noqa: E402
    VERDICTS, ReviewStore, ReviewValidationError,
    aggregate_images, boxes_of_image, load_boxes, valid_image_id,
)

CSV_HEADER = (
    "image_id,kind,class_name,score,match_iou,x1,y1,x2,y2,area_px,"
    "xor_ratio,gray_corr,temp_edge_density,persistence_score"
)
CSV_ROWS = [
    "a,fp,pin-hole,0.8,,1,2,3,4,10,0.05,0.90,0.4,0.95",
    "a,fp,copper,0.4,,5,6,7,8,20,0.06,0.85,0.5,0.90",
    "a,tp,short,0.87,0.9,1,1,2,2,30,0.14,0.75,0.3,0.82",
    "a,gt,short,,,1,1,2,2,30,0.13,0.77,0.3,0.81",
    "b,gt,open,,,9,9,10,10,40,0.10,0.80,0.2,0.70",
]


# --------------------------------------------------------------------------- #
# 纯逻辑
# --------------------------------------------------------------------------- #
def test_load_boxes_converts_empty_numeric_to_none(tmp_path):
    csv_file = tmp_path / "x.csv"
    csv_file.write_text(CSV_HEADER + "\n" + "\n".join(CSV_ROWS), encoding="utf-8")
    boxes = load_boxes(csv_file)
    assert len(boxes) == 5
    gt_short = [b for b in boxes if b["kind"] == "gt" and b["class_name"] == "short"][0]
    assert gt_short["score"] is None and gt_short["match_iou"] is None
    assert gt_short["x1"] == 1.0
    fp = boxes[0]
    assert fp["persistence_score"] == 0.95 and fp["image_id"] == "a"


def test_aggregate_counts_medians_and_top_fp(tmp_path):
    csv_file = tmp_path / "x.csv"
    csv_file.write_text(CSV_HEADER + "\n" + "\n".join(CSV_ROWS), encoding="utf-8")
    agg = aggregate_images(load_boxes(csv_file))
    assert set(agg) == {"a", "b"}
    a = agg["a"]
    assert a["counts"] == {"fp": 2, "tp": 1, "gt": 1}
    assert a["fp_by_class"] == {"pin-hole": 1, "copper": 1}
    # FP persistence 中位 = (0.90, 0.95) 均值 0.925
    assert a["persistence_median"]["fp"] == 0.925
    assert a["persistence_median"]["gt"] == 0.81
    assert a["top_fp"][0]["class_name"] == "pin-hole"  # 0.95 最高
    assert len(boxes_of_image(load_boxes(csv_file), "b")) == 1


def test_valid_image_id_rejects_traversal_and_bad_chars():
    assert valid_image_id("12000593")
    assert valid_image_id("20085310_x")
    assert not valid_image_id("../etc/passwd")
    assert not valid_image_id("a/b")
    assert not valid_image_id("")


def test_review_store_upsert_update_keeps_created_at(tmp_path):
    store = ReviewStore(tmp_path / "reviews.json")
    r1 = store.upsert("a", "uncertain", "再看看", "曹力升", "batch-1")
    assert r1["created_at"] == r1["updated_at"]
    assert r1["batch_created_at"] == "batch-1"

    r2 = store.upsert("a", "model_false_positive", "确认是规则过孔", "曹力升")
    assert r2["created_at"] == r1["created_at"]      # 首次时间保留
    assert r2["updated_at"] >= r1["updated_at"]
    assert r2["verdict"] == "model_false_positive"
    assert r2["batch_created_at"] == "batch-1"      # 未传则沿用

    # 重新从磁盘加载，确认真的持久化
    assert ReviewStore(tmp_path / "reviews.json").get("a")["note"] == "确认是规则过孔"
    prog = store.progress(["a", "b"])
    assert prog == {"total": 2, "reviewed": 1,
                    "by_verdict": {v: 0 for v in VERDICTS} |
                    {"model_false_positive": 1}}


@pytest.mark.parametrize("image_id,verdict", [
    ("../x", "uncertain"),
    ("a", "not_a_verdict"),
])
def test_review_store_rejects_invalid_input(tmp_path, image_id, verdict):
    store = ReviewStore(tmp_path / "r.json")
    with pytest.raises(ReviewValidationError):
        store.upsert(image_id, verdict)


def test_review_store_rejects_overlong_note(tmp_path):
    store = ReviewStore(tmp_path / "r.json")
    with pytest.raises(ReviewValidationError):
        store.upsert("a", "uncertain", "x" * 1001)


# --------------------------------------------------------------------------- #
# API（路径全部 monkeypatch 到临时目录）
# --------------------------------------------------------------------------- #
@pytest.fixture
def client(tmp_path, monkeypatch):
    analysis_dir = tmp_path / "analysis"
    fig_dir = tmp_path / "figs"
    pred_dir = tmp_path / "pred"
    for d in (analysis_dir, fig_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    csv_file = pred_dir / "template_diff_20261228_081829.csv"
    csv_file.write_text(CSV_HEADER + "\n" + "\n".join(CSV_ROWS), encoding="utf-8")
    (fig_dir / "a_diff.jpg").write_bytes(b"fake-jpg")

    analysis_file = analysis_dir / "d01_template_diff_latest.json"
    analysis_file.write_text(
        '{"created_at":"2026-12-28T08:18:31","conf":0.25,"iou":0.33,'
        '"n_images":2,"note":"unit-test","groups":{},"csv":'
        + __import__("json").dumps(str(csv_file)) + "}",
        encoding="utf-8",
    )
    review_file = analysis_dir / "d01_fp_reviews.json"

    monkeypatch.setattr(main, "_D01_FP_ANALYSIS", analysis_file)
    monkeypatch.setattr(main, "_D01_FP_REVIEWS", review_file)
    monkeypatch.setattr(main, "_D01_FP_FIG_DIR", fig_dir)
    monkeypatch.setattr(main, "_D01_TEMPLATE_PRED_DIR", pred_dir)
    return TestClient(app=main.app)


def test_overview_aggregates_and_orders_by_fp(client):
    r = client.get("/api/d01/fp-review")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is True
    assert body["batch"]["n_images"] == 2
    assert body["progress"] == {"total": 2, "reviewed": 0,
                                "by_verdict": {v: 0 for v in VERDICTS}}
    ids = [x["image_id"] for x in body["images"]]
    assert ids == ["a", "b"]  # a FP 更多，排前
    a = body["images"][0]
    assert a["counts"]["fp"] == 2
    assert a["fig_url"].endswith("/a_diff.jpg")
    assert body["images"][1]["fig_url"] is None  # 未生成图不报错


def test_detail_returns_boxes_and_404_for_unknown(client):
    r = client.get("/api/d01/fp-review/a")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["image_id"] == "a" and len(d["boxes"]) == 4
    assert d["summary"]["counts"]["fp"] == 2
    assert d["review"] is None

    assert client.get("/api/d01/fp-review/nope").status_code == 404
    assert client.get("/api/d01/fp-review/a%2Fb").status_code in (400, 404)


def test_save_review_roundtrip_and_progress(client):
    r = client.put("/api/d01/fp-review/a", json={
        "verdict": "model_false_positive",
        "note": "规则过孔，疑似误报",
        "reviewer": "曹力升",
    })
    assert r.status_code == 200, r.text
    rec = r.json()["review"]
    assert rec["verdict"] == "model_false_positive"
    assert rec["batch_created_at"] == "2026-12-28T08:18:31"

    # 总览进度与详情回填
    ov = client.get("/api/d01/fp-review").json()
    assert ov["progress"]["reviewed"] == 1
    assert ov["progress"]["by_verdict"]["model_false_positive"] == 1
    assert ov["images"][0]["review"]["note"] == "规则过孔，疑似误报"
    detail = client.get("/api/d01/fp-review/a").json()
    assert detail["review"]["reviewer"] == "曹力升"

    # 重复提交更新而非新增
    r2 = client.put("/api/d01/fp-review/a", json={"verdict": "uncertain"})
    assert r2.status_code == 200
    assert r2.json()["review"]["created_at"] == rec["created_at"]


def test_save_review_rejects_bad_verdict_and_unknown_image(client):
    assert client.put("/api/d01/fp-review/a",
                      json={"verdict": "nope"}).status_code == 400
    assert client.put("/api/d01/fp-review/zzz",
                      json={"verdict": "uncertain"}).status_code == 404
    # 非法 image_id（非路径字符）-> 400
    assert client.put("/api/d01/fp-review/bad$id",
                      json={"verdict": "uncertain"}).status_code == 400


def test_overview_unavailable_when_batch_missing(tmp_path, monkeypatch):
    missing = tmp_path / "no.json"
    monkeypatch.setattr(main, "_D01_FP_ANALYSIS", missing)
    monkeypatch.setattr(main, "_D01_FP_REVIEWS", tmp_path / "r.json")
    c = TestClient(main.app)
    r = c.get("/api/d01/fp-review")
    assert r.status_code == 200
    assert r.json()["available"] is False
    # 批次不存在时不允许写结论
    put = c.put("/api/d01/fp-review/a", json={"verdict": "uncertain"})
    assert put.status_code == 409
