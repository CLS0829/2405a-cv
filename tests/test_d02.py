"""D02 MVTec 基线的无权重单元测试。

覆盖：
- 评测指标已知答案（Image/Pixel AUROC、IoU、AUPRO 边界）；
- Golden 分层配额分配函数；
- 像素 Mask 缩放对齐；
- PatchCore 暴力 1-NN 距离；
- API：D02 数据集/Golden/评测同步、路径推理（桩替换真实模型）、参数校验。

不加载 WideResNet 与 234MB 记忆库，全部用合成数据或函数桩，可在无 GPU 下快速运行。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

# 单独运行本文件时也把数据库指向临时文件；若 test_api 已先导入 db，则沿用其测试库。
os.environ.setdefault(
    "QC_MVP_DB", str(Path(tempfile.gettempdir()) / "qc_mvp_test_d02.db"))

from fastapi.testclient import TestClient  # noqa: E402

from src.api import main  # noqa: E402
from src.data.build_golden_d02 import _alloc_by_ratio, stratified_sample  # noqa: E402
from src.evaluation.metrics_d02 import (aupro_score, binary_iou, image_auroc,
                                       pixel_auroc)  # noqa: E402
from src.vision.d02_dataset import load_mask  # noqa: E402
from src.vision.patchcore_d02 import PatchCore  # noqa: E402


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def test_image_auroc_perfect_and_single_class():
    assert image_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    # 只有一个类别时无法定义 AUROC，返回 None 而不是抛异常
    assert image_auroc([0.1, 0.2], [0, 0]) is None


def test_pixel_auroc_perfect_separation():
    gt = [np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8)]
    gt[0][2:5, 2:5] = 1
    score = [np.zeros((8, 8)), np.zeros((8, 8))]
    score[0][2:5, 2:5] = 1.0
    assert pixel_auroc(score, gt) == pytest.approx(1.0)


def test_binary_iou_known_values():
    a = np.zeros((4, 4), dtype=np.uint8)
    b = np.zeros((4, 4), dtype=np.uint8)
    assert binary_iou(a, b) == 1.0  # 两边都空，定义为 1
    a[0:2, 0:2] = 1
    assert binary_iou(a, b) == 0.0  # 无交集
    b[0:2, 0:2] = 1
    assert binary_iou(a, b) == 1.0  # 完全重合
    b[0:2, 2:4] = 1  # 并集 8、交集 4
    assert binary_iou(a, b) == pytest.approx(4 / 8)


def test_aupro_without_regions_is_none():
    maps = [np.zeros((8, 8))]
    masks = [np.zeros((8, 8), dtype=np.uint8)]
    val, curve = aupro_score(maps, masks)
    assert val is None and curve == []


def test_aupro_returns_bounded_value():
    rng = np.random.default_rng(0)
    gt = np.zeros((24, 24), dtype=np.uint8)
    gt[8:14, 8:14] = 1
    am = rng.random((24, 24)) * 0.3
    am[8:14, 8:14] += 0.6  # 缺陷区分数整体更高
    val, _ = aupro_score([am], [gt])
    assert val is not None and 0.0 <= val <= 1.0


# --------------------------------------------------------------------------- #
# Golden 分层抽样
# --------------------------------------------------------------------------- #
def test_alloc_by_ratio_respects_total_and_capacity():
    alloc = _alloc_by_ratio({"a": 30, "b": 10}, 20)
    assert sum(alloc.values()) == 20
    assert alloc["a"] == 15 and alloc["b"] == 5
    # 容量不足时不超抽
    small = _alloc_by_ratio({"a": 2, "b": 100}, 50)
    assert small["a"] <= 2 and sum(small.values()) == 50


def test_stratified_sample_is_deterministic_and_proportional():
    df = pd.DataFrame({"cat": ["a"] * 30 + ["b"] * 10,
                       "v": list(range(40))})
    out1 = stratified_sample(df, 20, "cat", seed=42)
    out2 = stratified_sample(df, 20, "cat", seed=42)
    assert len(out1) == 20
    assert out1.index.is_unique
    assert (out1["cat"] == "a").sum() == 15
    # 固定种子可复现
    assert out1["v"].tolist() == out2["v"].tolist()


# --------------------------------------------------------------------------- #
# Mask 缩放对齐（最近邻，不产生插值灰边）
# --------------------------------------------------------------------------- #
def test_load_mask_nearest_alignment(tmp_path):
    p = tmp_path / "m.png"
    m = Image.new("L", (10, 10), 0)
    for y in range(3, 7):
        for x in range(3, 7):
            m.putpixel((x, y), 255)
    m.save(p)

    mask = load_mask(str(p), image_size=224, threshold=127)
    assert mask.shape == (224, 224)
    assert mask.dtype == np.uint8
    assert mask[112, 112] == 1          # 中心缺陷区
    assert mask[0, 0] == 0              # 角落背景
    assert 0.02 < float(mask.mean()) < 0.30

    # 正常样本无 Mask：返回全 0，而不是报错
    empty = load_mask("", image_size=224)
    assert empty.shape == (224, 224) and empty.sum() == 0


# --------------------------------------------------------------------------- #
# PatchCore 1-NN 暴力距离（不加载骨干/记忆库文件）
# --------------------------------------------------------------------------- #
def test_knn_min_dist():
    torch = pytest.importorskip("torch")
    bank = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    q = torch.tensor([[1.0, 0.0], [10.0, 1.0], [0.0, 0.0]])
    d = PatchCore._knn_min_dist(q, bank)
    assert d[0].item() == pytest.approx(1.0, abs=1e-3)
    assert d[1].item() == pytest.approx(1.0, abs=1e-3)
    assert d[2].item() == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# API 契约（模型用桩，不触发 234MB 加载）
# --------------------------------------------------------------------------- #
class _FakeD02:
    model_version = "patchcore-d02-test"

    def predict_pil_with_map(self, image, category):
        assert category in ("bottle", "screw")
        out = {
            "dataset_id": "D02",
            "model_version": self.model_version,
            "category": category,
            "label": "normal",
            "label_idx": 0,
            "anomaly_score": 1.23,
            "threshold_image": 2.0,
            "latency_ms": 3.1,
        }
        return out, np.zeros((32, 32), dtype=np.float32)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "_run_batch", lambda *a, **k: None)
    with TestClient(main.app) as c:
        yield c


def test_run_stem_parser_supports_d02():
    parsed = main._parse_run_stem(
        "D02_golden_patchcore-d02-v0.1.0_20261225_134303")
    assert parsed == ("D02", "golden", "patchcore-d02-v0.1.0", "20261225_134303")


def test_d02_dataset_and_golden_synced(client):
    ds = client.get("/api/datasets").json()
    d02 = next(x for x in ds if x["dataset_id"] == "D02")
    assert d02["status"] == "ready"
    assert d02["stats_json"]["total_images"] == 772

    g = client.get("/api/golden/D02")
    assert g.status_code == 200
    body = g.json()
    assert body["total"] == 100
    cov = body["meta"]["gt_coverage"]
    assert cov["GT05_normal"] > 0 and cov["GT06_local_defect"] > 0
    assert cov["GT07_tiny_defect"] > 0


def test_d02_evaluation_metrics_synced(client):
    rows = client.get("/api/evaluations", params={"dataset_id": "D02"}).json()
    assert rows, "启动同步应已导入真实 D02 评测 JSON"
    m = rows[0]["metrics_json"]
    assert m["image_auroc"] is not None
    assert m["pixel_auroc"] is not None and m["aupro"] is not None


def test_d02_path_predict_with_fake_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "_get_d02_predictor", lambda mv=None: _FakeD02())
    monkeypatch.setattr(
        main, "_save_d02_heatmap",
        lambda img, am: ("badcases/D02/api_runs/fake.png",
                         "/art/badcases/D02/api_runs/fake.png"))

    img_path = tmp_path / "q.png"
    Image.new("RGB", (20, 20), (120, 120, 120)).save(img_path)

    r = client.post("/api/predict/path", json={
        "dataset_id": "D02", "input_path": str(img_path), "category": "screw"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "normal"
    assert body["heatmap_url"].startswith("/art/badcases/")

    trace = client.get("/api/predictions",
                       params={"model_version": "patchcore-d02-test"}).json()
    assert any(x["dataset_id"] == "D02" for x in trace)


def test_d02_invalid_category_rejected(client, tmp_path):
    img_path = tmp_path / "q.png"
    Image.new("RGB", (8, 8)).save(img_path)
    r = client.post("/api/predict/path", json={
        "dataset_id": "D02", "input_path": str(img_path), "category": "nope"})
    assert r.status_code == 422


def test_unknown_dataset_still_501(client, tmp_path):
    img_path = tmp_path / "q.png"
    Image.new("RGB", (8, 8)).save(img_path)
    r = client.post("/api/predict/path", json={
        "dataset_id": "D01", "input_path": str(img_path)})
    assert r.status_code == 501
