"""工单05-03 固定测试集/指标/阈值校准/TTA/版本追溯测试（TC05-009~013）。

不加载 GPU 权重：真实推理由 scripts/eval 在固定集上运行并落报告，
这里用构造数据验证评测算法与版本关联逻辑的正确性。
"""
from __future__ import annotations

import json

import pandas as pd

from src.evaluation.d03_iteration import (
    average_probabilities, build_manifest, calibrate_threshold,
    compare_before_after, fingerprint_rows, metrics_at,
    append_iteration_record, load_iterations, FIXED_SET_ID,
)


def _clean_csv(path):
    pd.DataFrame([
        {"path": "datasets/a.jpeg", "label": "OK", "label_idx": 0, "md5": "m1",
         "corrupt": False},
        {"path": "datasets/b.jpeg", "label": "NG", "label_idx": 1, "md5": "m2",
         "corrupt": False},
        {"path": "datasets/c.jpeg", "label": "NG", "label_idx": 1, "md5": "m3",
         "corrupt": True},  # 损坏剔除
        {"path": "datasets/d.jpeg", "label": "X", "label_idx": 9, "md5": "m4",
         "corrupt": False},  # 非法标签剔除
    ]).to_csv(path, index=False)


def test_fixed_manifest_filters_and_fingerprint(tmp_path):
    # TC05-009 固定测试集加载：样本/标签正确、指纹稳定
    csv = tmp_path / "test_clean.csv"
    _clean_csv(csv)
    samples, fp, stats = build_manifest(csv)
    assert stats["total"] == 2 and stats["OK"] == 1 and stats["NG"] == 1
    assert len(fp) == 16
    assert fingerprint_rows(samples) == fp  # 稳定
    samples2, fp2, _ = build_manifest(csv)
    assert fp2 == fp
    samples[0]["md5"] = "changed"
    assert fingerprint_rows(samples) != fp  # 内容变化指纹变化


def test_metrics_perfect_and_confusion():
    m = metrics_at([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert m["accuracy"] == 1.0 and m["f1_NG"] == 1.0
    assert m["FP"] == 0 and m["FN"] == 0
    m2 = metrics_at([0, 1], [0.9, 0.1], 0.5)  # 全错
    assert m2["FP"] == 1 and m2["FN"] == 1 and m2["accuracy"] == 0.0


def test_threshold_calibration_on_validation_only():
    # 可分数据：阈值在较宽区间都最优；校准应返回阈值与指标
    y = [0] * 50 + [1] * 50
    p = [0.05] * 50 + [0.95] * 50
    cal = calibrate_threshold(y, p)
    assert 0.05 < cal["best_threshold"] < 0.95
    assert cal["best"]["f1_NG"] == 1.0
    # 高召回约束：极端情况下也给出结果并标注是否满足
    cal2 = calibrate_threshold(y, p, min_recall=0.99)
    assert "satisfied" in cal2["constraint"]


def test_average_probabilities_tta():
    out = average_probabilities([[0.7, 0.3], [0.5, 0.5]])
    assert abs(sum(out) - 1.0) < 1e-9
    assert abs(out[1] - 0.4) < 1e-9
    try:
        average_probabilities([])
        assert False, "空输入应报错"
    except ValueError:
        pass


def test_compare_before_after_delta():
    before = {"f1_NG": 0.90, "FN": 5, "latency_ms_mean": 4.0}
    after = {"f1_NG": 0.92, "FN": 3, "latency_ms_mean": 2.4}
    d = compare_before_after(before, after)
    assert d["delta"]["f1_NG"] == pytest_approx(0.02)
    assert d["delta"]["FN"] == -2
    assert d["delta"]["latency_ms_mean"] == -1.6


def pytest_approx(v):
    import pytest
    return pytest.approx(v, abs=1e-6)


def test_iteration_version_traceability(tmp_path):
    # TC05-013：模型/代码/测试集版本可关联追溯
    reg = tmp_path / "iteration_registry.jsonl"
    append_iteration_record(reg, {
        "domain": "D03",
        "weight_version_before": "resnet18-d03-v0.1.0",
        "weight_version_after": "resnet18-d03-v0.1.0+batch64",
        "code_git": {"short": "abc1234", "branch": "feature/05"},
        "fixed_set": {"id": FIXED_SET_ID, "fingerprint": "fp123", "total": 651},
        "metrics_before": {"f1_NG": 0.9967},
        "metrics_after": {"f1_NG": 0.9967},
    })
    rows = load_iterations(reg)
    assert len(rows) == 1
    rec = rows[0]
    assert rec["code_git"]["short"] == "abc1234"
    assert rec["fixed_set"]["fingerprint"] == "fp123"
    assert rec["weight_version_before"] != rec["weight_version_after"]
    # JSONL 可被标准解析
    json.loads(reg.read_text(encoding="utf-8").splitlines()[0])
