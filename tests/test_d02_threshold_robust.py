"""D02 正常阈值稳健性工具测试（E3）。

这些纯函数只接收正常分数，测试也不构造任何异常/test 标签，从接口层面保证
阈值分析不依赖测试集调参。
"""
import numpy as np
import pytest

from src.evaluation.d02_threshold_robust import (
    aggregate_threshold_bands, bootstrap_quantile_ci,
    calibration_warnings, expected_tail_count, quantile_threshold,
    robust_normal_threshold, wilks_min_sample_size)


def test_expected_tail_count():
    assert expected_tail_count(48, 0.99) == pytest.approx(0.48)
    assert expected_tail_count(31, 0.99) == pytest.approx(0.31)
    with pytest.raises(ValueError):
        expected_tail_count(10, 1.5)


def test_wilks_sample_size_matches_known_value():
    # 99% 覆盖、95% 置信的单侧非参数容忍限经典样本量约为 299。
    n = wilks_min_sample_size(0.99, 0.95)
    assert n == 299
    # 样本量随覆盖/置信要求提高而单调不减。
    assert wilks_min_sample_size(0.999, 0.95) > n
    assert wilks_min_sample_size(0.99, 0.99) > n


def test_quantile_matches_numpy_linear():
    s = [1.0, 2.0, 3.0, 4.0]
    assert quantile_threshold(s, 0.99) == pytest.approx(
        float(np.quantile(np.asarray(s), 0.99)))
    with pytest.raises(ValueError):
        quantile_threshold([], 0.99)


def test_bootstrap_ci_deterministic_and_ordered():
    rng = np.random.default_rng(0)
    scores = rng.normal(1.8, 0.1, size=48)
    a = bootstrap_quantile_ci(scores, 0.99, n_boot=500, seed=7)
    b = bootstrap_quantile_ci(scores, 0.99, n_boot=500, seed=7)
    assert a["ci_low"] == pytest.approx(b["ci_low"])
    assert a["ci_high"] == pytest.approx(b["ci_high"])
    # 百分位区间有序且不越出正常分数范围；小样本下不强制包含原始点估计。
    assert float(scores.min()) - 1e-9 <= a["ci_low"] <= a["ci_high"]
    assert a["ci_high"] <= float(scores.max()) + 1e-9
    assert a["n"] == 48


def test_small_sample_warnings_fire():
    # n=31、q=.99：期望尾部 <1，且阈值贴近最大值，应给出多条告警。
    scores = np.linspace(1.7, 1.8, 31)
    thr = quantile_threshold(scores, 0.99)
    warns = calibration_warnings(31, 0.99, thr, float(scores.max()))
    text = " ".join(warns)
    assert "尾部样本" in text
    assert "Wilks" in text
    assert any("最大值" in w or "余量" in w for w in warns)


def test_large_dispersed_sample_has_no_near_max_warning():
    # 大样本且 q=.99 与最大值有明显间距时，不应误报“几乎重合”。
    body = np.random.default_rng(1).normal(1.8, 0.05, size=2000)
    scores = np.concatenate([body, [2.5]])  # 单个极端 max，.99 分位仍在主体附近
    thr = quantile_threshold(scores, 0.99)
    warns = calibration_warnings(len(scores), 0.99, thr, float(scores.max()))
    assert not any("几乎重合" in w for w in warns)


def test_robust_methods_normal_only_and_conservative_ordering():
    scores = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    q = robust_normal_threshold(scores, method="quantile", quantile=0.99)
    mx = robust_normal_threshold(scores, method="max", quantile=0.99)
    up = robust_normal_threshold(scores, method="bootstrap_upper",
                                 quantile=0.99, n_boot=300, seed=3)
    assert q["threshold"] <= mx["threshold"] + 1e-12
    # bootstrap 上界不应低于点估计（上置信界）。
    assert up["threshold"] >= up["bootstrap"]["point"] - 1e-12
    assert up["warnings"]
    with pytest.raises(ValueError):
        robust_normal_threshold(scores, method="unknown")


def test_aggregate_bands():
    records = [
        {"version": "a", "category": "screw", "image_size": 224,
         "sample_seed": 42, "threshold": 2.36},
        {"version": "b", "category": "screw", "image_size": 224,
         "sample_seed": 123, "threshold": 2.21},
        {"version": "c", "category": "screw", "image_size": 224,
         "sample_seed": 2026, "threshold": 2.30},
    ]
    bands = aggregate_threshold_bands(records)
    assert "224|screw" in bands
    b = bands["224|screw"]
    assert b["n_versions"] == 3
    assert b["min"] == pytest.approx(2.21)
    assert b["max"] == pytest.approx(2.36)
    assert b["range"] == pytest.approx(0.15)
    assert b["mean"] == pytest.approx((2.36 + 2.21 + 2.30) / 3)
    assert b["std"] > 0
    assert set(b["values"]) == {"a", "b", "c"}
