"""D03 验证集阈值选择纯函数测试（禁止用测试集调参的配套工具）。"""
import numpy as np

from src.evaluation.d03_threshold import (
    best_f1_threshold, max_recall_with_precision_floor, metrics_at_threshold,
    scan_thresholds)


def test_metrics_at_perfect_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    m = metrics_at_threshold(y, p, 0.5)
    assert m["precision_NG"] == 1.0
    assert m["recall_NG"] == 1.0
    assert m["f1_NG"] == 1.0
    assert m["pred_ng_count"] == 2


def test_scan_is_ordered_and_contains_threshold():
    y = [0, 1]
    p = [0.2, 0.8]
    rows = scan_thresholds(y, p, thresholds=[0.3, 0.5, 0.7])
    assert [r["threshold"] for r in rows] == [0.3, 0.5, 0.7]
    assert all("f1_NG" in r for r in rows)


def test_best_f1_threshold_separates():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    best = best_f1_threshold(y, p)
    # 阈值区间 (0.3, 0.7] 均可完美分类；并列时取最高阈值，故上界含 0.7。
    assert 0.3 < best["threshold"] <= 0.7
    assert best["f1_NG"] == 1.0
    assert len(best["candidates"]) >= 3


def test_precision_floor_returns_none_when_impossible():
    # 正类概率整体低于负类，任何阈值都无法在高召回时满足精度下限；
    # 极端精度下限 1.0 在存在重叠时可能没有候选，函数应返回 None 而非造假。
    y = np.array([0, 0, 1, 1])
    p = np.array([0.9, 0.9, 0.1, 0.1])
    result = max_recall_with_precision_floor(y, p, min_precision=0.99)
    # 高阈值下预测 NG 数为 0，precision 按 zero_division=0 记 0，不满足；
    # 因此应为 None。
    assert result is None


def test_precision_floor_selects_recall_max():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.05, 0.45, 0.55, 0.8, 0.95])
    result = max_recall_with_precision_floor(y, p, min_precision=0.99)
    assert result is not None
    assert result["precision_NG"] >= 0.99
    assert result["recall_NG"] >= 0.66
