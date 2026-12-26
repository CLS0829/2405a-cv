"""D03 NG 阈值选择（只允许使用验证集概率）。

工单03-1 任务3要求提升 NG Recall/F1，但**禁止用测试集调参**。
因此把阈值扫描做成纯函数：输入只能是验证集 y_true 与 ng_prob，
测试集仅在阈值锁定后评估一次。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def metrics_at_threshold(y_true, ng_prob, threshold: float) -> dict:
    """按 NG 概率阈值给出二分类指标（NG=正类 1）。"""
    y_true = np.asarray(y_true).astype(int)
    ng_prob = np.asarray(ng_prob, dtype=float)
    y_pred = (ng_prob >= float(threshold)).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float((y_pred == y_true).mean()),
        "precision_NG": float(precision_score(y_true, y_pred, pos_label=1,
                                              zero_division=0)),
        "recall_NG": float(recall_score(y_true, y_pred, pos_label=1,
                                        zero_division=0)),
        "f1_NG": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "pred_ng_count": int(y_pred.sum()),
    }


def scan_thresholds(y_true, ng_prob,
                    thresholds: Iterable[float] | None = None) -> list[dict]:
    """扫描一组阈值，返回每个阈值的指标（按阈值升序）。"""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 19), 3)
    return [metrics_at_threshold(y_true, ng_prob, t) for t in thresholds]


def best_f1_threshold(y_true, ng_prob,
                      thresholds: Iterable[float] | None = None) -> dict:
    """在验证集上选 F1 最大的阈值；F1 并列时取更高阈值（更保守、误报更少）。"""
    rows = scan_thresholds(y_true, ng_prob, thresholds)
    best = max(rows, key=lambda r: (r["f1_NG"], r["threshold"]))
    return {"selected_by": "val_f1", **best, "candidates": rows}


def max_recall_with_precision_floor(
        y_true, ng_prob, min_precision: float = 0.99,
        thresholds: Iterable[float] | None = None) -> dict | None:
    """在验证集 precision_NG >= min_precision 的阈值中，选 recall 最大者。

    若没有任何阈值满足精度下限，返回 None，由调用方决定是否放宽约束；
    不允许静默返回一个不达标的阈值。
    """
    rows = scan_thresholds(y_true, ng_prob, thresholds)
    eligible = [r for r in rows if r["precision_NG"] + 1e-12 >= min_precision]
    if not eligible:
        return None
    best = max(eligible, key=lambda r: (r["recall_NG"], -r["threshold"]))
    return {"selected_by": f"val_recall_max_with_precision>={min_precision}",
            **best, "candidates": rows}
