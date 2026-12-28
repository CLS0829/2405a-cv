"""音频检测指标（任务2/3/4）。

所有指标都基于模型真实输出的分数与真实标签计算，不允许填占位数字。
异常类固定为 label=1；正常误报率 FPR = FP/(FP+TN)，是工单重点关注项。
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def threshold_from_normal_val(val_scores: Sequence[float], quantile: float = 0.99) -> float:
    """只用“正常验证集”分数定阈值：把正常误报预算控制在约 1-quantile。

    不允许在 source/target 测试集上挑阈值（那会造成测试信息泄漏）。
    """
    s = np.asarray(list(val_scores), dtype=np.float64)
    if s.size == 0:
        raise ValueError("正常验证集为空，无法确定阈值")
    return float(np.quantile(s, quantile))


def evaluate_scores(labels: Sequence[int], scores: Sequence[float], threshold: float) -> Dict:
    """给定标签、连续异常分数和阈值，计算完整指标与混淆矩阵。"""
    y = np.asarray(list(labels), dtype=int)
    s = np.asarray(list(scores), dtype=np.float64)
    if y.size == 0:
        raise ValueError("评估样本为空")

    pred = (s >= threshold).astype(int)
    # 标签可能在某个噪声档只有一类，AUC 无法定义时返回 None 而不是编造
    try:
        auroc = float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else None
    except ValueError:
        auroc = None
    try:
        auprc = float(average_precision_score(y, s)) if len(set(y.tolist())) > 1 else None
    except ValueError:
        auprc = None

    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr_normal = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / max(1, (tp + tn + fp + fn))

    return {
        "n": int(y.size),
        "n_anomaly": int(y.sum()),
        "threshold": float(threshold),
        "auroc": auroc,
        "auprc": auprc,
        "precision_anomaly": float(precision),
        "recall_anomaly": float(recall),
        "f1": float(f1),
        "normal_false_positive_rate": float(fpr_normal),
        "accuracy": float(accuracy),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def roc_curve_points(labels: Sequence[int], scores: Sequence[float]):
    """返回 ROC 曲线点，供前端/报告画图；只有一类时返回 None。"""
    y = np.asarray(list(labels), dtype=int)
    s = np.asarray(list(scores), dtype=np.float64)
    if len(set(y.tolist())) < 2:
        return None
    fpr, tpr, thr = roc_curve(y, s)
    # 抽稀到最多 300 点，避免 JSON 过大
    idx = np.linspace(0, len(fpr) - 1, min(300, len(fpr))).astype(int)
    return {
        "fpr": [float(v) for v in fpr[idx]],
        "tpr": [float(v) for v in tpr[idx]],
    }
