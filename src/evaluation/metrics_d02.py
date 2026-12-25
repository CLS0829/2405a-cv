"""D02 异常检测指标：Image AUROC、Pixel AUROC、AUPRO 与定位 IoU。

不依赖额外异常检测库：
- AUROC 直接用 sklearn；
- AUPRO 按 MVTec 思路自行实现“逐连通域重叠率(PRO)随全局 FPR 曲线积分”，
  在固定评测分辨率（224x224）上计算，属于可复算的教学实现，
  与 MVTec 官方在原始分辨率、连续 FPR 积分的数值可能存在小幅差异，报告中注明。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores, dtype=float)))


def pixel_auroc(anomaly_maps: Sequence[np.ndarray],
                gt_masks: Sequence[np.ndarray]) -> Optional[float]:
    """把所有像素展平计算像素级 AUROC（异常像素=1）。"""
    y = np.concatenate([m.ravel().astype(np.uint8) for m in gt_masks])
    s = np.concatenate([a.ravel().astype(np.float64) for a in anomaly_maps])
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """二值区域 IoU；两边都为空（正常图且无预测区域）时定义为 1.0。"""
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def _gt_regions(gt_mask: np.ndarray) -> List[np.ndarray]:
    """把一张 Mask 拆成若干独立缺陷连通域，返回每个域的布尔数组。"""
    from scipy import ndimage

    lab, n = ndimage.label(gt_mask.astype(bool))
    if n == 0:
        return []
    return [lab == i for i in range(1, n + 1)]


def aupro_score(anomaly_maps: Sequence[np.ndarray],
                gt_masks: Sequence[np.ndarray],
                n_thresholds: int = 40,
                fpr_limit: float = 0.3,
                seed: int = 42) -> Tuple[Optional[float], List[Tuple[float, float]]]:
    """计算 FPR<=fpr_limit 区间的归一化 PRO 积分（AUPRO）。

    返回 (aupro, 曲线点[(fpr, pro), ...])。没有任何缺陷区域时返回 (None, [])。
    """
    # 预拆分连通域，避免每个阈值重复 label
    per_image_regions = [_gt_regions(m) for m in gt_masks]
    has_region = any(regs for regs in per_image_regions)
    if not has_region:
        return None, []

    neg_total = int(sum((np.asarray(m) == 0).sum() for m in gt_masks))

    # 阈值网格：在分数采样上取 0~1 分位，保证覆盖从高 FPR 到低 FPR
    rng = np.random.default_rng(seed)
    sample_parts = []
    for a in anomaly_maps:
        flat = a.ravel()
        step = max(1, flat.size // 20000)
        sample_parts.append(flat[::step])
    sample = np.concatenate(sample_parts)
    quantiles = np.linspace(0.0, 1.0, n_thresholds)
    thresholds = np.unique(np.quantile(sample, quantiles))

    curve: List[Tuple[float, float]] = []
    for thr in thresholds:
        fp = 0
        overlaps: List[float] = []
        for am, gm, regions in zip(anomaly_maps, gt_masks, per_image_regions):
            pred = am >= thr
            if neg_total:
                fp += int(np.logical_and(pred, gm == 0).sum())
            for region in regions:
                area = int(region.sum())
                if area:
                    overlaps.append(float(np.logical_and(pred, region).sum()) / area)
        fpr = fp / max(1, neg_total)
        pro = float(np.mean(overlaps)) if overlaps else 0.0
        curve.append((fpr, pro))

    curve.sort(key=lambda x: x[0])
    fpr_arr = np.asarray([c[0] for c in curve], dtype=float)
    pro_arr = np.asarray([c[1] for c in curve], dtype=float)

    # 补原点：阈值极高时 FPR=0、PRO=0
    if fpr_arr[0] > 0:
        fpr_arr = np.concatenate([[0.0], fpr_arr])
        pro_arr = np.concatenate([[0.0], pro_arr])

    keep = fpr_arr <= fpr_limit
    if keep.sum() < 2:
        return None, list(zip(fpr_arr.tolist(), pro_arr.tolist()))

    fx, py = fpr_arr[keep], pro_arr[keep]
    area = float(np.trapezoid(py, fx)) if hasattr(np, "trapezoid") else float(np.trapz(py, fx))
    # 若实际最大 FPR 不足 fpr_limit，按实际区间归一化并在报告说明
    denom = min(fpr_limit, float(fx.max())) if fx.max() > 0 else fpr_limit
    return float(area / denom), list(zip(fx.tolist(), py.tolist()))
