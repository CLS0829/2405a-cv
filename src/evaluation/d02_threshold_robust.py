"""D02 正常阈值校准的稳健性分析（工单03-1 E3，可选增强）。

E2 的真实结论：每类正常 val 只有 31/48 张，图像阈值取 q=0.99 时接近最大值，
记忆库采样种子变化会让阈值明显抖动（screw 约 2.21~2.40），进而让召回波动。

本模块只做**正常侧**的阈值不确定性量化，帮助在报告中给出“阈值波动带”而不是
单个精确阈值：

- 经验尾部样本数、Wilks 非参数容忍限所需样本量；
- 正常分数高分位的 bootstrap 置信区间（仅重采样正常 val）；
- 跨采样种子/分辨率的阈值波动带（mean/std/min/max/CV）。

诚信边界：
- 所有函数输入都只有**正常校准分数**，不接收 test/Golden 标签，也不接收异常
  样本分数；因此这里无法、也不尝试按召回/F1 选阈值。
- 在“只有正常 val、没有独立异常验证集”的前提下，bootstrap 上界等保守阈值
  只会降低误报风险、通常会进一步降低召回，不能被包装成“召回优化”。
- 若要按召回选阈值，必须另建带真实（或明确标注 synthetic）异常标签的独立
  验证集；严禁用 test/Golden 结果回头调阈值。
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

# 经验规则：q 分位之外期望至少有 5 个样本，否则认为高分位估计不稳定。
MIN_EXPECTED_TAIL = 5.0
# 阈值与最大值相对间距小于该值时，认为 q 分位几乎由最大值决定。
NEAR_MAX_REL_GAP = 1e-3


def expected_tail_count(n: int, quantile: float) -> float:
    """n 个正常样本中，q 分位之上的期望样本数 n*(1-q)。"""
    n = int(n)
    if n < 0:
        raise ValueError("n 不能为负")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile 必须在 (0,1) 内")
    return n * (1.0 - quantile)


def wilks_min_sample_size(coverage: float = 0.99,
                          confidence: float = 0.95) -> int:
    """单侧非参数容忍限（用样本最大值作阈值）达到目标覆盖/置信所需样本量。

    经典 Wilks 结论：若用 n 个正常样本的最大值作为“至少覆盖总体 coverage
    比例”的单侧容忍限，置信度至少为 confidence，则需满足
        1 - coverage**n >= confidence
    即 n >= ln(1-confidence) / ln(coverage)，向上取整。

    例：coverage=0.99、confidence=0.95 时约需 299 个独立正常样本；
    这说明每类 31/48 张 val 远不足以稳定支撑 99% 高分位阈值。
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage 必须在 (0,1) 内")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence 必须在 (0,1) 内")
    n = math.log(1.0 - confidence) / math.log(coverage)
    return int(math.ceil(n - 1e-12))


def quantile_threshold(scores: Sequence[float], quantile: float) -> float:
    """与训练校准一致的线性插值分位数阈值（np.quantile 默认 linear）。"""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("scores 为空，无法计算阈值")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile 必须在 (0,1) 内")
    return float(np.quantile(arr, quantile))


def bootstrap_quantile_ci(scores: Sequence[float],
                          quantile: float = 0.99,
                          n_boot: int = 2000,
                          seed: int = 20261226,
                          ci: float = 0.95) -> Dict[str, float]:
    """对正常分数的 q 分位做 bootstrap，返回点估计与百分位置信区间。

    注意：bootstrap 只能刻画“现有正常样本重采样”的波动，不能弥补尾部样本
    本身不足（n=31 时重采样仍只有同一个最大值），因此必须与
    `wilks_min_sample_size` / `calibration_warnings` 一起解读。
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("scores 为空")
    if n_boot <= 0:
        raise ValueError("n_boot 必须为正整数")
    alpha = (1.0 - ci) / 2.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_q = np.quantile(arr[idx], quantile, axis=1)
    point = float(np.quantile(arr, quantile))
    lo, hi = np.percentile(boot_q, [100 * alpha, 100 * (1 - alpha)])
    return {
        "n": int(n),
        "quantile": float(quantile),
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_std": float(np.std(boot_q, ddof=1)) if n_boot > 1 else 0.0,
        "ci_level": float(ci),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def calibration_warnings(n: int, quantile: float,
                         threshold: float, score_max: float) -> List[str]:
    """根据样本量与阈值-最大值间距，给出可读的校准风险提示（仅正常侧）。"""
    warnings: List[str] = []
    tail = expected_tail_count(n, quantile)
    if tail < MIN_EXPECTED_TAIL:
        warnings.append(
            f"q={quantile} 之外期望尾部样本仅 {tail:.2f} 个（<{MIN_EXPECTED_TAIL:g}），"
            "高分位阈值在小样本下不稳定，建议扩大独立正常校准集或采用 OOF/交叉验证扩样。")
    if tail <= 1.0:
        warnings.append(
            "期望尾部样本不超过 1 个，q 分位基本由最大值及其紧邻次序统计量决定，"
            "单张极端正常图即可明显移动阈值。")
    denom = abs(float(score_max)) + 1e-12
    rel_gap = abs(float(score_max) - float(threshold)) / denom
    if rel_gap < NEAR_MAX_REL_GAP:
        warnings.append(
            f"阈值 {threshold:.4f} 与正常最高分 {score_max:.4f} 几乎重合"
            f"（相对间距 {rel_gap:.2e}），阈值缺乏尾部余量，跨采样种子易抖动。")
    need = wilks_min_sample_size(coverage=quantile, confidence=0.95)
    if n < need:
        warnings.append(
            f"若要以 95% 置信把最大值/高分位作为覆盖 {quantile:.0%} 正常总体的"
            f"单侧容忍限，Wilks 至少约需 {need} 个独立正常样本，当前 n={n}。")
    return warnings


def robust_normal_threshold(scores: Sequence[float],
                           method: str = "quantile",
                           quantile: float = 0.99,
                           n_boot: int = 2000,
                           seed: int = 20261226) -> Dict[str, object]:
    """在**不使用任何异常标签**的前提下给出可选的正常侧阈值估计。

    method:
      - "quantile"：与基线一致的经验 q 分位；
      - "max"：直接取正常最大值（最保守的经验容忍限）；
      - "bootstrap_upper"：取 q 分位 bootstrap 置信区间上界（保守，可能进一步
        提高阈值、降低召回，仅用于风险敏感性分析，不代表更优工作点）。
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("scores 为空")
    score_max = float(arr.max())
    n = arr.size

    if method == "quantile":
        thr = quantile_threshold(arr, quantile)
        extra: Dict[str, object] = {}
    elif method == "max":
        thr = score_max
        extra = {"note": "经验最大值阈值，对当前正常样本零误报，但对未见正常变化最敏感。"}
    elif method == "bootstrap_upper":
        ci = bootstrap_quantile_ci(arr, quantile, n_boot=n_boot, seed=seed)
        thr = float(ci["ci_high"])
        extra = {"bootstrap": ci,
                 "note": "bootstrap 上分位为保守正常阈值，可能提高漏检，不能据此宣称召回提升。"}
    else:
        raise ValueError(f"未知 method={method}，可选 quantile/max/bootstrap_upper")

    return {
        "method": method,
        "threshold": float(thr),
        "n": int(n),
        "quantile": float(quantile),
        "score_max": score_max,
        "warnings": calibration_warnings(n, quantile, thr, score_max),
        **extra,
    }


def aggregate_threshold_bands(
        records: Iterable[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    """按 (image_size, category) 聚合多个模型版本的图像阈值波动带。

    每条 record 形如：
        {"version": str, "image_size": int, "category": str,
         "threshold": float, "sample_seed": int|None}
    返回 band：mean/std/min/max/range/cv 与逐版本取值。
    """
    groups: Dict[str, List[Dict[str, object]]] = {}
    for r in records:
        key = f"{int(r['image_size'])}|{r['category']}"
        groups.setdefault(key, []).append(r)

    bands: Dict[str, Dict[str, object]] = {}
    for key, items in groups.items():
        vals = np.asarray([float(x["threshold"]) for x in items], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        image_size, category = key.split("|", 1)
        bands[key] = {
            "image_size": int(image_size),
            "category": category,
            "n_versions": int(vals.size),
            "mean": mean,
            "std": std,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "range": float(vals.max() - vals.min()),
            "cv": float(std / mean) if abs(mean) > 1e-12 else None,
            "values": {str(x["version"]): float(x["threshold"]) for x in items},
            "sample_seeds": [x.get("sample_seed") for x in items],
        }
    return bands
