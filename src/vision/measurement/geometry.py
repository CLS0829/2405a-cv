"""几何计算、像素-毫米换算、误差与公差判定（纯函数，便于单测复算）。

所有长度内部先在像素域计算，再统一通过像素当量 ``s``（mm/px）换算为毫米：

    L_mm = L_px * s

误差定义（工单任务4 第 7 条）：

    绝对误差 E_abs = |L_meas - L_ref|
    相对误差 E_rel = E_abs / |L_ref|

公差判定：测量值落在 [min, max] 内为 OK，否则 NG；缺测量值或边界为 UNKNOWN。
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.schemas.visual_contract import (
    STATUS_NG,
    STATUS_OK,
    STATUS_UNKNOWN,
)

Point = Tuple[float, float]


def distance_px(p1: Point, p2: Point) -> float:
    """两点欧氏距离（像素）。"""
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def mm_from_px(length_px: float, scale_mm_per_pixel: Optional[float]) -> Optional[float]:
    """像素长度 -> 毫米；像素当量缺失/非法时返回 None（不编造物理尺寸）。"""
    if length_px is None or scale_mm_per_pixel is None:
        return None
    try:
        s = float(scale_mm_per_pixel)
        v = float(length_px) * s
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s) or s <= 0 or not math.isfinite(v):
        return None
    return v


def absolute_error_mm(measured_mm: Optional[float],
                      reference_mm: Optional[float]) -> Optional[float]:
    """绝对误差 = |测量值 - 标准值|；任一缺失返回 None。"""
    if measured_mm is None or reference_mm is None:
        return None
    return abs(float(measured_mm) - float(reference_mm))


def signed_deviation_mm(measured_mm: Optional[float],
                        reference_mm: Optional[float]) -> Optional[float]:
    """带符号偏差 = 测量值 - 标准值（正=偏大，负=偏小），用于说明超差方向。"""
    if measured_mm is None or reference_mm is None:
        return None
    return float(measured_mm) - float(reference_mm)


def relative_error(error_abs_mm: Optional[float],
                   reference_mm: Optional[float]) -> Optional[float]:
    """相对误差 = 绝对误差 / |标准值|；标准值为 0 或缺失时返回 None。"""
    if error_abs_mm is None or reference_mm is None:
        return None
    denom = abs(float(reference_mm))
    if denom <= 0:
        return None
    return float(error_abs_mm) / denom


def judge_tolerance(measured_mm: Optional[float],
                    tol_min_mm: Optional[float],
                    tol_max_mm: Optional[float]) -> str:
    """按公差上下限判定 OK/NG；信息不足返回 UNKNOWN（不默认合格）。"""
    if measured_mm is None or tol_min_mm is None or tol_max_mm is None:
        return STATUS_UNKNOWN
    lo, hi = float(tol_min_mm), float(tol_max_mm)
    if lo > hi:
        # 公差区间本身配置错误，不能给出 OK/NG，交回上层提示。
        return STATUS_UNKNOWN
    if measured_mm < lo or measured_mm > hi:
        return STATUS_NG
    return STATUS_OK


def rect_geometry(contour: np.ndarray) -> dict:
    """对轮廓做最小外接旋转矩形拟合（亚像素级统计拟合）。

    返回中心、长边/短边像素长度与旋转角。长度取较长边、宽度取较短边。
    """
    rect = cv2.minAreaRect(contour)
    (cx, cy), (w, h), angle = rect
    long_side = float(max(w, h))
    short_side = float(min(w, h))
    return {
        "center": (float(cx), float(cy)),
        "length_px": long_side,
        "width_px": short_side,
        "angle_deg": float(angle),
        "fit": "minAreaRect",
    }


def circle_geometry(contour: np.ndarray) -> dict:
    """对近圆轮廓做椭圆拟合，返回中心与等效直径（两轴均值，像素）。

    孔径/外径都可使用：调用方通过轮廓层级区分外轮廓与内孔。
    轮廓点数不足 5 个时退化为最小外接圆。
    """
    pts = np.asarray(contour, dtype=np.float32)
    if pts.ndim == 3:
        pts = pts.reshape(-1, 2)

    if len(pts) >= 5:
        (cx, cy), (axis1, axis2), angle = cv2.fitEllipse(pts)
        diameter_px = float((axis1 + axis2) / 2.0)
        axis_ratio = float(min(axis1, axis2) / max(axis1, axis2)) if max(axis1, axis2) > 0 else 0.0
        return {
            "center": (float(cx), float(cy)),
            "diameter_px": diameter_px,
            "axis_major_px": float(max(axis1, axis2)),
            "axis_minor_px": float(min(axis1, axis2)),
            "axis_ratio": axis_ratio,
            "angle_deg": float(angle),
            "fit": "fitEllipse",
        }

    (cx, cy), radius = cv2.minEnclosingCircle(pts)
    return {
        "center": (float(cx), float(cy)),
        "diameter_px": float(2.0 * radius),
        "axis_major_px": float(2.0 * radius),
        "axis_minor_px": float(2.0 * radius),
        "axis_ratio": 1.0,
        "angle_deg": 0.0,
        "fit": "minEnclosingCircle",
    }


def center_distance_px(geom_a: dict, geom_b: dict) -> float:
    """两个几何目标中心之间的像素距离（如两孔中心距）。"""
    return distance_px(geom_a["center"], geom_b["center"])


def parallel_line_distance_px(line1: Sequence[float], line2: Sequence[float]) -> float:
    """两条平行直线间距离。

    直线用 ``(vx, vy, x0, y0)`` 表示（方向向量 + 线上一点，来自 cv2.fitLine）。
    取 line2 上一点到 line1 的垂直距离；调用前应确认两线近似平行。
    """
    vx, vy, x0, y0 = [float(v) for v in line1]
    _, _, x1, y1 = [float(v) for v in line2]
    # 点 (x1,y1) 到过 (x0,y0)、方向 (vx,vy) 的直线距离 = |cross(v, p-p0)|/|v|
    cross = abs(vx * (y1 - y0) - vy * (x1 - x0))
    norm = math.hypot(vx, vy)
    if norm <= 0:
        raise ValueError("非法直线方向向量")
    return cross / norm
