"""合成测量图像生成器（仅用于验证算法链路，不能替代真实标定板/标准件）。

所有返回的 meta 都带 ``data_source="synthetic"`` 和由毫米尺寸 + 像素当量
精确计算的 Ground Truth。真实精度（±0.10mm、重复性等）必须用实物验证，
不得用这些理想合成图的结果对外宣称。
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

SYNTHETIC_SOURCE = "synthetic"

_BG = 28
_FG = 225


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def _finalize(gray: np.ndarray,
              blur_sigma: float,
              noise_sigma: float,
              illumination: bool,
              rng: np.random.Generator) -> np.ndarray:
    """加光照渐变、高斯模糊与传感器噪声，模拟非理想成像。"""
    h, w = gray.shape
    out = gray.astype(np.float32)

    if illumination:
        # 从左到右 0.72~1.0 的乘法渐变，模拟不均匀光源。
        grad = np.linspace(0.72, 1.0, w, dtype=np.float32)
        out *= grad[None, :]

    if blur_sigma and blur_sigma > 0:
        ksize = int(blur_sigma * 6) | 1
        out = cv2.GaussianBlur(out, (max(3, ksize), max(3, ksize)), blur_sigma)

    if noise_sigma and noise_sigma > 0:
        out += rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def render_rect_part(width_mm: float,
                     height_mm: float,
                     scale_mm_per_pixel: float = 0.05,
                     angle_deg: float = 0.0,
                     seed: Optional[int] = 42,
                     blur_sigma: float = 1.1,
                     noise_sigma: float = 3.0,
                     illumination: bool = True
                     ) -> Tuple[np.ndarray, dict]:
    """生成已知长宽的矩形件（可旋转），返回 BGR 图与 GT 元数据。"""
    rng = _rng(seed)
    w_px = width_mm / scale_mm_per_pixel
    h_px = height_mm / scale_mm_per_pixel
    margin = 90
    W = int(np.ceil(w_px)) + 2 * margin
    H = int(np.ceil(h_px)) + 2 * margin

    canvas = np.full((H, W), _BG, np.uint8)
    center = (W / 2.0, H / 2.0)
    box = cv2.boxPoints((center, (w_px, h_px), float(angle_deg)))
    cv2.fillPoly(canvas, [np.round(box).astype(np.int32)], _FG)

    gray = _finalize(canvas, blur_sigma, noise_sigma, illumination, rng)
    meta = {
        "data_source": SYNTHETIC_SOURCE,
        "kind": "rect",
        "scale_mm_per_pixel": scale_mm_per_pixel,
        "image_size": [W, H],
        "ground_truth_mm": {"length": width_mm, "width": height_mm},
        "ground_truth_px": {"length": w_px, "width": h_px},
        "angle_deg": angle_deg,
        "disclaimer": "合成图像仅验证测量算法，不代表真实相机计量精度。",
    }
    return _to_bgr(gray), meta


def render_disc_part(outer_diameter_mm: float,
                     inner_diameter_mm: Optional[float] = None,
                     scale_mm_per_pixel: float = 0.05,
                     seed: Optional[int] = 42,
                     blur_sigma: float = 1.1,
                     noise_sigma: float = 3.0,
                     illumination: bool = True
                     ) -> Tuple[np.ndarray, dict]:
    """生成圆形零件；给 inner_diameter_mm 时生成带中心孔的圆环。"""
    rng = _rng(seed)
    outer_px = outer_diameter_mm / scale_mm_per_pixel
    margin = 90
    side = int(np.ceil(outer_px)) + 2 * margin
    center = (side // 2, side // 2)

    canvas = np.full((side, side), _BG, np.uint8)
    cv2.circle(canvas, center, int(round(outer_px / 2)), _FG, thickness=-1)
    if inner_diameter_mm is not None and inner_diameter_mm > 0:
        inner_px = inner_diameter_mm / scale_mm_per_pixel
        # 用背景色挖空，形成内孔。
        cv2.circle(canvas, center, int(round(inner_px / 2)), _BG, thickness=-1)

    gray = _finalize(canvas, blur_sigma, noise_sigma, illumination, rng)
    gt_mm = {"outer_diameter": outer_diameter_mm}
    gt_px = {"outer_diameter": outer_px}
    if inner_diameter_mm is not None:
        gt_mm["hole_diameter"] = inner_diameter_mm
        gt_px["hole_diameter"] = inner_diameter_mm / scale_mm_per_pixel

    meta = {
        "data_source": SYNTHETIC_SOURCE,
        "kind": "disc",
        "scale_mm_per_pixel": scale_mm_per_pixel,
        "image_size": [side, side],
        "ground_truth_mm": gt_mm,
        "ground_truth_px": gt_px,
        "disclaimer": "合成图像仅验证测量算法，不代表真实相机计量精度。",
    }
    return _to_bgr(gray), meta


def render_two_holes(center_distance_mm: float,
                     diameter_mm: float = 6.0,
                     scale_mm_per_pixel: float = 0.05,
                     seed: Optional[int] = 42,
                     blur_sigma: float = 1.1,
                     noise_sigma: float = 3.0,
                     illumination: bool = True
                     ) -> Tuple[np.ndarray, dict]:
    """生成两个分离圆孔，中心距已知（用于间距测量）。"""
    rng = _rng(seed)
    dist_px = center_distance_mm / scale_mm_per_pixel
    dia_px = diameter_mm / scale_mm_per_pixel
    margin = 90
    W = int(np.ceil(dist_px + dia_px)) + 2 * margin
    H = int(np.ceil(dia_px)) + 2 * margin
    cy = H // 2
    cx1 = W / 2.0 - dist_px / 2.0
    cx2 = W / 2.0 + dist_px / 2.0

    canvas = np.full((H, W), _BG, np.uint8)
    cv2.circle(canvas, (int(round(cx1)), cy), int(round(dia_px / 2)), _FG, -1)
    cv2.circle(canvas, (int(round(cx2)), cy), int(round(dia_px / 2)), _FG, -1)

    gray = _finalize(canvas, blur_sigma, noise_sigma, illumination, rng)
    meta = {
        "data_source": SYNTHETIC_SOURCE,
        "kind": "two_holes",
        "scale_mm_per_pixel": scale_mm_per_pixel,
        "image_size": [W, H],
        "ground_truth_mm": {
            "center_distance": center_distance_mm,
            "hole_diameter": diameter_mm,
        },
        "ground_truth_px": {
            "center_distance": dist_px,
            "hole_diameter": dia_px,
        },
        "centers_px": [[cx1, cy], [cx2, cy]],
        "disclaimer": "合成图像仅验证测量算法，不代表真实相机计量精度。",
    }
    return _to_bgr(gray), meta


def render_chessboard(pattern_size: Tuple[int, int] = (9, 6),
                      square_px: int = 40,
                      seed: Optional[int] = None) -> np.ndarray:
    """生成正视棋盘格（内角点 pattern_size，方格数 +1）。"""
    cols, rows = pattern_size
    board_w = (cols + 1) * square_px
    board_h = (rows + 1) * square_px
    margin = square_px
    img = np.full((board_h + 2 * margin, board_w + 2 * margin), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0 = margin + c * square_px
                y0 = margin + r * square_px
                img[y0:y0 + square_px, x0:x0 + square_px] = 0
    return _to_bgr(img)
