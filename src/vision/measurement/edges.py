"""图像质量门控、前景分割、Canny 边缘与亚像素边缘细化。

设计目标（对应 V11）：光照/对焦/角度异常时显式报警或返回 UNKNOWN，
而不是静默输出一个错误尺寸。阈值为通用保守默认值，真实产线应按
相机分辨率、光源与工件材质用标定样本重新确认（已在文档说明）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ImageQuality:
    ok: bool
    reasons: List[str] = field(default_factory=list)       # 硬失败：不能给出可信尺寸
    warnings: List[str] = field(default_factory=list)      # 可继续但需提示
    mean_brightness: Optional[float] = None
    overexposed_ratio: Optional[float] = None
    underexposed_ratio: Optional[float] = None
    contrast_std: Optional[float] = None
    blur_laplacian_var: Optional[float] = None


def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("输入图像为空")
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def check_image_quality(image: np.ndarray,
                        overexposed_thr: int = 250,
                        underexposed_thr: int = 8,
                        extreme_ratio: float = 0.98,
                        low_contrast_std: float = 8.0,
                        severe_blur_var: float = 3.0) -> ImageQuality:
    """检查空图、全黑/全白、极低对比与严重失焦。

    只对“明显无法测量”的情况判 ok=False；轻微模糊等放入 warnings。
    """
    if image is None or getattr(image, "size", 0) == 0:
        return ImageQuality(ok=False, reasons=["图像为空或无法解码"])

    gray = to_gray(image)
    mean_b = float(gray.mean())
    over_ratio = float(np.mean(gray >= overexposed_thr))
    under_ratio = float(np.mean(gray <= underexposed_thr))
    contrast = float(gray.std())
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons: List[str] = []
    warnings: List[str] = []

    if over_ratio >= extreme_ratio:
        reasons.append(f"大面积过曝/全白（高亮像素占比 {over_ratio:.2%}），边缘可能丢失")
    if under_ratio >= extreme_ratio:
        reasons.append(f"大面积欠曝/全黑（暗像素占比 {under_ratio:.2%}），边缘可能丢失")
    if contrast < low_contrast_std and not reasons:
        reasons.append(f"对比度极低（灰度标准差 {contrast:.1f}），无法稳定提取边缘")
    if blur_var < severe_blur_var:
        reasons.append(f"严重失焦/模糊（Laplacian 方差 {blur_var:.2f}），边缘定位不可信")
    elif blur_var < 50.0:
        warnings.append(f"图像偏软/模糊（Laplacian 方差 {blur_var:.1f}），建议检查对焦")

    return ImageQuality(
        ok=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
        mean_brightness=mean_b,
        overexposed_ratio=over_ratio,
        underexposed_ratio=under_ratio,
        contrast_std=contrast,
        blur_laplacian_var=blur_var,
    )


def segment_foreground(gray: np.ndarray,
                       polarity: str = "auto",
                       morph_ksize: int = 5) -> np.ndarray:
    """把工件区域分割为白色(255)掩膜。

    polarity:
      - "auto": 工件通常占比小于背景，自动选择前景为较少的一侧；
      - "dark_on_light": 暗工件/亮背景，阈值反转；
      - "light_on_dark": 亮工件/暗背景。
    返回二值掩膜（工件=255），并做一次开/闭形态学清理。
    """
    if polarity not in ("auto", "dark_on_light", "light_on_dark"):
        raise ValueError(f"未知 polarity: {polarity}")

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if polarity == "dark_on_light":
        mask = cv2.bitwise_not(binary)
    elif polarity == "light_on_dark":
        mask = binary
    else:
        # auto：背景通常与图像四边相连。统计四周边框的白色占比，
        # 边框以白为主说明是“亮背景 + 暗工件”，需要反转；
        # 不能只看白色面积占比——大尺寸工件本身可能占画面一半以上。
        h, w = binary.shape[:2]
        b = max(3, min(h, w) // 50)
        border = np.concatenate([
            binary[:b, :].ravel(),
            binary[-b:, :].ravel(),
            binary[:, :b].ravel(),
            binary[:, -b:].ravel(),
        ])
        border_white_ratio = float(np.mean(border > 0)) if border.size else 0.0
        mask = cv2.bitwise_not(binary) if border_white_ratio > 0.5 else binary

    k = max(1, int(morph_ksize))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def extract_edge_mask(gray: np.ndarray,
                      blur_ksize: int = 5,
                      canny_low: float = 50.0,
                      canny_high: float = 150.0) -> np.ndarray:
    """高斯去噪 + Canny 边缘 + 形态学闭运算，返回边缘二值图。"""
    k = max(1, int(blur_ksize) | 1)  # 保证奇数
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    edges = cv2.Canny(blurred, float(canny_low), float(canny_high))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    return edges


def find_part_contours(mask: np.ndarray,
                       min_area_ratio: float = 1e-4
                       ) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """在前景掩膜上查找轮廓与层级（RETR_CCOMP：外层 + 内孔）。

    返回 (轮廓列表, hierarchy)。hierarchy[i] = [next, prev, first_child, parent]。
    若按面积过滤噪声轮廓，会同步把 hierarchy 中的旧索引重映射到过滤后的新索引，
    避免 parent/child 指向错位。
    """
    h, w = mask.shape[:2]
    min_area = float(h * w * min_area_ratio)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is None or len(contours) == 0:
        return [], None
    hierarchy = hierarchy[0]

    keep = [
        i for i, cnt in enumerate(contours)
        if cv2.contourArea(cnt) >= min_area
    ]
    if not keep:
        return [], None

    old_to_new = {old: new for new, old in enumerate(keep)}
    new_hierarchy = []
    for old in keep:
        nxt, prv, child, parent = hierarchy[old]
        new_hierarchy.append([
            old_to_new.get(int(nxt), -1) if nxt != -1 else -1,
            old_to_new.get(int(prv), -1) if prv != -1 else -1,
            old_to_new.get(int(child), -1) if child != -1 else -1,
            old_to_new.get(int(parent), -1) if parent != -1 else -1,
        ])

    return [contours[i] for i in keep], np.asarray(new_hierarchy, dtype=np.int32)


def subpixel_refine_points(gray: np.ndarray,
                           points: np.ndarray,
                           max_offset: float = 1.0) -> np.ndarray:
    """沿梯度方向用抛物线插值把整数边缘点细化到亚像素坐标。

    对每个边缘点，在梯度主方向（x 或 y）取相邻三档梯度幅值 a/b/c，
    极值偏移量::

        delta = 0.5 * (a - c) / (a - 2b + c)

    结果裁剪到 ±max_offset，避免平坦区数值发散。返回 Nx2 float64。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = gray.shape[:2]
    refined = pts.copy()

    for i, (xf, yf) in enumerate(pts):
        x, y = int(round(xf)), int(round(yf))
        if x <= 0 or x >= w - 1 or y <= 0 or y >= h - 1:
            continue
        try:
            if abs(float(gx[y, x])) >= abs(float(gy[y, x])):
                a = float(mag[y, x - 1])
                b = float(mag[y, x])
                c = float(mag[y, x + 1])
                denom = a - 2.0 * b + c
                delta = 0.5 * (a - c) / denom if abs(denom) > 1e-6 else 0.0
                delta = float(np.clip(delta, -max_offset, max_offset))
                refined[i, 0] = x + delta
                refined[i, 1] = y
            else:
                a = float(mag[y - 1, x])
                b = float(mag[y, x])
                c = float(mag[y + 1, x])
                denom = a - 2.0 * b + c
                delta = 0.5 * (a - c) / denom if abs(denom) > 1e-6 else 0.0
                delta = float(np.clip(delta, -max_offset, max_offset))
                refined[i, 0] = x
                refined[i, 1] = y + delta
        except (IndexError, ZeroDivisionError):
            continue

    return refined
