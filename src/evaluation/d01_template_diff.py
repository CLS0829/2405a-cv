"""D01 DeepPCB 模板差分特征（工单03-1 误检根因分析，非评测指标）。

DeepPCB 每张待检图 `<id>_test.jpg` 都有一张同机位无缺陷模板 `<id>_temp.jpg`。
group12000 的人工/可视化线索是：大量规则圆形金属孔/焊盘被模型误报成 pin-hole。
本模块把“预测框区域”与模板同位置做对齐差分，输出**可解释的连续性特征**，
用来给 FP 排序、辅助人工判断，而不是自动给最终结论：

- xor_ratio       对齐并二值化后，框内 test/template 像素不一致比例（越低越像固有结构）
- gray_corr       框内灰度相关系数（越高两图局部越一致）
- temp_edge_density 模板框内梯度密度（模板本身是否有明显结构，如圆孔/焊盘）
- persistence_score  上述三者的固定权重启发式排序分（0~1，越高越像“模板固有结构”）

纪律：
- persistence_score 的权重/归一化尺度是**先验启发式**，没有在 test 上拟合阈值，
  也不输出“模型错了/标注错了”的自动定罪标签；根因需人工或模板差分图确认。
- 本模块只依赖 numpy/opencv，不加载模型、不占 GPU，可在训练期间运行单测。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 路径与读图
# --------------------------------------------------------------------------- #
def template_path_for(test_path: Path) -> Path:
    """`<id>_test.jpg` -> 同目录 `<id>_temp.jpg`；不满足命名时做 stem 兜底。"""
    p = Path(test_path)
    name = p.name
    if "_test." in name:
        return p.with_name(name.replace("_test.", "_temp.", 1))
    return p.with_name(p.stem + "_temp" + p.suffix)


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取灰度图: {path}")
    return img


# --------------------------------------------------------------------------- #
# 二值化与平移配准
# --------------------------------------------------------------------------- #
def binarize(gray: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """提取线条/结构前景为 255。默认自适应阈值，降低扫描光照不均影响。"""
    if method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw
    if method == "adaptive":
        # 31 的邻域对 640 图上的走线/焊盘尺度较稳；C 取经验正值抑制噪声。
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 15)
    raise ValueError(f"未知二值化方法: {method}")


def _shift(img: np.ndarray, dx: int, dy: int, border_value: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    return cv2.warpAffine(img, m, (w, h),
                          flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border_value)


def align_by_min_xor(test_bin: np.ndarray, temp_bin: np.ndarray,
                     max_shift: int = 2) -> Tuple[np.ndarray, Tuple[int, int], float]:
    """在 ±max_shift 整数平移内找使整图 XOR 最小的模板位移。

    缺陷只占很小面积，主导整图对齐的是大面积正常走线，因此小缺陷不会把
    全局平移带偏。返回对齐后的模板二值图、(dx,dy) 与最小全局 xor 比例。
    """
    h, w = test_bin.shape
    best = None
    best_xor = float("inf")
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            shifted = _shift(temp_bin, dx, dy)
            xor_ratio = float(np.count_nonzero(test_bin != shifted)) / float(h * w)
            if xor_ratio < best_xor:
                best_xor = xor_ratio
                best = (shifted, (dx, dy))
    return best[0], best[1], best_xor


# --------------------------------------------------------------------------- #
# 框内特征
# --------------------------------------------------------------------------- #
def _clip_box(box: dict, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = int(round(max(0.0, min(float(box["x1"]), w - 1))))
    y1 = int(round(max(0.0, min(float(box["y1"]), h - 1))))
    x2 = int(round(max(0.0, min(float(box["x2"]), w))))
    y2 = int(round(max(0.0, min(float(box["y2"]), h))))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def _gray_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if af.std() < 1e-8 or bf.std() < 1e-8:
        # 两块都是常数：完全相同视为相关 1，否则无法定义相关返回 None。
        return 1.0 if np.allclose(af, bf) else None
    c = np.corrcoef(af, bf)[0, 1]
    if np.isnan(c):
        return None
    return float(c)


def box_features(test_gray: np.ndarray, temp_gray_aligned: np.ndarray,
                 test_bin: np.ndarray, temp_bin_aligned: np.ndarray,
                 box: dict) -> dict:
    """计算单个框区域的模板连续性特征。"""
    h, w = test_gray.shape[:2]
    x1, y1, x2, y2 = _clip_box(box, w, h)

    tg = test_gray[y1:y2, x1:x2]
    pg = temp_gray_aligned[y1:y2, x1:x2]
    tb = test_bin[y1:y2, x1:x2]
    pb = temp_bin_aligned[y1:y2, x1:x2]

    area = max(1, (x2 - x1) * (y2 - y1))
    xor_ratio = float(np.count_nonzero(tb != pb)) / float(tb.size)
    corr = _gray_corr(tg, pg)

    gx = cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)
    temp_edge = float(np.mean(np.sqrt(gx * gx + gy * gy)) / 255.0)

    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "area_px": area,
        "xor_ratio": round(xor_ratio, 5),
        "gray_corr": None if corr is None else round(corr, 5),
        "temp_edge_density": round(temp_edge, 5),
        "test_std": round(float(tg.std()) / 255.0, 5),
    }


def persistence_score(f: dict) -> float:
    """0~1 启发式分：越高表示该框内容越像“模板上本来就有的结构”。

    仅用于排序/可视化，权重为先验固定值，未用 test 拟合，不能当作分类准确率。
    """
    xor_part = 1.0 - min(1.0, max(0.0, f["xor_ratio"] / 0.5))
    corr = f.get("gray_corr")
    corr_part = 0.5 if corr is None else max(0.0, min(1.0, (corr + 1.0) / 2.0))
    struct_part = min(1.0, max(0.0, f.get("temp_edge_density", 0.0) / 0.2))
    score = 0.5 * xor_part + 0.3 * corr_part + 0.2 * struct_part
    return round(float(score), 4)


def analyze_image(test_gray: np.ndarray, temp_gray: np.ndarray,
                  boxes: List[dict], max_shift: int = 2) -> dict:
    """对齐模板并对一批框（FP/TP/GT 均可）计算特征。

    boxes 每项至少含 x1/y1/x2/y2，可带 class_name/score/kind 等元信息，
    会原样合并到每条 item。
    """
    if temp_gray.shape[:2] != test_gray.shape[:2]:
        temp_gray = cv2.resize(temp_gray,
                               (test_gray.shape[1], test_gray.shape[0]),
                               interpolation=cv2.INTER_AREA)

    test_bin = binarize(test_gray)
    temp_bin = binarize(temp_gray)
    temp_bin_aligned, shift, global_xor = align_by_min_xor(
        test_bin, temp_bin, max_shift=max_shift)

    items = []
    for b in boxes:
        f = box_features(test_gray, temp_gray, test_bin,
                        temp_bin_aligned, b)
        f["persistence_score"] = persistence_score(f)
        meta = {k: v for k, v in b.items()
                if k not in ("x1", "y1", "x2", "y2")}
        items.append({**meta, **f})

    return {
        "shift_dx": shift[0], "shift_dy": shift[1],
        "global_xor_ratio": round(global_xor, 5),
        "items": items,
    }
