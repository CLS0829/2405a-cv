"""D01 模板差分特征纯函数测试（合成图，不加载模型、不依赖真实数据集）。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.d01_template_diff import (  # noqa: E402
    _gray_corr, align_by_min_xor, analyze_image, binarize,
    persistence_score, template_path_for,
)


def _make_board(size: int = 640) -> np.ndarray:
    """合成一块带走线和圆形焊盘的 PCB 灰度图（暗底亮线）。"""
    img = np.full((size, size), 30, dtype=np.uint8)
    cv2.line(img, (40, 120), (600, 120), 220, 14)
    cv2.line(img, (180, 40), (180, 600), 200, 12)
    cv2.rectangle(img, (300, 300), (470, 430), 210, 10)
    for cx, cy, r in [(500, 180, 34), (120, 420, 28), (520, 520, 24)]:
        cv2.circle(img, (cx, cy), r, 220, 8)
        cv2.circle(img, (cx, cy), max(6, r - 14), 200, -1)
    return img


def test_template_path_mapping():
    assert template_path_for(Path("x/group/12000593_test.jpg")).name == \
        "12000593_temp.jpg"
    assert template_path_for(Path("12000085_test.png")).name == \
        "12000085_temp.png"


def test_constant_region_corr():
    assert _gray_corr(np.full((10, 10), 5), np.full((10, 10), 5)) == 1.0
    assert _gray_corr(np.full((10, 10), 5), np.full((10, 10), 9)) is None


def test_identical_board_persistent_structure():
    board = _make_board()
    boxes = [{"x1": 466, "y1": 146, "x2": 534, "y2": 214,
              "class_name": "pin-hole", "kind": "fp"}]
    out = analyze_image(board, board.copy(), boxes)
    item = out["items"][0]
    assert out["global_xor_ratio"] < 1e-4
    assert item["xor_ratio"] < 0.01
    assert item["gray_corr"] == 1.0
    assert item["persistence_score"] > 0.7


def test_new_defect_has_higher_diff_than_existing_pad():
    temp = _make_board()
    test = temp.copy()
    # 在右下空白区域新增一条粗亮线，模拟 test 上出现而模板没有的缺陷
    cv2.line(test, (330, 540), (430, 600), 235, 16)

    pad_box = {"x1": 496, "y1": 176, "x2": 544, "y2": 224,
               "class_name": "pin-hole", "kind": "persistent"}
    new_box = {"x1": 320, "y1": 530, "x2": 445, "y2": 610,
               "class_name": "short", "kind": "new_defect"}

    out = analyze_image(test, temp, [pad_box, new_box])
    pad, new = out["items"]

    assert pad["xor_ratio"] < 0.02
    assert new["xor_ratio"] > pad["xor_ratio"] * 5
    assert new["persistence_score"] < pad["persistence_score"]
    # 分数始终在 [0,1]
    for it in out["items"]:
        assert 0.0 <= it["persistence_score"] <= 1.0


def test_shift_alignment_reduces_xor():
    board = _make_board()
    shifted = np.roll(board, 2, axis=1)  # 整体水平平移 2px（边缘环绕，主体一致）

    tb = binarize(board)
    pb = binarize(shifted)
    _, _, xor_no_search = align_by_min_xor(tb, pb, max_shift=0)
    _, shift, xor_search = align_by_min_xor(tb, pb, max_shift=3)

    assert xor_search < xor_no_search
    # 搜索应补偿掉约 2px 的位移（方向相反，允许整数误差）
    assert abs(shift[0]) in (1, 2)


def test_out_of_range_box_clipped():
    board = _make_board()
    out = analyze_image(board, board.copy(),
                        [{"x1": -50, "y1": -50, "x2": 9999, "y2": 9999}])
    it = out["items"][0]
    assert it["x1"] == 0 and it["y1"] == 0
    assert it["x2"] == 640 and it["y2"] == 640
    assert it["area_px"] == 640 * 640
