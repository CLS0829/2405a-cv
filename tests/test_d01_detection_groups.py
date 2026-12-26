"""D01 尺寸分组匹配统计的离线单测（不加载模型）。"""
from __future__ import annotations

from src.evaluation.d01_detection_groups import (gt_size_from_yolo, iou_xyxy,
                                                 match_image, summarize)


def _box(cid, x1, y1, x2, y2, score=0.9):
    return {"class_id": cid, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "score": score}


def test_iou_basic():
    assert iou_xyxy(_box(0, 0, 0, 10, 10), _box(0, 0, 0, 10, 10)) == 1.0
    assert iou_xyxy(_box(0, 0, 0, 10, 10), _box(0, 20, 20, 30, 30)) == 0.0


def test_same_class_high_iou_matches():
    gts = [_box(0, 0, 0, 100, 100)]
    preds = [_box(0, 2, 2, 102, 102)]
    m = match_image(gts, preds, iou_thr=0.5)
    assert m["gt_matched"] == [True]
    assert m["pred_tp"] == [True]


def test_wrong_class_is_not_match():
    gts = [_box(0, 0, 0, 100, 100)]
    preds = [_box(3, 0, 0, 100, 100)]  # 位置完全重合但类别不同
    m = match_image(gts, preds, iou_thr=0.33)
    assert m["gt_matched"] == [False]
    assert m["pred_tp"] == [False]


def test_low_iou_not_match_and_pred_is_fp():
    gts = [_box(0, 0, 0, 100, 100)]
    preds = [_box(0, 90, 90, 190, 190)]  # 重叠很小
    m = match_image(gts, preds, iou_thr=0.33)
    assert m["gt_matched"] == [False]
    assert m["pred_tp"] == [False]


def test_greedy_one_pred_per_gt():
    # 两个预测都接近同一个 GT：高分先匹配，另一个应为 FP，且不能重复占用 GT。
    gts = [_box(0, 0, 0, 100, 100)]
    preds = [_box(0, 1, 1, 101, 101, score=0.6),
             _box(0, 0, 0, 99, 99, score=0.95)]
    m = match_image(gts, preds, iou_thr=0.33)
    assert sum(m["gt_matched"]) == 1
    assert sum(m["pred_tp"]) == 1
    assert m["pred_tp"][1] is True   # 高分(index=1)命中
    assert m["pred_tp"][0] is False


def test_summarize_by_size_and_class():
    records = [
        {"gts": [{"class_id": 0, "size": "small"},
                 {"class_id": 1, "size": "large"}],
         "gt_matched": [True, False], "n_pred": 2, "n_tp": 1},
        {"gts": [{"class_id": 0, "size": "small"}],
         "gt_matched": [False], "n_pred": 0, "n_tp": 0},
    ]
    s = summarize(records, iou_thr=0.33, conf=0.25)
    assert s["overall"]["gt"] == 3
    assert s["overall"]["matched"] == 1
    assert abs(s["overall"]["recall"] - 1 / 3) < 1e-9
    assert s["by_size"]["small"]["gt"] == 2
    assert s["by_size"]["small"]["matched"] == 1
    assert s["by_class"]["open"]["recall"] == 0.5
    assert s["overall"]["fp"] == 1


def test_gt_size_from_yolo():
    # 10x10 像素框（归一化 w=10/640）面积 100 < 1024 -> small
    assert gt_size_from_yolo((0.5, 0.5, 10 / 640, 10 / 640), 640, 640) == "small"
    # 200x200 -> large
    assert gt_size_from_yolo((0.5, 0.5, 200 / 640, 200 / 640), 640, 640) == "large"
