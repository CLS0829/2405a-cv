"""D01 检测结果按尺寸/类别的匹配统计（工单03-1 小目标诊断）。

口径必须讲清楚，避免把它误报成 COCO AP：
- 本模块是**固定置信阈值 + 固定 IoU 阈值**下的 GT 级召回与预测级精确率，
  匹配规则为“同类、IoU>=阈值、一个预测最多匹配一个 GT”的贪心匹配。
- DeepPCB 官方检测判据是同类 IoU>0.33；默认同时给 0.33 与 0.50 两档。
- 尺寸分组复用数据侧 COCO 面积阈值（small<32^2, medium<96^2, 其余 large）。
- 它不是 AP_s/AP_m：分组 AP 需要在置信度排序上积分 PR 曲线，本模块只回答
  “在某个预先固定的工作点，小目标到底召回了多少、误检多少”。
- 阈值不得在锁定 test 上挑选；默认 conf=0.25 为通用工作点，若用 val 选阈值
  必须只使用 val，并在报告中记录。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from src.data.d01_deeppcb import CLASS_NAMES, size_bucket


def iou_xyxy(a: dict, b: dict) -> float:
    """两个 xyxy 框的 IoU；坐标为像素绝对坐标。"""
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(gts: List[dict], preds: List[dict],
                iou_thr: float = 0.33) -> dict:
    """单张图贪心匹配。

    gts/preds 元素：class_id(int 0~5)、x1/y1/x2/y2；preds 额外有 score。
    返回 gt_matched（每个 GT 是否被命中）、pred_tp（每个预测是否为 TP）、
    matches=[(pred_idx, gt_idx, iou)]。
    """
    gt_used = [False] * len(gts)
    gt_matched = [False] * len(gts)
    pred_tp = [False] * len(preds)
    matches = []

    order = sorted(range(len(preds)),
                   key=lambda i: preds[i].get("score", 1.0), reverse=True)
    for pi in order:
        p = preds[pi]
        best_gi = -1
        best_iou = iou_thr
        for gi, g in enumerate(gts):
            if gt_used[gi] or g["class_id"] != p["class_id"]:
                continue
            v = iou_xyxy(p, g)
            if v >= best_iou:
                best_iou = v
                best_gi = gi
        if best_gi >= 0:
            gt_used[best_gi] = True
            gt_matched[best_gi] = True
            pred_tp[pi] = True
            matches.append((pi, best_gi, best_iou))
    return {"gt_matched": gt_matched, "pred_tp": pred_tp, "matches": matches}


def _new_counter() -> dict:
    return {"gt": 0, "matched": 0}


def summarize(image_records: List[dict], iou_thr: float,
              conf: float) -> dict:
    """把每张图的 GT/预测与匹配结果聚合成总览、按尺寸、按类别、类×尺寸。

    image_records 每项：
        {
          "image_id": str,
          "gts": [{"class_id":int,"size":"small|medium|large"}, ...],
          "gt_matched": [bool, ...],
          "n_pred": int, "n_tp": int,
        }
    """
    overall = {"images": len(image_records), "gt": 0, "matched": 0,
               "pred": 0, "tp": 0}
    by_size: Dict[str, dict] = defaultdict(_new_counter)
    by_class: Dict[str, dict] = defaultdict(_new_counter)
    by_class_size: Dict[str, Dict[str, dict]] = defaultdict(
        lambda: defaultdict(_new_counter))

    for rec in image_records:
        overall["pred"] += rec["n_pred"]
        overall["tp"] += rec["n_tp"]
        for g, hit in zip(rec["gts"], rec["gt_matched"]):
            cname = CLASS_NAMES[g["class_id"]]
            size = g["size"]
            overall["gt"] += 1
            by_size[size]["gt"] += 1
            by_class[cname]["gt"] += 1
            by_class_size[cname][size]["gt"] += 1
            if hit:
                overall["matched"] += 1
                by_size[size]["matched"] += 1
                by_class[cname]["matched"] += 1
                by_class_size[cname][size]["matched"] += 1

    def ratio(d: dict) -> dict:
        gt = d["gt"]
        return {"gt": gt, "matched": d["matched"],
                "recall": (d["matched"] / gt) if gt else None}

    result = {
        "iou_thr": iou_thr,
        "conf_thr": conf,
        "match_rule": "same_class_greedy_iou; deeppcb_official_iou=0.33",
        "overall": {
            **ratio(overall),
            "pred": overall["pred"],
            "tp": overall["tp"],
            "fp": overall["pred"] - overall["tp"],
            "precision": (overall["tp"] / overall["pred"])
            if overall["pred"] else None,
        },
        "by_size": {k: ratio(by_size[k]) for k in ("small", "medium", "large")
                    if by_size[k]["gt"] > 0},
        "by_class": {name: ratio(by_class[name]) for name in CLASS_NAMES
                     if by_class[name]["gt"] > 0},
        "by_class_size": {
            cname: {s: ratio(by_class_size[cname][s])
                    for s in ("small", "medium", "large")
                    if by_class_size[cname][s]["gt"] > 0}
            for cname in CLASS_NAMES if cname in by_class_size
        },
    }
    return result


def gt_size_from_yolo(norm_box: tuple, width: int, height: int) -> str:
    """YOLO 归一化 (cx,cy,w,h) -> 像素尺寸分组。"""
    _, _, nw, nh = norm_box
    w_px = nw * width
    h_px = nh * height
    return size_bucket(0, 0, w_px, h_px)
