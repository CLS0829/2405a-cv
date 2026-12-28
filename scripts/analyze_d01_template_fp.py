"""D01 误检框的模板差分分析（工单03-1，离线，真实模型 + 无缺陷模板）。

做什么：
- 对锁定 test 中误检（FP）较多的图，用基线模型重新预测，按与尺寸分析相同的
  同类 IoU 贪心匹配区分 FP / TP，并保留全部 GT 框作为“真实缺陷”对照；
- 对每个框与同机位无缺陷 `<id>_temp.jpg` 做配准差分，计算 xor/灰度相关/
  模板边缘/persistence_score（含义见 src.evaluation.d01_template_diff）；
- 输出逐框 CSV、分组描述统计 JSON，以及 test|template|absdiff 三联图。

不能据此自动改标注或宣称根因：persistence_score 是未在 test 上拟合阈值的
启发式排序分，只用于把“疑似模板固有结构（规则孔/焊盘）”的 FP 顶到前面，
最终需人工/模板核对。阈值 conf=0.25、IoU=0.33 沿用既定工作点，不用 test 调参。

用法（仓库根、yolo 环境；建议训练结束释放显存后运行）：
    $env:PYTHONPATH="."
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\analyze_d01_template_fp.py --top 8
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\analyze_d01_template_fp.py --ids 12000593,12000085
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import (EXPERIMENTS_DIR, PROJECT_ROOT, REPORTS_DIR,
                              dataset_dir, ensure_dir)
from src.data.d01_deeppcb import CLASS_NAMES
from src.evaluation.d01_detection_groups import match_image
from src.evaluation.d01_template_diff import (analyze_image, binarize,
                                               template_path_for, _shift)

CONF = 0.25
IOU = 0.33
PRED_DIR = EXPERIMENTS_DIR / "predictions" / "d01"
FIG_DIR = REPORTS_DIR / "figures" / "d01_template_diff"
ANALYSIS_DIR = REPORTS_DIR / "analysis"

CSV_FIELDS = [
    "image_id", "kind", "class_name", "score", "match_iou",
    "x1", "y1", "x2", "y2", "area_px",
    "xor_ratio", "gray_corr", "temp_edge_density", "persistence_score",
]


def imread_gray(path: Path) -> np.ndarray:
    # 兼容 Windows 中文目录：cv2.imread 对非 ASCII 路径可能返回 None。
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def imwrite_color(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        buf.tofile(str(path))


def read_test_rows() -> dict:
    with (dataset_dir("D01") / "splits" / "test.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_gt(stem: str, w: int, h: int) -> list[dict]:
    p = (dataset_dir("D01") / "processed" / "yolo" / "labels" / "test"
         / f"{stem}.txt")
    boxes = []
    if not p.exists():
        return boxes
    for line in p.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c = int(float(v[0]))
        cx, cy, nw, nh = map(float, v[1:])
        boxes.append({
            "class_id": c,
            "class_name": CLASS_NAMES[c],
            "x1": (cx - nw / 2) * w, "y1": (cy - nh / 2) * h,
            "x2": (cx + nw / 2) * w, "y2": (cy + nh / 2) * h,
        })
    return boxes


def pick_top_fp_ids(top: int) -> list[str]:
    files = sorted(PRED_DIR.glob("test_match_per_image_*.csv"),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        return []
    with files[-1].open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = "fp_033" if "fp_033" in rows[0] else next(
        (k for k in rows[0] if k.startswith("fp")), None)
    if key is None:
        return []
    return [r["image_id"] for r in
            sorted(rows, key=lambda r: int(r[key]), reverse=True)[:top]]


def predict_boxes(model, img_path: Path) -> list[dict]:
    res = model.predict(source=str(img_path), conf=CONF, iou=0.7,
                        verbose=False, save=False)[0]
    out = []
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        cid = int(cls[i])
        out.append({
            "class_id": cid,
            "class_name": CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid),
            "score": round(float(confs[i]), 4),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return out


def draw_boxes(bgr: np.ndarray, items: list[dict]) -> np.ndarray:
    canvas = bgr.copy()
    for it in items:
        if it["kind"] == "fp":
            color = (0, 0, 255)       # 红：误检
        elif it["kind"] == "tp":
            color = (0, 180, 0)       # 绿：命中
        else:
            color = (255, 140, 0)     # 蓝：GT 对照
        p1 = (int(it["x1"]), int(it["y1"]))
        p2 = (int(it["x2"]), int(it["y2"]))
        cv2.rectangle(canvas, p1, p2, color, 2)
        tag = f"{it['kind']}:{it.get('class_name','')}"
        if it.get("score") is not None:
            tag += f" {it['score']:.2f}"
        y = max(12, p1[1] - 4)
        cv2.putText(canvas, tag, (p1[0], y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    return canvas


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 5) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None,
                    help="best.pt；默认读 D01_yolov8n_latest.json（640 基线）")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--ids", default="", help="逗号分隔 image_id，指定后忽略 --top")
    args = ap.parse_args()

    if args.weights:
        weights = args.weights
    else:
        latest = REPORTS_DIR / "metrics" / "D01_yolov8n_latest.json"
        weights = json.loads(latest.read_text(encoding="utf-8"))["best_pt"]

    rows = read_test_rows()
    if args.ids.strip():
        ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        ids = pick_top_fp_ids(args.top)
    if not ids:
        raise SystemExit("未选出分析图片：可用 --ids 指定，或先运行尺寸匹配评测生成逐图 CSV。")

    from ultralytics import YOLO
    model = YOLO(weights)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_records = []
    fig_dir = ensure_dir(FIG_DIR)

    for image_id in ids:
        row = rows.get(image_id)
        if row is None:
            print(f"[skip] test.csv 无 {image_id}")
            continue
        w, h = int(row["width"]), int(row["height"])
        img_path = PROJECT_ROOT / row["path"]
        temp_path = template_path_for(img_path)
        if not temp_path.exists():
            print(f"[skip] 缺模板 {temp_path.name}")
            continue

        test_gray = imread_gray(img_path)
        temp_gray = imread_gray(temp_path)
        preds = predict_boxes(model, img_path)
        gts = load_gt(Path(row["path"]).stem, w, h)
        match = match_image(gts, preds, iou_thr=IOU)

        iou_by_pi = {pi: iou for pi, _gi, iou in match["matches"]}
        boxes_for_diff = []
        meta = []
        for pi, p in enumerate(preds):
            kind = "tp" if match["pred_tp"][pi] else "fp"
            m = dict(p)
            m["kind"] = kind
            m["match_iou"] = round(iou_by_pi.get(pi), 4) if pi in iou_by_pi else None
            boxes_for_diff.append(p)
            meta.append(m)
        for g in gts:
            m = dict(g)
            m["kind"] = "gt"
            m["score"] = None
            m["match_iou"] = None
            boxes_for_diff.append(g)
            meta.append(m)

        diff = analyze_image(test_gray, temp_gray, boxes_for_diff)
        for m, f in zip(meta, diff["items"]):
            rec = {"image_id": image_id, **m, **{
                k: f[k] for k in (
                    "area_px", "xor_ratio", "gray_corr",
                    "temp_edge_density", "persistence_score")}}
            all_records.append(rec)

        # 三联图：test 框 / 模板同框 / 配准后绝对差
        dx, dy = diff["shift_dx"], diff["shift_dy"]
        temp_aligned = _shift(temp_gray, dx, dy)
        absdiff = cv2.absdiff(test_gray, temp_aligned)
        diff_color = cv2.applyColorMap(absdiff, cv2.COLORMAP_JET)
        test_bgr = cv2.cvtColor(test_gray, cv2.COLOR_GRAY2BGR)
        temp_bgr = cv2.cvtColor(temp_aligned, cv2.COLOR_GRAY2BGR)
        # 仅画 FP/TP，GT 太多会遮挡；GT 信息在 CSV。
        pred_items = [r for r in diff["items"] if r.get("kind") in ("fp", "tp")]
        # diff items 已合并元信息（analyze_image 原样保留 kind 等）
        p1 = draw_boxes(test_bgr, pred_items)
        p2 = draw_boxes(temp_bgr, pred_items)
        combo = np.hstack([p1, p2, diff_color])
        imwrite_color(fig_dir / f"{image_id}_diff.jpg", combo)
        print(f"[fig] {image_id}: shift=({dx},{dy}) "
              f"FP={sum(1 for r in meta if r['kind']=='fp')} -> {fig_dir}")

    # 逐框 CSV
    ensure_dir(PRED_DIR)
    csv_path = PRED_DIR / f"template_diff_{ts}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        wtr.writeheader()
        for r in all_records:
            wtr.writerow(r)

    # 分组描述统计（不做阈值判决）
    groups = {}
    for kind in ("fp", "tp", "gt"):
        rs = [r for r in all_records if r["kind"] == kind]
        groups[kind] = {
            "n": len(rs),
            "xor_ratio_median": median([r["xor_ratio"] for r in rs]),
            "gray_corr_median": median([r["gray_corr"] for r in rs]),
            "persistence_median": median([r["persistence_score"] for r in rs]),
            "persistence_ge_0.7_count": sum(
                1 for r in rs if r["persistence_score"] >= 0.7),
        }

    top_persistent_fp = sorted(
        [r for r in all_records if r["kind"] == "fp"],
        key=lambda r: r["persistence_score"], reverse=True)[:15]

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights).replace("\\", "/"),
        "conf": CONF, "iou": IOU, "n_images": len(ids),
        "note": "persistence_score 为未在 test 拟合阈值的启发式排序分；"
                "persistence_ge_0.7 仅描述高相似框数量，不代表自动误检结论。",
        "groups": groups,
        "top_persistent_fp": [
            {k: r[k] for k in ("image_id", "class_name", "score",
                               "xor_ratio", "gray_corr",
                               "temp_edge_density", "persistence_score",
                               "x1", "y1", "x2", "y2")}
            for r in top_persistent_fp
        ],
        "csv": str(csv_path).replace("\\", "/"),
    }
    ensure_dir(ANALYSIS_DIR)
    out_json = ANALYSIS_DIR / f"d01_template_diff_{ts}.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    latest = ANALYSIS_DIR / "d01_template_diff_latest.json"
    latest.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    print("\n=== 分组中位数 ===")
    print(json.dumps(groups, ensure_ascii=False, indent=2))
    print(f"\nCSV: {csv_path}\nJSON: {out_json}")
    print("Top 高 persistence FP（疑似模板固有结构，需人工看图确认）:")
    for r in top_persistent_fp[:10]:
        print(f"  {r['image_id']} {r['class_name']:8s} conf={r['score']} "
              f"xor={r['xor_ratio']:.3f} corr={r['gray_corr']} "
              f"score={r['persistence_score']:.3f}")


if __name__ == "__main__":
    main()
