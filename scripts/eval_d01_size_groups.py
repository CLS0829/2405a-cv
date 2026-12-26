"""D01 锁定 test 集：按目标尺寸/类别的固定工作点召回与误检分析。

前置：先运行 scripts/train_d01_yolo.py 生成 best.pt 与
reports/metrics/D01_yolov8n_latest.json；或用 --weights 显式指定权重。

纪律：
- 只在训练完成后对 test 跑一次；conf/IoU 阈值预先固定，不在 test 上选优。
- 输出是“固定阈值 GT 召回/精确率”，不是 COCO AP_s，口径见
  src/evaluation/d01_detection_groups.py 模块说明。

用法：
    $env:PYTHONPATH="."
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\eval_d01_size_groups.py
    # 冒烟：--limit 20
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from src.common.paths import (EXPERIMENTS_DIR, REPORTS_DIR, PROJECT_ROOT,
                              dataset_dir, ensure_dir)
from src.data.d01_deeppcb import CLASS_NAMES
from src.evaluation.d01_detection_groups import (gt_size_from_yolo,
                                                match_image, summarize)

IOU_THRESHOLDS = (0.33, 0.50)


def load_test_rows(limit: int | None = None):
    csv_path = dataset_dir("D01") / "splits" / "test.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows[:limit] if limit else rows


def load_gt_for_row(row: dict):
    """从 YOLO labels/test/<图片stem>.txt 读取 GT，转像素 xyxy + 尺寸组。"""
    img_stem = Path(row["path"]).stem
    w = int(row["width"]) or 640
    h = int(row["height"]) or 640
    label_path = (dataset_dir("D01") / "processed" / "yolo" / "labels"
                  / "test" / f"{img_stem}.txt")
    gts = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cls = int(float(p[0]))
            cx, cy, nw, nh = map(float, p[1:])
            x1 = (cx - nw / 2) * w
            y1 = (cy - nh / 2) * h
            x2 = (cx + nw / 2) * w
            y2 = (cy + nh / 2) * h
            gts.append({
                "class_id": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "size": gt_size_from_yolo((cx, cy, nw, nh), w, h),
            })
    return gts


def resolve_weights(cli_weights: str | None) -> Path:
    if cli_weights:
        p = Path(cli_weights)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p
    latest = REPORTS_DIR / "metrics" / "D01_yolov8n_latest.json"
    if not latest.exists():
        raise FileNotFoundError(
            "未找到 D01_yolov8n_latest.json，请先完成训练或用 --weights 指定。")
    info = json.loads(latest.read_text(encoding="utf-8"))
    return Path(info["best_pt"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    weights = resolve_weights(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"权重不存在: {weights}")
    rows = load_test_rows(args.limit)

    from ultralytics import YOLO
    model = YOLO(str(weights))

    # 每个 IoU 阈值维护一组 image_records。
    records = {t: [] for t in IOU_THRESHOLDS}
    per_image_csv = []

    image_paths = [str(PROJECT_ROOT / r["path"]) for r in rows]
    results = model.predict(source=image_paths, conf=args.conf,
                           device=args.device, stream=True, verbose=False,
                           save=False)
    for row, res in zip(rows, results):
        gts = load_gt_for_row(row)
        preds = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                preds.append({"class_id": int(cls[i]), "score": float(conf[i]),
                              "x1": float(x1), "y1": float(y1),
                              "x2": float(x2), "y2": float(y2)})

        row_out = {"image_id": row["image_id"], "n_gt": len(gts),
                   "n_pred": len(preds)}
        for thr in IOU_THRESHOLDS:
            m = match_image(gts, preds, iou_thr=thr)
            tp = sum(m["pred_tp"])
            records[thr].append({
                "image_id": row["image_id"], "gts": gts,
                "gt_matched": m["gt_matched"], "n_pred": len(preds), "n_tp": tp,
            })
            tag = str(thr).replace(".", "")
            row_out[f"matched_{tag}"] = sum(m["gt_matched"])
            row_out[f"tp_{tag}"] = tp
            row_out[f"fp_{tag}"] = len(preds) - tp
        per_image_csv.append(row_out)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "dataset_id": "D01", "split": "test", "n_images": len(rows),
        "weights": str(weights).replace("\\", "/"),
        "conf_thr": args.conf,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "固定工作点GT召回/精确率; 非COCO AP; test未用于选阈值。",
        "thresholds": {},
    }
    for thr in IOU_THRESHOLDS:
        report["thresholds"][str(thr)] = summarize(records[thr], thr, args.conf)

    metrics_dir = ensure_dir(REPORTS_DIR / "metrics")
    out_json = metrics_dir / f"D01_size_recall_{ts}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    (metrics_dir / "D01_size_recall_latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    pred_dir = ensure_dir(EXPERIMENTS_DIR / "predictions" / "d01")
    csv_path = pred_dir / f"test_match_per_image_{ts}.csv"
    fields = ["image_id", "n_gt", "n_pred"] + [
        f"{k}_{str(t).replace('.', '')}"
        for t in IOU_THRESHOLDS
        for k in ("matched", "tp", "fp")
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_image_csv)

    for thr in IOU_THRESHOLDS:
        s = report["thresholds"][str(thr)]["overall"]
        print(f"[IoU {thr}] GT={s['gt']} 召回={s['recall']:.4f} "
              f"预测={s['pred']} 精确率={s['precision']:.4f} FP={s['fp']}")
        bs = report["thresholds"][str(thr)]["by_size"]
        print("  按尺寸:", {k: round(v["recall"], 4) for k, v in bs.items()})
    print(f"明细: {csv_path}")
    print(f"指标: {out_json}")


if __name__ == "__main__":
    main()
