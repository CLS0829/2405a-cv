"""D01 检测效果可视化：左 GT 绿框，右模型预测框（含类名/置信度）。

默认挑误检最多的 3 张 + 1 张低误检图，输出到 reports/figures/d01_preview/。
仅用于人工查看 Badcase，不参与任何指标计算。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.common.paths import EXPERIMENTS_DIR, PROJECT_ROOT, REPORTS_DIR, dataset_dir
from src.data.d01_deeppcb import CLASS_NAMES

OUT_DIR = REPORTS_DIR / "figures" / "d01_preview"


def load_test_rows():
    with (dataset_dir("D01") / "splits" / "test.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_gt(stem: str, w: int, h: int):
    p = (dataset_dir("D01") / "processed" / "yolo" / "labels" / "test"
         / f"{stem}.txt")
    boxes = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) != 5:
                continue
            c = int(float(v[0]))
            cx, cy, nw, nh = map(float, v[1:])
            boxes.append((c, (cx - nw / 2) * w, (cy - nh / 2) * h,
                          (cx + nw / 2) * w, (cy + nh / 2) * h))
    return boxes


def pick_ids():
    pred_dir = EXPERIMENTS_DIR / "predictions" / "d01"
    files = sorted(pred_dir.glob("test_match_per_image_*.csv"),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        return []
    with files[-1].open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    top_fp = sorted(rows, key=lambda r: int(r["fp_033"]), reverse=True)[:3]
    clean = sorted([r for r in rows if int(r["fp_033"]) == 0],
                   key=lambda r: int(r["n_gt"]), reverse=True)
    ids = [r["image_id"] for r in top_fp]
    if clean:
        ids.append(clean[0]["image_id"])
    # 去重保序
    seen, uniq = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    return uniq


def draw_gt(img: Image.Image, boxes) -> Image.Image:
    d = ImageDraw.Draw(img)
    for c, x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=2)
        d.text((x1, max(0, y1 - 12)), CLASS_NAMES[c], fill=(0, 180, 0))
    return img


def main():
    latest = REPORTS_DIR / "metrics" / "D01_yolov8n_latest.json"
    weights = json.loads(latest.read_text(encoding="utf-8"))["best_pt"]
    from ultralytics import YOLO
    model = YOLO(weights)

    rows = load_test_rows()
    ids = pick_ids() or list(rows)[:4]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = []
    for image_id in ids:
        row = rows[image_id]
        w, h = int(row["width"]), int(row["height"])
        img_path = PROJECT_ROOT / row["path"]
        gt_img = Image.open(img_path).convert("RGB").resize((640, 640))
        stem = Path(row["path"]).stem
        gt_img = draw_gt(gt_img, load_gt(stem, w, h))

        res = model.predict(source=str(img_path), conf=0.25, verbose=False,
                           save=False)[0]
        pred_img = Image.fromarray(res.plot()[..., ::-1]).resize((640, 640))

        combo = Image.new("RGB", (1280, 672), (255, 255, 255))
        combo.paste(gt_img, (0, 32))
        combo.paste(pred_img, (640, 32))
        d = ImageDraw.Draw(combo)
        d.text((8, 8), f"{image_id}  GT(green)", fill=(0, 150, 0))
        d.text((648, 8), "Prediction", fill=(200, 0, 0))
        out = OUT_DIR / f"{image_id}_gt_vs_pred.jpg"
        combo.save(out, quality=90)
        saved.append(str(out))
        print(out)


if __name__ == "__main__":
    main()
