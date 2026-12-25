"""相机标定 CLI（工单03-1 任务4 第1步）。

实拍棋盘格后使用（当前仓库无真实标定照片，故仅提供可执行实现）：

    python scripts/calibrate_camera.py \\
        --images "datasets/calib/*.jpg" \\
        --pattern 9x6 --square-mm 25 \\
        --out configs/measurement/calibration_real.json

输出内参 K、畸变系数、重投影 RMS 与每张图误差；RMS 明显偏大或视角不足时
按提示补拍。标定结果 JSON 可被 MeasurementEngine(calibration=...) 加载。
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.measurement.calibration import (
    CalibrationError,
    calibrate_chessboard,
)


def parse_pattern(text: str):
    cols, rows = text.lower().split("x")
    return int(cols), int(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="棋盘格相机标定")
    ap.add_argument("--images", required=True,
                    help="图片通配符，例如 datasets/calib/*.jpg")
    ap.add_argument("--pattern", default="9x6", help="内角点 列x行，如 9x6")
    ap.add_argument("--square-mm", type=float, required=True,
                    help="棋盘单格真实边长(mm)")
    ap.add_argument("--out", default="configs/measurement/calibration.json")
    ap.add_argument("--source", default="real", choices=["real", "synthetic"])
    args = ap.parse_args()

    files = sorted(glob.glob(args.images))
    if not files:
        print(f"[ERROR] 未匹配到图片: {args.images}")
        return 2

    images = []
    for f in files:
        # Windows 中文路径下 cv2.imread 可能返回 None，用 fromfile+imdecode。
        try:
            data = np.fromfile(f, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except OSError:
            img = None
        if img is not None:
            images.append(img)
    print(f"读取图片 {len(images)}/{len(files)} 张，开始检测角点与标定...")

    try:
        result = calibrate_chessboard(
            images,
            pattern_size=parse_pattern(args.pattern),
            square_size_mm=args.square_mm,
            source=args.source,
        )
    except CalibrationError as e:
        print(f"[ERROR] 标定失败: {e}")
        return 1

    out_path = result.save_json(args.out)
    print(f"标定成功：使用 {result.n_images} 张，RMS={result.rms:.4f} px")
    if result.per_image_reproj_error:
        worst = max(result.per_image_reproj_error)
        print(f"单图最大重投影误差: {worst:.4f} px")
    for w in result.warnings:
        print(f"[WARN] {w}")
    print(f"已保存: {out_path}")
    print("提醒：像素-毫米当量还需同工作距离的已知尺寸标准件/标定块确认。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
