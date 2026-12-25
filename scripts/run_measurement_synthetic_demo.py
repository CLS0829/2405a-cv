"""工单03-1 任务4：精密测量合成链路演示与报告生成。

运行：
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\run_measurement_synthetic_demo.py

产出（均入库，图像为合成图）：
    reports/measurement/synthetic_demo_<时间戳>.json
    reports/measurement/latest.json
    reports/figures/measurement_<case>.png

红线：输入全部为程序生成的 synthetic 图像，只能证明算法链路与像素级正确性，
不能作为真实相机 ±0.10mm 计量精度的证据；真实精度需标定板+标准件 GT。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.paths import CONFIGS_DIR, REPORTS_DIR, ensure_dir
from src.vision.measurement import (
    measure_image,
    render_disc_part,
    render_rect_part,
    render_two_holes,
)
from src.vision.measurement.calibration import (
    _object_points,
    calibrate_from_points,
)
from src.vision.measurement.edges import extract_edge_mask, to_gray


def render_case(render_cfg: dict):
    kind = render_cfg["kind"]
    cfg = {k: v for k, v in render_cfg.items() if k != "kind"}
    if kind == "rect":
        return render_rect_part(**cfg)
    if kind == "disc":
        return render_disc_part(**cfg)
    if kind == "two_holes":
        return render_two_holes(**cfg)
    if kind == "black":
        w = int(cfg.get("width_px", 640))
        h = int(cfg.get("height_px", 480))
        return np.zeros((h, w, 3), dtype=np.uint8), {
            "data_source": "synthetic", "kind": "black"
        }
    raise ValueError(f"未知渲染类型: {kind}")


def annotate(image, report: dict, max_items: int = 4) -> np.ndarray:
    """在图上用英文标注测量结果（OpenCV 不支持中文，避免乱码方块）。"""
    canvas = image.copy()
    y = 28
    color = {"OK": (0, 180, 0), "NG": (0, 0, 220), "UNKNOWN": (0, 160, 220)}
    cv2.putText(canvas, f"src={report['data_source']} overall={report['overall_status']}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y += 26
    for m in report["measurements"][:max_items]:
        meas = m["measured_mm"]
        text = (f"{m['item']}: "
                f"{meas:.3f}mm" if isinstance(meas, (int, float)) else f"{m['item']}: N/A")
        if m.get("error_abs_mm") is not None:
            text += f" err={m['error_abs_mm']:.3f}"
        text += f" [{m['status']}]"
        c = color.get(m["status"], (255, 255, 255))
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, c, 2)
        y += 24
    return canvas


def make_figure(image, report: dict) -> np.ndarray:
    gray = to_gray(image)
    edges = extract_edge_mask(gray)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    left = annotate(image, report)
    # 高度对齐后横向拼接
    h = max(left.shape[0], edge_bgr.shape[0])
    def pad(im):
        if im.shape[0] == h:
            return im
        pad = np.zeros((h - im.shape[0], im.shape[1], 3), np.uint8)
        return np.vstack([im, pad])
    return np.hstack([pad(left), pad(edge_bgr)])


def synthetic_calibration(pattern=(9, 6), square_mm=25.0) -> dict:
    """用已知内参的合成投影验证标定数学（非真实相机标定）。"""
    image_size = (640, 480)
    fx = fy = 600.0
    k_true = np.array([[fx, 0, 320], [0, fy, 240], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)
    obj = _object_points(tuple(pattern), square_mm)
    rng = np.random.default_rng(7)
    objs, imgs = [], []
    for _ in range(8):
        rvec = rng.uniform(-0.35, 0.35, 3).astype(np.float64)
        tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40),
                         rng.uniform(380, 460)], dtype=np.float64)
        pts, _ = cv2.projectPoints(obj, rvec, tvec, k_true, dist)
        objs.append(obj.copy())
        imgs.append(pts)
    res = calibrate_from_points(
        objs, imgs, image_size, pattern_size=tuple(pattern),
        square_size_mm=square_mm, source="synthetic",
    )
    k_est = np.asarray(res.camera_matrix)
    return {
        "source": "synthetic",
        "n_views": res.n_images,
        "reprojection_rms_px": res.rms,
        "fx_relative_error": abs(k_est[0, 0] - fx) / fx,
        "fy_relative_error": abs(k_est[1, 1] - fy) / fy,
        "note": "合成理想投影，仅验证标定算法；真实重投影误差需实拍棋盘格。",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIGS_DIR / "measurement" / "synthetic_demo.json"))
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    scale = cfg.get("scale_mm_per_pixel")

    out_dir = ensure_dir(REPORTS_DIR / "measurement")
    fig_dir = ensure_dir(REPORTS_DIR / "figures")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_doc = {
        "data_source": "synthetic",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scale_mm_per_pixel": scale,
        "disclaimer": cfg.get("_disclaimer"),
        "calibration_synthetic": synthetic_calibration(
            tuple(cfg.get("chessboard_pattern", [9, 6])),
            float(cfg.get("square_size_mm", 25.0)),
        ),
        "cases": [],
    }

    print(f"{'case':28s} {'item':20s} {'meas_mm':>10s} {'abs_err':>9s} {'status':8s}")
    for case in cfg["cases"]:
        image, meta = render_case(case["render"])
        case_scale = case.get("scale_mm_per_pixel", scale)
        report = measure_image(
            image,
            case["specs"],
            scale_mm_per_pixel=case_scale,
            data_source="synthetic",
            sample_id=case["name"],
        )
        report["title"] = case.get("title")
        report["ground_truth"] = meta.get("ground_truth_mm")
        report_doc["cases"].append({"name": case["name"], "report": report})

        if case["render"]["kind"] != "black":
            fig = make_figure(image, report)
            fig_path = fig_dir / f"measurement_{case['name']}.png"
            # Windows 中文路径下 cv2.imwrite 可能静默失败，改用编码+tofile。
            ok, buf = cv2.imencode(".png", fig)
            if ok:
                buf.tofile(str(fig_path))
            else:
                print(f"[WARN] 标注图编码失败: {fig_path}")

        for m in report["measurements"]:
            meas = f"{m['measured_mm']:.4f}" if m["measured_mm"] is not None else "None"
            err = f"{m['error_abs_mm']:.4f}" if m["error_abs_mm"] is not None else "-"
            print(f"{case['name']:28s} {m['item']:20s} {meas:>10s} {err:>9s} {m['status']:8s}")

    out_json = out_dir / f"synthetic_demo_{ts}.json"
    out_json.write_text(json.dumps(report_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "latest.json").write_text(
        json.dumps(report_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nJSON: {out_json}")
    print(f"FIG : {fig_dir / 'measurement_*.png'}")
    print("注意：全部为 synthetic 合成结果，不代表真实计量精度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
