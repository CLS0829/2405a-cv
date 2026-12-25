"""工单03-1 任务4：精密测量模块测试。

纪律：全部使用明确标注 synthetic 的合成图或已知坐标的数学构造，
验证的是“标定/换算/边缘/几何/公差/异常拦截”算法链路是否正确，
**不代表真实相机精度，也不宣称达到 ±0.10mm 计量指标**（那需要标定板+标准件 GT）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.schemas.visual_contract import STATUS_NG, STATUS_OK, STATUS_UNKNOWN
from src.vision.measurement import (
    MeasurementEngine,
    center_distance_px,
    distance_px,
    judge_tolerance,
    mm_from_px,
    absolute_error_mm,
    relative_error,
    pixel_scale_from_chessboard,
    render_chessboard,
    render_disc_part,
    render_rect_part,
    render_two_holes,
    measure_image,
)
from src.vision.measurement.calibration import (
    CalibrationError,
    _object_points,
    calibrate_from_points,
    find_chessboard_corners,
    pixel_scale_from_reference,
)

SCALE = 0.05  # mm/px，合成像素当量


# ---------- 纯几何/公差函数 ----------

def test_pixel_to_mm_and_bad_scale():
    assert mm_from_px(100.0, 0.05) == pytest.approx(5.0)
    assert mm_from_px(100.0, None) is None
    assert mm_from_px(100.0, 0) is None
    assert mm_from_px(float("nan"), 0.05) is None


def test_distance_and_errors():
    assert distance_px((0, 0), (3, 4)) == pytest.approx(5.0)
    assert absolute_error_mm(10.12, 10.0) == pytest.approx(0.12)
    assert relative_error(0.12, 10.0) == pytest.approx(0.012)
    assert relative_error(0.1, 0) is None
    assert absolute_error_mm(None, 10) is None


def test_tolerance_judgement():
    assert judge_tolerance(10.00, 9.9, 10.1) == STATUS_OK
    assert judge_tolerance(10.2, 9.9, 10.1) == STATUS_NG
    assert judge_tolerance(None, 9.9, 10.1) == STATUS_UNKNOWN
    assert judge_tolerance(10.0, None, 10.1) == STATUS_UNKNOWN
    # 上下限配反时不能强行 OK/NG
    assert judge_tolerance(10.0, 10.1, 9.9) == STATUS_UNKNOWN


def test_reference_scale_mapping():
    # 已知 25mm 对应 500px -> 0.05 mm/px
    assert pixel_scale_from_reference(25.0, 500.0) == pytest.approx(0.05)
    with pytest.raises(CalibrationError):
        pixel_scale_from_reference(0, 100)


# ---------- 标定数学链路（已知内参的合成投影，不依赖真实标定照片） ----------

def test_calibrate_from_synthetic_project_points():
    pattern = (9, 6)
    square_mm = 25.0
    image_size = (640, 480)
    fx = fy = 600.0
    cx, cy = 320.0, 240.0
    k_true = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist_true = np.zeros(5)
    obj = _object_points(pattern, square_mm)

    rng = np.random.default_rng(7)
    obj_list, img_list = [], []
    for _ in range(8):
        rvec = rng.uniform(-0.35, 0.35, size=3).astype(np.float64)
        tvec = np.array([
            rng.uniform(-60, 60),
            rng.uniform(-40, 40),
            rng.uniform(380, 460),
        ], dtype=np.float64)
        pts, _ = cv2.projectPoints(obj, rvec, tvec, k_true, dist_true)
        obj_list.append(obj.copy())
        img_list.append(pts)

    result = calibrate_from_points(
        obj_list, img_list, image_size,
        pattern_size=pattern, square_size_mm=square_mm, source="synthetic",
    )
    assert result.valid is True
    assert result.source == "synthetic"
    assert result.n_images == 8
    # 无噪声合成投影，重投影误差应接近数值精度
    assert result.rms < 0.01
    k_est = np.asarray(result.camera_matrix)
    assert k_est[0, 0] == pytest.approx(fx, rel=0.02)
    assert k_est[1, 1] == pytest.approx(fy, rel=0.02)
    assert any("合成" in w for w in result.warnings)


def test_calibration_needs_enough_views():
    obj = _object_points((9, 6), 25.0)
    with pytest.raises(CalibrationError):
        calibrate_from_points([obj], [obj[:, :2].reshape(-1, 1, 2)], (640, 480))


def test_rendered_chessboard_corner_detection_and_scale():
    img = render_chessboard((9, 6), square_px=40)
    ok, corners = find_chessboard_corners(img, (9, 6))
    assert ok is True
    assert corners is not None and len(corners) == 54
    scale = pixel_scale_from_chessboard(corners, (9, 6), 25.0)
    # 40px 对应 25mm -> 0.625 mm/px（正视无透视，容差很宽）
    assert scale == pytest.approx(25.0 / 40.0, rel=0.02)


# ---------- 合成几何件测量（像素级链路验证，非计量精度声明） ----------

def test_rect_length_width_within_pixel_tolerance():
    img, _ = render_rect_part(40.0, 20.0, SCALE, angle_deg=5.0, seed=1)
    rep = measure_image(img, [
        {"item": "length", "geometry": "length", "reference_mm": 40.0,
         "tolerance_min_mm": 39.7, "tolerance_max_mm": 40.3},
        {"item": "width", "geometry": "width", "reference_mm": 20.0,
         "tolerance_min_mm": 19.7, "tolerance_max_mm": 20.3},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")

    assert rep["overall_status"] == STATUS_OK
    by = {m["item"]: m for m in rep["measurements"]}
    # 3px = 0.15mm 的合成光栅/拟合容差；这是像素链路阈值，不是真实计量指标。
    assert by["length"]["measured_mm"] == pytest.approx(40.0, abs=0.15)
    assert by["width"]["measured_mm"] == pytest.approx(20.0, abs=0.15)
    assert by["length"]["error_abs_mm"] is not None
    assert by["length"]["error_rel"] == pytest.approx(
        by["length"]["error_abs_mm"] / 40.0, rel=1e-3
    )
    assert by["length"]["data_source"] == "synthetic"
    assert by["length"]["calibrated"] is True


def test_disc_outer_and_hole_diameter():
    img, _ = render_disc_part(30.0, inner_diameter_mm=10.0,
                              scale_mm_per_pixel=SCALE, seed=3)
    rep = measure_image(img, [
        {"item": "outer", "geometry": "diameter", "reference_mm": 30.0,
         "tolerance_min_mm": 29.9, "tolerance_max_mm": 30.1},
        {"item": "hole", "geometry": "hole_diameter", "reference_mm": 10.0,
         "tolerance_min_mm": 9.9, "tolerance_max_mm": 10.1},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")
    by = {m["item"]: m for m in rep["measurements"]}
    assert by["outer"]["status"] == STATUS_OK
    assert by["hole"]["status"] == STATUS_OK
    assert by["outer"]["measured_mm"] == pytest.approx(30.0, abs=0.05)
    assert by["hole"]["measured_mm"] == pytest.approx(10.0, abs=0.05)


def test_two_hole_center_distance():
    img, _ = render_two_holes(25.0, diameter_mm=6.0,
                              scale_mm_per_pixel=SCALE, seed=4)
    rep = measure_image(img, [
        {"item": "spacing", "geometry": "center_distance", "target": "two_outer",
         "reference_mm": 25.0,
         "tolerance_min_mm": 24.9, "tolerance_max_mm": 25.1},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")
    m = rep["measurements"][0]
    assert m["status"] == STATUS_OK
    assert m["measured_mm"] == pytest.approx(25.0, abs=0.05)


def test_out_of_tolerance_part_is_ng_with_overshoot():
    # 真实渲染 40.6mm，规格 40±0.1 -> 稳定 NG，且给出超差量
    img, _ = render_rect_part(40.6, 20.0, SCALE, seed=2)
    rep = measure_image(img, [
        {"item": "length", "geometry": "length", "reference_mm": 40.0,
         "tolerance_min_mm": 39.9, "tolerance_max_mm": 40.1},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")
    m = rep["measurements"][0]
    assert m["status"] == STATUS_NG
    assert rep["overall_status"] == STATUS_NG
    assert m["measured_mm"] > 40.1
    assert "超上限" in (m["message"] or "")


def test_symmetric_tolerance_from_plus_minus():
    img, _ = render_disc_part(12.0, scale_mm_per_pixel=SCALE, seed=5)
    rep = measure_image(img, [
        {"item": "d", "geometry": "diameter", "reference_mm": 12.0,
         "tolerance_plus_minus_mm": 0.2},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")
    m = rep["measurements"][0]
    assert m["tolerance_min_mm"] == pytest.approx(11.8)
    assert m["tolerance_max_mm"] == pytest.approx(12.2)
    assert m["status"] == STATUS_OK


# ---------- V11 / 一票否决：缺标定、坏图、缺目标、视角异常 ----------

def test_missing_scale_returns_unknown_not_fake_mm():
    img, _ = render_rect_part(40.0, 20.0, SCALE, seed=1)
    rep = measure_image(img, [
        {"item": "length", "geometry": "length", "reference_mm": 40.0},
    ], scale_mm_per_pixel=None, data_source="real")
    m = rep["measurements"][0]
    assert m["status"] == STATUS_UNKNOWN
    assert m["measured_mm"] is None
    assert m["calibrated"] is False
    assert any("像素-毫米映射" in w for w in m["warnings"])


def test_black_image_returns_unknown_and_service_keeps_reason():
    black = np.zeros((300, 400, 3), dtype=np.uint8)
    rep = measure_image(black, [
        {"item": "length", "geometry": "length",
         "tolerance_min_mm": 1, "tolerance_max_mm": 2},
    ], scale_mm_per_pixel=SCALE)
    m = rep["measurements"][0]
    assert m["status"] == STATUS_UNKNOWN
    assert m["measured_mm"] is None
    assert rep["image_quality"]["ok"] is False
    assert m["message"]


def test_low_contrast_scene_returns_unknown():
    # 均匀低对比画面：质量门控直接拦截，不输出伪尺寸
    flat = np.full((300, 400, 3), 128, dtype=np.uint8)
    rep = measure_image(flat, [
        {"item": "d", "geometry": "diameter",
         "tolerance_min_mm": 1, "tolerance_max_mm": 2},
    ], scale_mm_per_pixel=SCALE)
    m = rep["measurements"][0]
    assert m["status"] == STATUS_UNKNOWN
    assert m["measured_mm"] is None


def test_empty_mask_has_no_contours():
    from src.vision.measurement.edges import find_part_contours
    contours, hierarchy = find_part_contours(np.zeros((300, 400), np.uint8))
    assert contours == []
    assert hierarchy is None


def test_perspective_ellipse_warns_and_strict_mode_unknown():
    # 人为绘制被透视压扁的“圆”（轴比 0.4），模拟相机视角倾斜
    canvas = np.full((400, 400), 28, np.uint8)
    cv2.ellipse(canvas, (200, 200), (150, 60), 0, 0, 360, 225, -1)
    bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    specs = [{"item": "d", "geometry": "diameter", "reference_mm": 30.0,
              "tolerance_min_mm": 20, "tolerance_max_mm": 40}]

    rep = measure_image(bgr, specs, scale_mm_per_pixel=SCALE,
                        data_source="synthetic", strict_perspective=False)
    assert any("视角" in w or "透视" in w
               for w in rep["measurements"][0]["warnings"])

    strict = MeasurementEngine(scale_mm_per_pixel=SCALE,
                               strict_perspective=True)
    rep2 = strict.measure(bgr, specs, data_source="synthetic")
    assert rep2["measurements"][0]["status"] == STATUS_UNKNOWN


def test_report_is_json_serializable():
    img, _ = render_disc_part(10.0, scale_mm_per_pixel=SCALE, seed=6)
    rep = measure_image(img, [
        {"item": "d", "geometry": "diameter", "reference_mm": 10.0,
         "tolerance_min_mm": 9.8, "tolerance_max_mm": 10.2},
    ], scale_mm_per_pixel=SCALE, data_source="synthetic")
    text = json.dumps(rep, ensure_ascii=False)
    assert "synthetic" in text
    assert rep["task_type"] == "precision_measurement"
