"""相机标定、像素当量与畸变校正（OpenCV Calibration 路线）。

真实使用流程（需打印/显示已知方格尺寸的棋盘格，从不同角度拍 >=10 张）::

    python scripts/calibrate_camera.py --images "datasets/calib/*.jpg" \
        --pattern 9x6 --square-mm 25 --out configs/measurement/calibration.json

当前仓库没有真实标定板照片，因此本模块只提供：
1. 可直接用于真实标定的完整实现；
2. 用合成棋盘格（source="synthetic"）验证数学链路的测试/演示。
合成标定的低重投影误差**不能**代表真实相机/镜头的计量精度。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


class CalibrationError(RuntimeError):
    """标定数据不足或标定失败。"""


@dataclass
class CalibrationResult:
    valid: bool = False
    source: str = "unknown"  # real / synthetic / unknown
    rms: Optional[float] = None
    image_size: Optional[List[int]] = None  # [width, height]
    pattern_size: List[int] = field(default_factory=lambda: [9, 6])  # [cols, rows] 内角点
    square_size_mm: Optional[float] = None
    scale_mm_per_pixel: Optional[float] = None
    camera_matrix: Optional[List[List[float]]] = None
    dist_coeffs: Optional[List[List[float]]] = None
    n_images: int = 0
    per_image_reproj_error: List[float] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> "CalibrationResult":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def camera_matrix_array(self) -> Optional[np.ndarray]:
        if self.camera_matrix is None:
            return None
        return np.asarray(self.camera_matrix, dtype=np.float64)

    def dist_array(self) -> Optional[np.ndarray]:
        if self.dist_coeffs is None:
            return None
        return np.asarray(self.dist_coeffs, dtype=np.float64)


def find_chessboard_corners(image: np.ndarray,
                            pattern_size: Tuple[int, int] = (9, 6)
                            ) -> Tuple[bool, Optional[np.ndarray]]:
    """检测棋盘格内角点并做亚像素细化。

    pattern_size = (列内角点数, 行内角点数)，例如 9x6。
    返回 (是否找到, corners[N,1,2] float32)。
    """
    if image is None or getattr(image, "size", 0) == 0:
        return False, None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found or corners is None:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        1e-3,
    )
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def _object_points(pattern_size: Tuple[int, int], square_size_mm: float) -> np.ndarray:
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] *= float(square_size_mm)
    return objp


def calibrate_chessboard(images: Sequence[np.ndarray],
                         pattern_size: Tuple[int, int] = (9, 6),
                         square_size_mm: float = 25.0,
                         source: str = "real") -> CalibrationResult:
    """用多张棋盘格图像标定内参与畸变系数。

    至少需要 3 张不同姿态（实际建议 >=10 张），否则抛 CalibrationError。
    RMS 为重投影总误差（像素），越小越好；合成理想图像通常接近 0。
    """
    if square_size_mm is None or square_size_mm <= 0:
        raise CalibrationError("square_size_mm 必须为正数（棋盘单格真实边长）")

    obj_template = _object_points(pattern_size, square_size_mm)
    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    image_size = None
    used = 0

    for img in images:
        ok, corners = find_chessboard_corners(img, pattern_size)
        if not ok:
            continue
        if image_size is None:
            h, w = img.shape[:2]
            image_size = [int(w), int(h)]
        obj_points.append(obj_template.copy())
        img_points.append(corners)
        used += 1

    if used < 3:
        raise CalibrationError(
            f"仅成功检测到 {used} 张棋盘格，至少需要 3 张不同姿态图像（建议 >=10）"
        )

    if image_size is None:
        raise CalibrationError("没有可用的标定图像尺寸")

    return calibrate_from_points(
        obj_points,
        img_points,
        tuple(image_size),
        pattern_size=pattern_size,
        square_size_mm=square_size_mm,
        source=source,
    )


def calibrate_from_points(obj_points: Sequence[np.ndarray],
                          img_points: Sequence[np.ndarray],
                          image_size: Tuple[int, int],
                          pattern_size: Tuple[int, int] = (9, 6),
                          square_size_mm: float = 25.0,
                          source: str = "real") -> CalibrationResult:
    """从三维物点/二维像点直接标定（便于用已知内参的合成投影验证数学链路）。"""
    used = len(obj_points)
    if used < 3:
        raise CalibrationError(f"标定视角仅 {used} 组，至少需要 3 组")

    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(
        list(obj_points), list(img_points), tuple(image_size), None, None
    )

    per_image_errors: List[float] = []
    for i in range(used):
        projected, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], k, dist
        )
        err = cv2.norm(img_points[i], projected, cv2.NORM_L2) / len(projected)
        per_image_errors.append(float(err))

    warnings: List[str] = []
    if used < 10:
        warnings.append(
            f"仅 {used} 个标定视角，姿态覆盖可能不足；真实计量建议 >=10 张并覆盖四角与不同倾角。"
        )
    if source == "synthetic":
        warnings.append("合成标定结果仅验证算法链路，不代表真实相机/镜头计量精度。")

    return CalibrationResult(
        valid=True,
        source=source,
        rms=float(rms),
        image_size=[int(image_size[0]), int(image_size[1])],
        pattern_size=[int(pattern_size[0]), int(pattern_size[1])],
        square_size_mm=float(square_size_mm),
        scale_mm_per_pixel=None,
        camera_matrix=np.asarray(k).tolist(),
        dist_coeffs=np.asarray(dist).tolist(),
        n_images=used,
        per_image_reproj_error=per_image_errors,
        warnings=warnings,
    )


def pixel_scale_from_reference(known_length_mm: float,
                               pixel_distance: float) -> float:
    """已知真实长度（标准件/标定块）与其像素长度 -> 像素当量 mm/px。

    这是工单所说“用已知尺寸标准件建立像素-物理映射”的直接实现。
    """
    if known_length_mm <= 0 or pixel_distance <= 0:
        raise CalibrationError("已知长度与像素距离都必须为正数")
    return float(known_length_mm) / float(pixel_distance)


def pixel_scale_from_chessboard(corners: np.ndarray,
                                pattern_size: Tuple[int, int],
                                square_size_mm: float) -> float:
    """由近似正视棋盘格的相邻角点间距中位数估计像素当量（mm/px）。

    注意：倾斜视图下不同位置像素间距不同，本估计只适用于工作距离处近似正视；
    高精度测量应使用同平面已知标准件或标定后的局部单应映射。
    """
    cols, rows = pattern_size
    pts = np.asarray(corners, dtype=np.float64).reshape(rows, cols, 2)
    dists: List[float] = []
    for r in range(rows):
        for c in range(cols - 1):
            dists.append(float(np.linalg.norm(pts[r, c + 1] - pts[r, c])))
    for r in range(rows - 1):
        for c in range(cols):
            dists.append(float(np.linalg.norm(pts[r + 1, c] - pts[r, c])))
    median_px = float(np.median(dists))
    if median_px <= 0:
        raise CalibrationError("棋盘角点间距异常，无法估计像素当量")
    return float(square_size_mm) / median_px


def undistort_image(image: np.ndarray,
                    calibration: Optional[CalibrationResult]
                    ) -> Tuple[np.ndarray, bool]:
    """按内参/畸变系数去畸变。

    没有有效标定时返回原图与 corrected=False，并由上层记录警告；
    不能假装做过畸变校正。
    """
    if calibration is None or not calibration.valid:
        return image, False
    k = calibration.camera_matrix_array()
    dist = calibration.dist_array()
    if k is None or dist is None:
        return image, False
    h, w = image.shape[:2]
    new_k, _ = cv2.getOptimalNewCameraMatrix(k, dist, (w, h), alpha=0.0)
    undistorted = cv2.undistort(image, k, dist, None, new_k)
    return undistorted, True
