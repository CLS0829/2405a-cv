"""工单03-1 任务4：工业视觉精密测量。

完整链路：相机标定 -> 畸变校正 -> 边缘/亚像素定位 -> 几何计算 -> 公差判定。

重要纪律（工单03-1 一票否决项）：
- 没有真实标定板/标准件尺寸 Ground Truth 时，只能用明确标注 ``synthetic``
  的合成图验证算法链路是否正确，**不能宣称达到 ±0.10mm 等真实计量精度**。
- 缺少像素-毫米映射（未标定/未知参考尺寸）时，测量结果必须是 UNKNOWN 且
  measured_mm=None，不能把像素距离直接当成毫米。
- 图像质量不合格、目标缺失或视角异常时，必须给出警告或要求重新标定，
  不得静默输出一个看似精确的无效尺寸。
"""

from .geometry import (
    distance_px,
    mm_from_px,
    absolute_error_mm,
    relative_error,
    judge_tolerance,
    rect_geometry,
    circle_geometry,
    center_distance_px,
    parallel_line_distance_px,
)
from .calibration import (
    CalibrationResult,
    CalibrationError,
    find_chessboard_corners,
    calibrate_chessboard,
    pixel_scale_from_chessboard,
    undistort_image,
)
from .edges import (
    ImageQuality,
    check_image_quality,
    extract_edge_mask,
    subpixel_refine_points,
    find_part_contours,
)
from .engine import MeasurementEngine, MeasurementSpec, measure_image
from .synthetic import (
    render_chessboard,
    render_rect_part,
    render_disc_part,
    render_two_holes,
    SYNTHETIC_SOURCE,
)

__all__ = [
    # geometry
    "distance_px",
    "mm_from_px",
    "absolute_error_mm",
    "relative_error",
    "judge_tolerance",
    "rect_geometry",
    "circle_geometry",
    "center_distance_px",
    "parallel_line_distance_px",
    # calibration
    "CalibrationResult",
    "CalibrationError",
    "find_chessboard_corners",
    "calibrate_chessboard",
    "pixel_scale_from_chessboard",
    "undistort_image",
    # edges
    "ImageQuality",
    "check_image_quality",
    "extract_edge_mask",
    "subpixel_refine_points",
    "find_part_contours",
    # engine
    "MeasurementEngine",
    "MeasurementSpec",
    "measure_image",
    # synthetic
    "render_chessboard",
    "render_rect_part",
    "render_disc_part",
    "render_two_holes",
    "SYNTHETIC_SOURCE",
]
