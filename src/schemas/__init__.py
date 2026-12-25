"""工单03-1 统一结果契约（视觉检测/异常/分类/测量）。"""
from .visual_contract import (
    Defect,
    Measurement,
    VisualInspectionResponse,
    classification_from_d03,
    make_measurement,
    status_from_label,
    visual_from_d02,
    visual_from_d03,
)

__all__ = [
    "Defect",
    "Measurement",
    "VisualInspectionResponse",
    "classification_from_d03",
    "make_measurement",
    "status_from_label",
    "visual_from_d02",
    "visual_from_d03",
]
