"""精密测量编排引擎：质量门控 -> 去畸变 -> 分割/亚像素边缘 -> 几何 -> 公差。

设计原则（对应工单 V08-V11 与一票否决）：
- 没有像素当量（未标定且未给已知参考尺寸）时，measured_mm=None、UNKNOWN，
  绝不把像素距离冒充毫米。
- 图像质量不合格、目标缺失、视角明显异常时，给出明确警告/UNKNOWN，
  不静默输出无效尺寸。
- 误差与公差全部由留存的真实（或明确标注 synthetic 的）图像计算，可复算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from src.schemas.visual_contract import (
    Measurement,
    STATUS_NG,
    STATUS_OK,
    STATUS_UNKNOWN,
)
from . import geometry as geo
from .calibration import CalibrationResult, undistort_image
from .edges import (
    check_image_quality,
    find_part_contours,
    segment_foreground,
    subpixel_refine_points,
    to_gray,
)

VALID_GEOMETRIES = {
    "length",
    "width",
    "diameter",
    "hole_diameter",
    "center_distance",
}


@dataclass
class MeasurementSpec:
    """单个测量项规格。

    geometry: length / width / diameter / hole_diameter / center_distance
    target:
      - "largest"：最大外轮廓（默认，长度/宽度/外径）
      - "hole"：最大内孔轮廓（孔径）
      - "two_outer"：最大的两个外轮廓（两分离特征的中心距）
      - "two_holes"：最大的两个内孔（同一零件两孔中心距）
    公差可直接给 [tolerance_min_mm, tolerance_max_mm]，
    或给 reference_mm + tolerance_plus_minus_mm 自动生成对称区间。
    """

    item: str
    geometry: str
    reference_mm: Optional[float] = None
    tolerance_min_mm: Optional[float] = None
    tolerance_max_mm: Optional[float] = None
    tolerance_plus_minus_mm: Optional[float] = None
    target: str = "largest"
    roi: Optional[List[int]] = None  # [x1, y1, x2, y2]
    unit: str = "mm"

    def normalized_tolerance(self) -> tuple[Optional[float], Optional[float]]:
        lo, hi = self.tolerance_min_mm, self.tolerance_max_mm
        if (lo is None or hi is None) and self.reference_mm is not None \
                and self.tolerance_plus_minus_mm is not None:
            half = abs(float(self.tolerance_plus_minus_mm))
            ref = float(self.reference_mm)
            lo, hi = ref - half, ref + half
        return lo, hi

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MeasurementSpec":
        return cls(
            item=str(d["item"]),
            geometry=str(d["geometry"]),
            reference_mm=d.get("reference_mm"),
            tolerance_min_mm=d.get("tolerance_min_mm"),
            tolerance_max_mm=d.get("tolerance_max_mm"),
            tolerance_plus_minus_mm=d.get("tolerance_plus_minus_mm"),
            target=str(d.get("target", "largest")),
            roi=d.get("roi"),
            unit=str(d.get("unit", "mm")),
        )


class MeasurementEngine:
    def __init__(self,
                 scale_mm_per_pixel: Optional[float] = None,
                 calibration: Optional[CalibrationResult] = None,
                 polarity: str = "auto",
                 refine_edges: bool = True,
                 min_circle_axis_ratio: float = 0.65,
                 strict_perspective: bool = False):
        self.calibration = calibration
        self.polarity = polarity
        self.refine_edges = refine_edges
        self.min_circle_axis_ratio = min_circle_axis_ratio
        self.strict_perspective = strict_perspective

        if scale_mm_per_pixel is not None:
            self.scale = float(scale_mm_per_pixel)
        elif calibration is not None and calibration.scale_mm_per_pixel:
            self.scale = float(calibration.scale_mm_per_pixel)
        else:
            self.scale = None

    # ---------- 轮廓选择 ----------

    @staticmethod
    def _group_contours(contours, hierarchy):
        outer_idx: List[int] = []
        holes_by_parent: Dict[int, List[int]] = {}
        if hierarchy is None:
            return outer_idx, holes_by_parent
        for i, h in enumerate(hierarchy):
            parent = int(h[3])
            if parent == -1:
                outer_idx.append(i)
            else:
                holes_by_parent.setdefault(parent, []).append(i)
        outer_idx.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
        for p in holes_by_parent:
            holes_by_parent[p].sort(
                key=lambda i: cv2.contourArea(contours[i]), reverse=True
            )
        return outer_idx, holes_by_parent

    def _refined(self, gray: np.ndarray, contour: np.ndarray) -> np.ndarray:
        if not self.refine_edges:
            return contour
        pts = contour.reshape(-1, 2).astype(np.float64)
        refined = subpixel_refine_points(gray, pts)
        return refined.reshape(-1, 1, 2).astype(np.float32)

    def _select_geometries(self, spec: MeasurementSpec,
                           gray: np.ndarray,
                           mask: np.ndarray
                           ) -> tuple[List[dict], List[str]]:
        """返回用于计算的几何信息列表（中心距需要两个）与警告。"""
        contours, hierarchy = find_part_contours(mask)
        warnings: List[str] = []
        if not contours:
            return [], ["未检出清晰的目标轮廓（可能光照不足、ROI 错误或阈值不匹配）"]

        outer_idx, holes_by_parent = self._group_contours(contours, hierarchy)

        def geom_of(idx: int, kind: str) -> dict:
            cnt = self._refined(gray, contours[idx])
            if kind in ("diameter", "hole_diameter", "center_distance"):
                g = geo.circle_geometry(cnt)
            else:
                g = geo.rect_geometry(cnt)
            g["contour_index"] = idx
            return g

        if spec.geometry in ("length", "width", "diameter"):
            if not outer_idx:
                return [], ["未找到外轮廓"]
            g = geom_of(outer_idx[0], spec.geometry)
            if spec.geometry == "diameter" and g.get("axis_ratio", 1.0) < self.min_circle_axis_ratio:
                warnings.append(
                    f"外圆轴比 {g['axis_ratio']:.2f} 明显偏离 1，可能存在视角倾斜/透视畸变，"
                    "建议使用工装正位或重新标定；当前数值可信度下降。"
                )
            return [g], warnings

        if spec.geometry == "hole_diameter":
            hole_idx: Optional[int] = None
            if spec.target == "hole" and outer_idx:
                holes = holes_by_parent.get(outer_idx[0], [])
                if holes:
                    hole_idx = holes[0]
            if hole_idx is None:
                # 退化：直接取所有子轮廓中面积最大者
                all_holes = [i for ids in holes_by_parent.values() for i in ids]
                all_holes.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
                if all_holes:
                    hole_idx = all_holes[0]
            if hole_idx is None:
                return [], ["未找到内孔轮廓（若测量孔径，请确认图像中存在明显内孔）"]
            g = geom_of(hole_idx, "hole_diameter")
            return [g], warnings

        if spec.geometry == "center_distance":
            if spec.target == "two_holes":
                pool = [i for ids in holes_by_parent.values() for i in ids]
                pool.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
                idxs = pool[:2]
            else:  # two_outer（默认两个分离外轮廓）
                idxs = outer_idx[:2]
            if len(idxs) < 2:
                return [], ["中心距测量需要两个目标轮廓，但未同时检出两个"]
            return [geom_of(idxs[0], "center_distance"),
                    geom_of(idxs[1], "center_distance")], warnings

        return [], [f"不支持的几何类型: {spec.geometry}"]

    def _pixel_value(self, spec: MeasurementSpec, geoms: List[dict]) -> float:
        if spec.geometry == "length":
            return geoms[0]["length_px"]
        if spec.geometry == "width":
            return geoms[0]["width_px"]
        if spec.geometry in ("diameter", "hole_diameter"):
            return geoms[0]["diameter_px"]
        if spec.geometry == "center_distance":
            return geo.center_distance_px(geoms[0], geoms[1])
        raise ValueError(f"未知 geometry: {spec.geometry}")

    # ---------- 单项测量 ----------

    def _measure_one(self, spec: MeasurementSpec,
                     gray: np.ndarray,
                     quality_warnings: List[str],
                     data_source: str) -> Measurement:
        lo, hi = spec.normalized_tolerance()
        common = dict(
            item=spec.item,
            reference_mm=spec.reference_mm,
            tolerance_min_mm=lo,
            tolerance_max_mm=hi,
            method=f"opencv:{spec.geometry}",
            data_source=data_source,
            calibrated=self.scale is not None,
        )
        warnings = list(quality_warnings)

        def unknown(message: str) -> Measurement:
            ws = list(warnings)
            if message and message not in ws:
                ws.append(message)
            return Measurement(
                **common,
                measured_mm=None,
                status=STATUS_UNKNOWN,
                warnings=ws,
                message=message,
            )

        if spec.geometry not in VALID_GEOMETRIES:
            return unknown(f"不支持的测量类型 {spec.geometry}")

        if self.scale is None:
            return unknown(
                "缺少像素-毫米映射：请提供标定结果、已知参考尺寸或像素当量，"
                "不能把像素距离直接作为毫米输出。"
            )

        # ROI 裁剪（尺寸是长度量，平移裁剪不影响结果）
        work_gray = gray
        if spec.roi and len(spec.roi) == 4:
            x1, y1, x2, y2 = [int(v) for v in spec.roi]
            h, w = gray.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return unknown(f"ROI 非法: {spec.roi}")
            work_gray = gray[y1:y2, x1:x2]

        mask = segment_foreground(work_gray, polarity=self.polarity)
        geoms, sel_warnings = self._select_geometries(spec, work_gray, mask)
        warnings.extend(sel_warnings)

        if not geoms:
            return unknown("；".join(sel_warnings) or "目标提取失败")

        length_px = self._pixel_value(spec, geoms)
        measured = geo.mm_from_px(length_px, self.scale)
        if measured is None:
            return unknown("像素长度换算失败（像素当量非法）")
        measured = round(measured, 6)

        err_abs = geo.absolute_error_mm(measured, spec.reference_mm)
        deviation = geo.signed_deviation_mm(measured, spec.reference_mm)
        err_rel = geo.relative_error(err_abs, spec.reference_mm)
        status = geo.judge_tolerance(measured, lo, hi)

        message = None
        if status == STATUS_NG and lo is not None and hi is not None:
            if measured > hi:
                message = f"超上限 {measured - hi:.4f} mm（上限 {hi:.4f}）"
            elif measured < lo:
                message = f"低于下限 {lo - measured:.4f} mm（下限 {lo:.4f}）"
        elif status == STATUS_UNKNOWN and (lo is None or hi is None):
            message = "缺少完整公差上下限，仅输出测量值与误差，不做合格判定。"

        # 严格视角模式：透视警告存在时不给 OK/NG，要求重新标定/正位。
        perspective_risk = any("视角倾斜" in w or "透视" in w for w in warnings)
        if perspective_risk and self.strict_perspective:
            status = STATUS_UNKNOWN
            message = "视角/透视异常且为严格模式：请工装正位或重新标定后复测，当前值仅供参考。"

        if data_source == "synthetic":
            warnings.append("合成图像结果，仅验证算法链路，不代表真实计量精度。")

        return Measurement(
            **common,
            measured_mm=measured,
            deviation_mm=round(deviation, 6) if deviation is not None else None,
            error_abs_mm=round(err_abs, 6) if err_abs is not None else None,
            error_rel=round(err_rel, 6) if err_rel is not None else None,
            status=status,
            warnings=warnings,
            message=message,
        )

    # ---------- 编排 ----------

    def measure(self,
                image: np.ndarray,
                specs: Sequence[Union[MeasurementSpec, Dict[str, Any]]],
                sample_id: Optional[str] = None,
                data_source: Optional[str] = None) -> Dict[str, Any]:
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("输入图像为空或无法解码")

        source = data_source or (
            self.calibration.source if self.calibration is not None else None
        ) or "unknown"

        quality = check_image_quality(image)

        # 去畸变（有有效标定才真正执行）
        corrected = image
        corrected_flag = False
        if self.calibration is not None and self.calibration.valid:
            corrected, corrected_flag = undistort_image(image, self.calibration)

        gray = to_gray(corrected)

        top_warnings: List[str] = list(quality.warnings)
        if self.scale is None:
            top_warnings.append(
                "未提供像素当量/标定尺度，所有尺寸项为 UNKNOWN；需标定或已知参考件。"
            )
        if self.calibration is not None and self.calibration.warnings:
            top_warnings.extend(self.calibration.warnings)
        if not corrected_flag and self.calibration is not None:
            top_warnings.append("标定参数无效，未执行畸变校正。")

        spec_objs = [
            s if isinstance(s, MeasurementSpec) else MeasurementSpec.from_dict(s)
            for s in specs
        ]

        measurements: List[Measurement] = []
        for spec in spec_objs:
            if not quality.ok:
                # 硬质量失败：不做边缘拟合，直接 UNKNOWN（V11：不得静默输出无效尺寸）
                m = Measurement(
                    item=spec.item,
                    reference_mm=spec.reference_mm,
                    tolerance_min_mm=spec.tolerance_min_mm,
                    tolerance_max_mm=spec.tolerance_max_mm,
                    status=STATUS_UNKNOWN,
                    method=f"opencv:{spec.geometry}",
                    data_source=source,
                    calibrated=self.scale is not None,
                    warnings=list(quality.reasons) + top_warnings,
                    message="图像质量不合格，未输出尺寸；请检查光照/对焦/遮挡后重拍。",
                )
            else:
                m = self._measure_one(spec, gray, top_warnings, source)
            measurements.append(m)

        statuses = [m.status for m in measurements]
        if STATUS_NG in statuses:
            overall = STATUS_NG
        elif STATUS_UNKNOWN in statuses or not statuses:
            overall = STATUS_UNKNOWN
        else:
            overall = STATUS_OK

        return {
            "sample_id": sample_id or "unknown",
            "task_type": "precision_measurement",
            "data_source": source,
            "calibrated": self.scale is not None,
            "undistorted": corrected_flag,
            "scale_mm_per_pixel": self.scale,
            "overall_status": overall,
            "image_quality": {
                "ok": quality.ok,
                "reasons": quality.reasons,
                "warnings": quality.warnings,
                "mean_brightness": quality.mean_brightness,
                "blur_laplacian_var": quality.blur_laplacian_var,
                "contrast_std": quality.contrast_std,
            },
            "warnings": top_warnings,
            "measurements": [m.model_dump() for m in measurements],
        }


def measure_image(image: np.ndarray,
                  specs: Sequence[Union[MeasurementSpec, Dict[str, Any]]],
                  scale_mm_per_pixel: Optional[float] = None,
                  calibration: Optional[CalibrationResult] = None,
                  sample_id: Optional[str] = None,
                  data_source: Optional[str] = None,
                  **engine_kwargs) -> Dict[str, Any]:
    """函数式快捷入口：单次测量。"""
    engine = MeasurementEngine(
        scale_mm_per_pixel=scale_mm_per_pixel,
        calibration=calibration,
        **engine_kwargs,
    )
    return engine.measure(
        image, specs, sample_id=sample_id, data_source=data_source
    )
