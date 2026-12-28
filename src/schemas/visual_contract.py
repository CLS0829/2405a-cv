"""工单03-1 任务⑤：视觉结果统一 Schema 与 D02/D03 映射。

工单建议结构（字段名与层级保持一致）：

    {
      "sample_id": "...",
      "dataset_id": "D01|D02|D03|...",
      "task_type": "visual_inspection",
      "model_version": "...",
      "inspection_result": {"status": "OK|NG|UNKNOWN"},
      "defects": [{"class_name": ..., "confidence": ..., "bbox": [x1,y1,x2,y2]}],
      "anomaly_score": float | null,
      "measurements": [
        {"item", "measured_mm", "reference_mm",
         "tolerance_min_mm", "tolerance_max_mm", "status": "OK|NG|UNKNOWN"}
      ]
    }

硬性纪律（工单03-1 字段说明 + 一票否决）：
- 不同数据集不适用的字段用 null 或空数组，**不得伪造**。
- D02 PatchCore 输出图像异常分数与像素热力图，没有目标检测框/缺陷类别实例，
  因此 defects=[]；热力图是“模型关注区域”，不能当成检测框或真实分割掩码。
- D03 只有图像级 OK/NG 标签，没有 bbox/像素 mask：NG 时给一条 bbox=null 的
  图像级分类记录，完整概率放 classification；Grad-CAM 不得作为真实缺陷掩码。
- 精密测量在没有标定/标准件真实尺寸 GT 时，measurements 留空或 measured_mm=null，
  不得用像素距离编造毫米结果（测量模块见 src/vision/measurement，且须标 synthetic）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# 统一判定状态。UNKNOWN 用于信息不足（如未提供公差/测量值缺失），不强行 OK/NG。
STATUS_OK = "OK"
STATUS_NG = "NG"
STATUS_UNKNOWN = "UNKNOWN"

_NG_TOKENS = {"NG", "ANOMALY", "DEFECT", "BAD", "1"}
_OK_TOKENS = {"OK", "NORMAL", "0"}


class InspectionResult(BaseModel):
    status: str = Field(..., description="综合判定：OK / NG / UNKNOWN")


class Defect(BaseModel):
    """缺陷实例。bbox 约定为像素坐标 [x1, y1, x2, y2]；无定位能力时为 null。"""

    class_name: str
    confidence: Optional[float] = None
    bbox: Optional[List[float]] = None


class Measurement(BaseModel):
    """单项目尺寸测量与公差判定，单位统一为 mm。

    误差/方法/数据来源为工单03-1 任务4 要求的扩展字段，均可选，
    不破坏工单03-0 的核心结构；无法测量时 measured_mm=None、status=UNKNOWN。
    """

    item: str
    measured_mm: Optional[float] = None
    reference_mm: Optional[float] = None
    tolerance_min_mm: Optional[float] = None
    tolerance_max_mm: Optional[float] = None
    status: str = STATUS_UNKNOWN
    unit: str = "mm"
    # 带符号偏差（测量-标准）、绝对误差、相对误差（相对标准值）
    deviation_mm: Optional[float] = None
    error_abs_mm: Optional[float] = None
    error_rel: Optional[float] = None
    # 测量方法/几何类型、数据来源（synthetic/real/unknown）、是否已标定
    method: Optional[str] = None
    data_source: Optional[str] = None
    calibrated: Optional[bool] = None
    confidence: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)
    message: Optional[str] = None


class Classification(BaseModel):
    """图像级分类结果（D03）；与带定位的 defects 区分，避免伪造 bbox。"""

    class_name: str
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)


class VisualInspectionResponse(BaseModel):
    sample_id: str
    dataset_id: str
    task_type: str = "visual_inspection"
    model_version: Optional[str] = None
    inspection_result: InspectionResult
    defects: List[Defect] = Field(default_factory=list)
    anomaly_score: Optional[float] = None
    measurements: List[Measurement] = Field(default_factory=list)
    # 以下为不破坏工单核心字段的可选证据/上下文字段：
    classification: Optional[Classification] = None
    category: Optional[str] = None
    threshold: Optional[float] = None
    heatmap_url: Optional[str] = None
    latency_ms: Optional[float] = None
    message: Optional[str] = None


def status_from_label(label: Any = None, label_idx: Any = None) -> str:
    """把各数据集标签统一成 OK/NG/UNKNOWN。

    优先使用数值 label_idx（约定 1=缺陷/NG，0=正常/OK）；否则解析文本。
    """
    if label_idx is not None:
        try:
            if int(label_idx) == 1:
                return STATUS_NG
            if int(label_idx) == 0:
                return STATUS_OK
        except (TypeError, ValueError):
            pass
    if label is not None:
        token = str(label).strip().upper()
        if token in _NG_TOKENS:
            return STATUS_NG
        if token in _OK_TOKENS:
            return STATUS_OK
    return STATUS_UNKNOWN


def _sample_id(output: Dict[str, Any], fallback: Optional[str]) -> str:
    return str(
        fallback
        or output.get("case_id")
        or output.get("input_path")
        or output.get("sample_id")
        or "unknown"
    )


def make_measurement(item: str,
                     measured_mm: Optional[float],
                     reference_mm: Optional[float] = None,
                     tolerance_min_mm: Optional[float] = None,
                     tolerance_max_mm: Optional[float] = None,
                     status: Optional[str] = None) -> Measurement:
    """构造测量项；未显式给 status 时按公差上下限自动判定。

    - 缺少实测值或任一边界 -> UNKNOWN（不伪造合格结论）。
    - measured 超出 [min, max] -> NG，否则 OK。
    """
    if status is None:
        if (measured_mm is None or tolerance_min_mm is None
                or tolerance_max_mm is None):
            status = STATUS_UNKNOWN
        else:
            status = (
                STATUS_NG
                if measured_mm < tolerance_min_mm or measured_mm > tolerance_max_mm
                else STATUS_OK
            )
    return Measurement(
        item=str(item),
        measured_mm=_f(measured_mm),
        reference_mm=_f(reference_mm),
        tolerance_min_mm=_f(tolerance_min_mm),
        tolerance_max_mm=_f(tolerance_max_mm),
        status=str(status).upper(),
    )


def _f(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    # NaN/Inf 不允许出现在 JSON 契约里，统一降级为 null。
    if fv != fv or fv in (float("inf"), float("-inf")):
        return None
    return fv


def visual_from_d02(output: Dict[str, Any],
                    sample_id: Optional[str] = None,
                    measurements: Optional[List[Measurement]] = None
                    ) -> VisualInspectionResponse:
    """D02 PatchCore 单图输出 -> 统一契约。

    output 字段来自 D02Predictor.predict_pil_with_map：
    label/label_idx/anomaly_score/threshold_image/model_version/category/latency_ms。
    热力图 URL 由 API 层保存后通过 heatmap_url 传入（也可直接放在 output 中）。
    """
    status = status_from_label(output.get("label"), output.get("label_idx"))
    anomaly_score = _f(output.get("anomaly_score"))
    threshold = _f(output.get("threshold_image", output.get("threshold")))
    heatmap_url = output.get("heatmap_url")

    return VisualInspectionResponse(
        sample_id=_sample_id(output, sample_id),
        dataset_id="D02",
        model_version=output.get("model_version"),
        inspection_result=InspectionResult(status=status),
        # D02 无检测框/缺陷类别实例：不得用热力图连通域伪造 bbox。
        defects=[],
        anomaly_score=anomaly_score,
        measurements=list(measurements or []),
        classification=None,
        category=output.get("category"),
        threshold=threshold,
        heatmap_url=heatmap_url,
        latency_ms=_f(output.get("latency_ms")),
    )


def classification_from_d03(output: Dict[str, Any]) -> Classification:
    label = str(output.get("label", "UNKNOWN"))
    probs: Dict[str, float] = {}
    for key in ("ok_prob", "ng_prob"):
        val = _f(output.get(key))
        if val is not None:
            probs[key.replace("_prob", "")] = val
    return Classification(
        class_name=label,
        confidence=_f(output.get("confidence")),
        probabilities=probs,
    )


def visual_from_d03(output: Dict[str, Any],
                    sample_id: Optional[str] = None,
                    measurements: Optional[List[Measurement]] = None
                    ) -> VisualInspectionResponse:
    """D03 铸件分类输出 -> 统一契约。

    D03 无像素 mask / bbox：NG 时仅给一条 bbox=null 的图像级分类记录，
    完整 OK/NG 概率放在 classification；OK 时 defects 为空数组。
    """
    status = status_from_label(output.get("label"), output.get("label_idx"))
    classification = classification_from_d03(output)

    defects: List[Defect] = []
    if status == STATUS_NG:
        # 图像级“判为 NG”的分类记录；bbox=None 明确表示没有位置标注/检测框。
        defects.append(Defect(
            class_name=str(output.get("label", "NG")),
            confidence=_f(output.get("ng_prob", output.get("confidence"))),
            bbox=None,
        ))

    return VisualInspectionResponse(
        sample_id=_sample_id(output, sample_id),
        dataset_id="D03",
        model_version=output.get("model_version"),
        inspection_result=InspectionResult(status=status),
        defects=defects,
        # D03 输出的是类别概率而非异常距离分，不与 D02 anomaly_score 混用。
        anomaly_score=None,
        measurements=list(measurements or []),
        classification=classification,
        category=output.get("category"),
        threshold=_f(output.get("threshold_ng")),
        heatmap_url=output.get("heatmap_url"),
        latency_ms=_f(output.get("latency_ms")),
    )


def _bbox_to_list(bbox: Any) -> Optional[List[float]]:
    """D01 预测框可能是 {x1,y1,x2,y2} 字典或长度 4 的数组，统一成 [x1,y1,x2,y2]。"""
    if isinstance(bbox, dict):
        try:
            return [_f(bbox["x1"]), _f(bbox["y1"]),
                    _f(bbox["x2"]), _f(bbox["y2"])]
        except (KeyError, TypeError):
            return None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        vals = [_f(x) for x in bbox]
        return vals if all(v is not None for v in vals) else None
    return None


def visual_from_d01(output: Dict[str, Any],
                    sample_id: Optional[str] = None,
                    measurements: Optional[List[Measurement]] = None
                    ) -> VisualInspectionResponse:
    """D01 DeepPCB 目标检测输出 -> 统一契约。

    - 每个检测框映射为一条带像素 bbox 的 Defect（区别于 D02 热力图/D03 图像级分类）；
    - 该模型没有单一图像异常距离分，anomaly_score=None，不拿最高置信度冒充；
    - 检出 >=1 框记 NG；当前 conf 阈值下 0 框记 OK，但在 message 明确这是模型工作点
      判定、存在漏检可能，不替代人工复核（不把“未检出”宣称为“绝对合格”）。
    """
    raw_detections = output.get("detections") or []
    defects: List[Defect] = []
    for d in raw_detections:
        if not isinstance(d, dict):
            continue
        defects.append(Defect(
            class_name=str(d.get("class_name", "unknown")),
            confidence=_f(d.get("confidence")),
            bbox=_bbox_to_list(d.get("bbox")),
        ))

    count = output.get("count")
    try:
        count = int(count) if count is not None else len(defects)
    except (TypeError, ValueError):
        count = len(defects)

    threshold = _f(output.get("conf_thr"))
    if count > 0:
        status = STATUS_NG
        thr_txt = f"（conf={threshold:g}）" if threshold is not None else ""
        message = f"模型检出 {count} 个缺陷框{thr_txt}，判为 NG；框坐标为原图像素坐标。"
    else:
        status = STATUS_OK
        thr_txt = f"当前 conf 阈值 {threshold:g} 下" if threshold is not None else "当前阈值下"
        message = (f"{thr_txt}未检出缺陷框，按模型工作点记为 OK；"
                   "检测存在漏检可能，该结论不替代人工复核与 Golden 验收。")

    return VisualInspectionResponse(
        sample_id=_sample_id(output, sample_id),
        dataset_id="D01",
        model_version=output.get("model_version"),
        inspection_result=InspectionResult(status=status),
        defects=defects,
        # 检测模型输出的是框与类别概率，不是异常距离分；不与 D02 anomaly_score 混用。
        anomaly_score=None,
        measurements=list(measurements or []),
        classification=None,
        category=None,
        threshold=threshold,
        heatmap_url=None,
        latency_ms=_f(output.get("latency_ms")),
        message=message,
    )
