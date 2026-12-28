"""工单03-3 任务1：统一 ID 关联校验、real/synthetic 隔离与配对清单。

纯函数、无 IO，便于 M01/M08/M09 单测与后续批量配对脚本复用。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .schema import (
    PAIR_REAL, PAIR_SYNTHETIC, PAIRING_TYPES,
    InspectionLink, ModalityResult,
    InvalidPairingError, ProductMismatchError,
)


def validate_link(link: InspectionLink) -> None:
    """校验关联关系本身是否成立。

    - inspection_id/product_id 必填；
    - pairing_type 只能是 real/synthetic；
    - real 必须有可核查的关联证据（同批次/采集事件/时间窗），否则不能冒充真实配对；
    - 关联 ID 与模态结果 source_id 若同时给出，必须一致（M01 可追溯）。
    """
    if not str(link.inspection_id or "").strip():
        raise InvalidPairingError("inspection_id 不能为空")
    if not str(link.product_id or "").strip():
        raise InvalidPairingError("product_id 不能为空")
    if link.pairing_type not in PAIRING_TYPES:
        raise InvalidPairingError(
            f"pairing_type 必须是 {PAIRING_TYPES}，得到 {link.pairing_type!r}"
        )
    if link.pairing_type == PAIR_REAL and not (link.correlation_evidence or "").strip():
        raise InvalidPairingError(
            "pairing_type=real 必须提供 correlation_evidence（同产品/批次/采集事件依据）"
        )


def _evidence_product_id(modality: Optional[ModalityResult]) -> Optional[str]:
    if modality is None:
        return None
    pid = modality.evidence.get("product_id") if isinstance(modality.evidence, dict) else None
    return str(pid) if pid not in (None, "") else None


def assert_product_consistency(
    link: InspectionLink,
    modalities: Dict[str, Optional[ModalityResult]],
) -> None:
    """M08：任一模态证据里若带 product_id，必须与关联主 product_id 相同。

    不同产品的视觉/音频结果禁止融合；不一致直接抛 ProductMismatchError，
    由 API 层转入异常队列/返回 4xx，而不是产出融合结论。
    """
    for name, m in modalities.items():
        pid = _evidence_product_id(m)
        if pid is not None and pid != link.product_id:
            raise ProductMismatchError(
                f"{name} 证据 product_id={pid} 与关联 product_id={link.product_id} 不一致，"
                "拒绝跨产品融合"
            )


def check_result_ids(
    link: InspectionLink,
    modalities: Dict[str, Optional[ModalityResult]],
) -> None:
    """link 上登记的 result_id 与实际模态 source_id 必须对得上（两者都存在时）。"""
    registered = {
        "visual": link.visual_result_id,
        "measurement": link.measurement_result_id,
        "audio": link.audio_result_id,
    }
    for name, expected in registered.items():
        m = modalities.get(name)
        if expected and m is not None and expected != m.source_id:
            raise InvalidPairingError(
                f"{name} 登记结果ID {expected} 与实际 source_id {m.source_id} 不一致"
            )


def partition_links(links: List[InspectionLink]) -> Dict[str, List[Dict[str, Any]]]:
    """把配对清单分成 real / synthetic / incomplete（未配对或关联不完整）。

    - real：pairing_type=real 且有关联证据、且至少登记两个模态结果；
    - synthetic：pairing_type=synthetic（人工/模拟构造，不计入真实效果指标）；
    - incomplete：缺关联证据或结果 ID 不足，进入未配对隔离，不参与真实融合验收。

    返回字典中每项保留原始 link 的 dict，方便写清单文件/接口返回。
    """
    real: List[Dict[str, Any]] = []
    synthetic: List[Dict[str, Any]] = []
    incomplete: List[Dict[str, Any]] = []

    for link in links:
        data = link.model_dump() if hasattr(link, "model_dump") else link.dict()
        result_ids = [
            link.visual_result_id, link.measurement_result_id, link.audio_result_id
        ]
        n_results = sum(1 for x in result_ids if x)
        try:
            validate_link(link)
            valid = True
        except InvalidPairingError:
            valid = False

        if not valid or n_results < 2:
            data["isolation_reason"] = (
                "关联证据缺失" if not valid else "可关联模态结果少于2个（未配对隔离）"
            )
            incomplete.append(data)
        elif link.pairing_type == PAIR_REAL:
            real.append(data)
        else:
            data["isolation_reason"] = "synthetic 模拟配对，不计入真实多模态效果"
            synthetic.append(data)

    return {"real": real, "synthetic": synthetic, "incomplete": incomplete}
