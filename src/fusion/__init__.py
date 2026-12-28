"""工单03-3 视觉/尺寸/音频多模态融合。

模块划分：
- schema：统一关联 ID、配对类型（real/synthetic）、单模态结果与融合输出结构；
- association：product/inspection 关联校验、真实/模拟/未配对清单隔离；
- rules：可解释的确定性规则/决策融合与冲突、低置信、缺失门控。

诚信边界：D03 图片与 D04 音频不是天然配对数据，没有同产品/同批次同步采集证据时
只能标 synthetic；规则引擎只消费各模态真实模型输出，自身不产生检测指标，也不把
模拟配对结果表述为真实多模态效果。
"""
from .schema import (
    RULE_VERSION,
    PAIR_REAL,
    PAIR_SYNTHETIC,
    STATUS_OK,
    STATUS_NG,
    STATUS_UNKNOWN,
    QUALITY_OK,
    QUALITY_NG,
    QUALITY_REVIEW,
    QUALITY_STATUSES,
    MODALITIES,
    DEFAULT_LOW_CONF_THRESHOLD,
    ModalityResult,
    InspectionLink,
    FusionRequest,
    FusionResponse,
    EvidenceSource,
    FusionError,
    ProductMismatchError,
    InvalidPairingError,
)
from .association import (
    validate_link,
    assert_product_consistency,
    partition_links,
)
from .rules import fuse
from .decision import weighted_decision, DEFAULT_WEIGHTS, DECISION_VERSION

__all__ = [
    "RULE_VERSION", "PAIR_REAL", "PAIR_SYNTHETIC",
    "STATUS_OK", "STATUS_NG", "STATUS_UNKNOWN",
    "QUALITY_OK", "QUALITY_NG", "QUALITY_REVIEW", "QUALITY_STATUSES",
    "MODALITIES", "DEFAULT_LOW_CONF_THRESHOLD",
    "ModalityResult", "InspectionLink", "FusionRequest", "FusionResponse",
    "EvidenceSource", "FusionError", "ProductMismatchError",
    "InvalidPairingError", "validate_link", "assert_product_consistency",
    "partition_links", "fuse",
]
