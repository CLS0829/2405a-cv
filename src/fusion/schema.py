"""工单03-3 任务1/任务2：多模态关联与融合统一 Schema（版本化）。

对应工单建议字段：inspection_id / product_id / batch_id / pairing_type /
visual_result_id / audio_result_id / timestamp，以及视觉、尺寸、音频三类结果。

设计要点：
- 每个模态都保留 source_id 与 model_version，融合结论可回溯到原始结果（一票否决⑤）；
- 音频 ``anomaly_score``（重构误差/异常距离等）与 ``confidence``（判定置信度）
  是两个不同含义字段，分开存放，不混用（工单03-2 一票否决④同样要求）；
- 模态缺失用 ``available=False`` + status=UNKNOWN 显式表达，不允许静默忽略（M07）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# 规则/Schema 版本：规则或字段语义变更时升版，实验记录必须带版本。
RULE_VERSION = "fusion_rules.v1.0"
SCHEMA_VERSION = "inspection_pair.v1.0"

PAIR_REAL = "real"
PAIR_SYNTHETIC = "synthetic"
PAIRING_TYPES = (PAIR_REAL, PAIR_SYNTHETIC)

# 单模态判定状态。LOW_CONF 不单独作为 status 落库，而由 confidence+阈值在引擎中识别，
# 原始 OK/NG 仍保留，避免丢失模型真实输出。
STATUS_OK = "OK"
STATUS_NG = "NG"
STATUS_UNKNOWN = "UNKNOWN"
MODAL_STATUSES = (STATUS_OK, STATUS_NG, STATUS_UNKNOWN)

# 融合综合结论只有三类：OK / NG / 待复核 REVIEW。
QUALITY_OK = "OK"
QUALITY_NG = "NG"
QUALITY_REVIEW = "REVIEW"
QUALITY_STATUSES = (QUALITY_OK, QUALITY_NG, QUALITY_REVIEW)

MODALITIES = ("visual", "measurement", "audio")

# 低置信门控初始值（与工单03-4 安全门控对齐）；需用验证集校准，不是统计概率阈值。
DEFAULT_LOW_CONF_THRESHOLD = 0.60


class FusionError(ValueError):
    """融合输入/关联不合法的基类错误（API 层映射为 4xx，不产生融合结论）。"""


class ProductMismatchError(FusionError):
    """不同模态证据指向不同 product_id，禁止跨产品融合（M08）。"""


class InvalidPairingError(FusionError):
    """配对关系不成立，例如 real 配对缺少关联证据（M01/M09）。"""


class ModalityResult(BaseModel):
    """单个模态（视觉/尺寸/音频）的检测结果输入。

    evidence 保留该模态原始结构化输出（缺陷框、测量项、音频分数等），
    融合层不丢弃原始证据，也不只保存最终 OK/NG。
    """

    status: str = Field(..., description="OK / NG / UNKNOWN")
    source_id: str = Field(..., description="来源结果ID，如 VIS_001 / MEAS_001 / AUD_001")
    model_version: Optional[str] = None
    confidence: Optional[float] = Field(None, description="判定置信度[0,1]；无则 null")
    anomaly_score: Optional[float] = Field(
        None, description="异常分数（音频重构误差/距离等），与 confidence 不同义"
    )
    available: bool = Field(True, description="False 表示该模态缺失/未产出（M07）")
    message: Optional[str] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class InspectionLink(BaseModel):
    """一次检测事件的关联关系（工单03-3 任务1 统一 ID 体系）。"""

    inspection_id: str
    product_id: str
    batch_id: Optional[str] = None
    timestamp: Optional[str] = None
    pairing_type: str = Field(PAIR_SYNTHETIC, description="real / synthetic")
    # real 配对必须给出关联依据：同产品/同批次/同采集事件/时间窗等。
    correlation_evidence: Optional[str] = None
    visual_result_id: Optional[str] = None
    measurement_result_id: Optional[str] = None
    audio_result_id: Optional[str] = None


class FusionRequest(BaseModel):
    """融合请求：关联关系 + 至多三个模态结果（均可缺，缺失走 M07 门控）。"""

    link: InspectionLink
    visual: Optional[ModalityResult] = None
    measurement: Optional[ModalityResult] = None
    audio: Optional[ModalityResult] = None
    low_conf_threshold: float = DEFAULT_LOW_CONF_THRESHOLD
    # True=三模态为完整质检要求，任一关键模态缺失且无硬 NG 时转 REVIEW；
    # False=允许单模态降级模式（仍在结论中标注缺失）。
    require_all_modalities: bool = True
    # 是否允许 synthetic 配对参与流程演示；允许也会在输出中强制标记且不计真实效果。
    allow_synthetic: bool = True


class EvidenceSource(BaseModel):
    modality: str
    source_id: str
    model_version: Optional[str] = None
    available: bool = True


class FusionResponse(BaseModel):
    """融合输出（工单03-3 任务4/任务5），可被 03-4 Agent 与前端直接消费。"""

    inspection_id: str
    product_id: str
    pairing_type: str
    synthetic: bool
    rule_version: str = RULE_VERSION
    schema_version: str = SCHEMA_VERSION
    quality_status: str
    review_required: bool
    conflict_detected: bool
    conflict_reasons: List[str] = Field(default_factory=list)
    review_reasons: List[str] = Field(default_factory=list)
    # 命中的规则路径（可解释性，工单要求不能只做黑盒平均）。
    decision_path: List[str] = Field(default_factory=list)
    # 保守聚合置信度=可用模态置信度最小值（短板）；不是校准后的模型概率。
    fusion_confidence: Optional[float] = None
    modalities: Dict[str, Optional[ModalityResult]] = Field(default_factory=dict)
    evidence_sources: List[EvidenceSource] = Field(default_factory=list)
    message: str = ""
