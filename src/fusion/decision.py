"""工单03-3 任务3：决策级加权融合基线（与规则融合对照）。

定位：
- 规则融合 ``rules.fuse`` 能表达“视觉OK×音频NG -> 转人工”“低置信/缺失门控”等语义；
- 加权投票把各模态 NG/OK 证据压成一个连续分数，实现简单、可复现，作为**对照基线**。

重要限制（必须在验收文档写明）：
- 权重与 NG 阈值是初始经验值，**没有真实配对验证集校准**，不代表最优；
- 纯加权无法表达“冲突转人工”，例如视觉高置信 OK、音频高置信 NG 时分数可能落在
  阈值一侧直接给 OK/NG，掩盖需要复核的冲突。因此线上安全判定以 rules.fuse 为准，
  本模块仅用于实验对比与后续权重搜索，不单独作为最终质检结论。
"""
from __future__ import annotations

from typing import Dict, Optional

from .schema import (
    MODALITIES, STATUS_OK, STATUS_NG, STATUS_UNKNOWN,
    ModalityResult,
)

# 初始经验权重；后续只能用真实配对验证集搜索/校准并记录版本，不得用测试集调。
DEFAULT_WEIGHTS: Dict[str, float] = {
    "visual": 0.40,
    "measurement": 0.30,
    "audio": 0.30,
}
DECISION_VERSION = "weighted_decision.v1.0"


def _effective_confidence(name: str, m: ModalityResult):
    """返回该模态可用于加权的置信强度；不可信/无置信度时返回 None（不投票）。"""
    if name == "measurement":
        ev = m.evidence if isinstance(m.evidence, dict) else {}
        calibrated = ev.get("calibrated") is True
        synthetic = str(ev.get("data_source", "")).lower() == "synthetic"
        # 只有完成真实标定的尺寸判定才作为确定性强票；未标定/仿真测量不参与加权定罪。
        if calibrated and not synthetic:
            return 1.0
        return None
    if m.confidence is None:
        return None
    return float(m.confidence)


def weighted_decision(
    modalities: Dict[str, Optional[ModalityResult]],
    weights: Optional[Dict[str, float]] = None,
    ng_threshold: float = 0.5,
) -> Dict[str, object]:
    """加权 NG 投票。

    返回 ng_score = NG加权强度 / (NG+OK加权强度)，以及参与/跳过的模态与原因。
    没有任何有效票时 status=UNKNOWN（不臆造 OK）。
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in MODALITIES})

    ng_weight = 0.0
    ok_weight = 0.0
    used: Dict[str, dict] = {}
    skipped: Dict[str, str] = {}

    for name in MODALITIES:
        m = modalities.get(name)
        if m is None or not m.available or m.status not in (STATUS_OK, STATUS_NG):
            skipped[name] = "缺失/不可用/UNKNOWN"
            continue
        strength = _effective_confidence(name, m)
        if strength is None:
            skipped[name] = "无可用置信度或测量未真实标定，不参与加权"
            continue

        vote = w.get(name, 0.0) * strength
        if m.status == STATUS_NG:
            ng_weight += vote
        else:
            ok_weight += vote
        used[name] = {
            "status": m.status,
            "weight": w.get(name, 0.0),
            "strength": strength,
            "vote": round(vote, 6),
            "source_id": m.source_id,
        }

    total = ng_weight + ok_weight
    if total <= 0:
        return {
            "method": DECISION_VERSION,
            "status": STATUS_UNKNOWN,
            "ng_score": None,
            "ng_weight": 0.0,
            "ok_weight": 0.0,
            "used": used,
            "skipped": skipped,
            "note": "无有效加权票（模态缺失或测量未标定），不能给出确定结论。",
        }

    ng_score = ng_weight / total
    status = STATUS_NG if ng_score >= ng_threshold else STATUS_OK
    return {
        "method": DECISION_VERSION,
        "status": status,
        "ng_score": round(ng_score, 6),
        "ng_weight": round(ng_weight, 6),
        "ok_weight": round(ok_weight, 6),
        "ng_threshold": ng_threshold,
        "used": used,
        "skipped": skipped,
        "note": (
            "加权基线只做分数聚合，不识别跨模态冲突/低置信复核；"
            "安全门控请使用 rules.fuse。权重未经真实配对验证集校准。"
        ),
    }
