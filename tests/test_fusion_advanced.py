"""工单03-3 决策加权基线 与 特征级融合网络骨架测试。

注意：特征网络未用真实配对训练，这里只验证维度契约、缺失 mask、可反向传播、
存取一致等“工程可训练/可推理”性质，不验证任何准确率（无真实配对数据）。
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.fusion.schema import ModalityResult, STATUS_OK, STATUS_NG, STATUS_UNKNOWN
from src.fusion.decision import weighted_decision
from src.fusion.feature_model import (
    ConcatFusionNet, train_step, predict_proba, save_weights, load_weights,
)


def _m(status, sid, conf=None, **ev):
    return ModalityResult(status=status, source_id=sid, confidence=conf,
                          anomaly_score=None, available=True, evidence=ev)


def _calib(status=STATUS_OK):
    return _m(status, "M1", None, calibrated=True, data_source="real")


# ------------------------- 加权决策基线 ------------------------- #
def test_weighted_all_ok_score_zero():
    out = weighted_decision({
        "visual": _m(STATUS_OK, "V1", 0.95),
        "measurement": _calib(),
        "audio": _m(STATUS_OK, "A1", 0.9),
    })
    assert out["status"] == STATUS_OK
    assert out["ng_score"] == 0.0
    assert set(out["used"]) == {"visual", "measurement", "audio"}


def test_weighted_conflict_can_still_emit_ok_as_baseline_limitation():
    # 视觉+尺寸 OK 权重占优，音频高置信 NG 也可能被加权成 OK：
    # 这正是纯加权“不会转人工”的局限，安全门控以 rules.fuse 为准。
    out = weighted_decision({
        "visual": _m(STATUS_OK, "V1", 0.95),
        "measurement": _calib(),
        "audio": _m(STATUS_NG, "A1", 0.9),
    })
    assert out["status"] == STATUS_OK
    assert 0.0 < out["ng_score"] < 0.5
    assert "不识别跨模态冲突" in out["note"]


def test_weighted_all_ng():
    out = weighted_decision({
        "visual": _m(STATUS_NG, "V1", 0.93),
        "measurement": _calib(STATUS_NG),
        "audio": _m(STATUS_NG, "A1", 0.9),
    })
    assert out["status"] == STATUS_NG
    assert out["ng_score"] == pytest.approx(1.0)


def test_weighted_uncalibrated_measurement_skipped():
    out = weighted_decision({
        "visual": _m(STATUS_OK, "V1", 0.9),
        "measurement": _m(STATUS_NG, "M1", None, calibrated=False,
                          data_source="synthetic"),
        "audio": None,
    })
    assert "measurement" in out["skipped"]
    assert "audio" in out["skipped"]
    assert out["status"] == STATUS_OK


def test_weighted_no_votes_unknown():
    out = weighted_decision({
        "visual": None, "measurement": None, "audio": None,
    })
    assert out["status"] == STATUS_UNKNOWN
    assert out["ng_score"] is None


# ------------------------- 特征级融合网络 ------------------------- #
def test_feature_net_forward_shapes():
    net = ConcatFusionNet(visual_dim=16, audio_dim=12, measure_dim=5, hidden_dim=8)
    out = net(
        visual=torch.randn(4, 16),
        audio=torch.randn(4, 12),
        measurement=torch.randn(4, 5),
    )
    assert out["logits"].shape == (4, 2)
    # hidden*3 + 3 个 mask 位
    assert out["embedding"].shape == (4, 8 * 3 + 3)


def test_feature_net_missing_audio_mask_equals_zero_masked_input():
    net = ConcatFusionNet(16, 12, 5, hidden_dim=8)
    net.eval()
    v = torch.randn(3, 16)
    m = torch.randn(3, 5)
    with torch.no_grad():
        a_none = net(visual=v, audio=None, measurement=m)["logits"]
        a_zero = net(
            visual=v, audio=torch.zeros(3, 12), measurement=m,
            audio_mask=torch.zeros(3),
        )["logits"]
    assert torch.allclose(a_none, a_zero, atol=1e-6)


def test_feature_net_train_step_updates_params():
    net = ConcatFusionNet(16, 12, 5, hidden_dim=8)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    w0 = net.visual_proj.weight.detach().clone()
    batch = {
        "visual": torch.randn(8, 16),
        "audio": torch.randn(8, 12),
        "measurement": torch.randn(8, 5),
        "labels": torch.randint(0, 2, (8,)),
    }
    result = train_step(net, batch, opt)
    assert result.loss == result.loss  # 非 NaN
    assert result.loss > 0
    assert result.grad_norm >= 0.0
    assert not torch.allclose(w0, net.visual_proj.weight.detach())


def test_feature_net_save_load_roundtrip(tmp_path):
    net = ConcatFusionNet(16, 12, 5, hidden_dim=8)
    path = tmp_path / "fusion.pt"
    save_weights(net, str(path))
    assert path.exists()

    loaded = load_weights(str(path))
    loaded.eval()
    net.eval()
    v, a, m = torch.randn(2, 16), torch.randn(2, 12), torch.randn(2, 5)
    with torch.no_grad():
        y1 = net(v, a, m)["logits"]
        y2 = loaded(v, a, m)["logits"]
    assert torch.allclose(y1, y2)

    proba = predict_proba(loaded, visual=v, audio=a, measurement=m)
    assert len(proba["ng_prob"]) == 2
    assert proba["trained"] is False
    assert "未训练" in proba["warning"]
