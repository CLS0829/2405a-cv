"""工单03-2 任务5 服务化与 A01/A02/A08/A09/A10 测试。

为避免依赖 2GB 真实数据和训练权重，这里用临时构造的迷你 AutoEncoder 权重
验证接口契约、错误码、稳定性与“分数/置信度分离”；指标计算用已知数值单独验证。
真实模型的端到端冒烟默认跳过，设置 QC_AUDIO_REAL_SMOKE=1 且权重存在时才运行。
"""
from __future__ import annotations

import io
import os

import numpy as np
import pytest
import soundfile as sf

from src.audio.config import AudioConfig
from src.audio.models import ConvAutoEncoder
from src.audio.inference import AudioPredictor
from src.audio.features import AudioLoadError
from src.audio.metrics import evaluate_scores, threshold_from_normal_val


CFG = AudioConfig(target_duration=1.0)  # 测试用 1s 音频，特征更小更快


def _write_wav(path, seconds=1.0, sr=16000, data=None):
    if data is None:
        t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
        data = 0.1 * np.sin(2 * np.pi * 440 * t)
    sf.write(str(path), data.astype(np.float32), sr)


@pytest.fixture()
def predictor(tmp_path):
    import torch
    model = ConvAutoEncoder(n_mels=CFG.n_mels)
    ckpt = tmp_path / "ae.pt"
    torch.save({
        "model_state": model.state_dict(),
        "model_version": "audio_ae_test",
        "config": CFG.to_dict(),
        "scaler_mean": [0.0] * CFG.n_mels,
        "scaler_std": [1.0] * CFG.n_mels,
        "threshold": 0.5,
        "threshold_quantile": 0.99,
    }, ckpt)
    return AudioPredictor(ckpt, device="cpu")


# ---------- 统一输出契约 + 分数/置信度分离 ----------

def test_predict_schema_and_score_confidence_distinct(predictor, tmp_path):
    wav = tmp_path / "n.wav"
    _write_wav(wav)
    r = predictor.predict_file(wav, sample_id="PUMP_TEST_1")

    assert r["sample_id"] == "PUMP_TEST_1"
    assert r["dataset_id"] == "D04"
    assert r["task_type"] == "audio_anomaly_detection"
    assert r["model_version"] == "audio_ae_test"
    p = r["prediction"]
    assert p["status"] in ("normal", "abnormal")
    assert 0.0 <= p["anomaly_score"] <= 1.0
    assert 0.0 <= p["confidence"] <= 1.0
    assert "raw_reconstruction_error" in p and "threshold" in p
    assert isinstance(r["inference_time_ms"], (int, float))
    assert r["features"]["sample_rate"] == 16000
    assert r["features"]["duration_seconds"] == 1.0

    # confidence 是“离 0.5 阈值中心的间隔”，与 anomaly_score 不是同一个量
    expected_conf = abs(p["anomaly_score"] - 0.5) * 2
    assert abs(p["confidence"] - expected_conf) < 1e-3
    # 阈值附近两者数值通常不同；关键是语义/公式不同，且 raw_error 独立保留
    assert p["raw_reconstruction_error"] != p["anomaly_score"]


def test_a10_repeated_inference_stable(predictor, tmp_path):
    wav = tmp_path / "stable.wav"
    _write_wav(wav)
    r1 = predictor.predict_file(wav, sample_id="S")
    r2 = predictor.predict_file(wav, sample_id="S")
    assert r1["prediction"]["anomaly_score"] == r2["prediction"]["anomaly_score"]
    assert r1["prediction"]["status"] == r2["prediction"]["status"]


# ---------- A08/A09 错误 ----------

def test_a08_empty_file_raises(predictor, tmp_path):
    f = tmp_path / "empty.wav"
    f.write_bytes(b"")
    with pytest.raises(AudioLoadError):
        predictor.predict_file(f)


def test_a09_corrupt_file_raises(predictor, tmp_path):
    f = tmp_path / "bad.wav"
    f.write_bytes(b"not a real wav" * 30)
    with pytest.raises(AudioLoadError):
        predictor.predict_file(f)


# ---------- A02 指标计算正确性（真实评估脚本使用同一函数） ----------

def test_a02_metrics_known_values():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    m = evaluate_scores(labels, scores, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert m["recall_anomaly"] == 1.0
    assert m["f1"] == 1.0
    assert m["normal_false_positive_rate"] == 0.0
    assert m["auroc"] == 1.0


def test_threshold_from_normal_val_quantile():
    thr = threshold_from_normal_val(list(range(100)), 0.99)
    assert thr >= 98.0


# ---------- HTTP 层：上传与错误码 ----------

@pytest.fixture()
def client(predictor, monkeypatch, tmp_path):
    db = tmp_path / "qc_audio_test.db"
    monkeypatch.setenv("QC_MVP_DB", str(db))
    import src.api.main as main
    monkeypatch.setattr(main, "get_predictor", lambda: predictor)
    from fastapi.testclient import TestClient
    return TestClient(main.app)


def test_api_predict_upload_ok(client):
    buf = io.BytesIO()
    sf.write(buf, 0.1 * np.sin(np.linspace(0, 100, 16000, dtype=np.float32)), 16000, format="WAV")
    r = client.post("/api/v1/audio/predict",
                    files={"file": ("ok.wav", buf.getvalue(), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_id"] == "D04"
    assert "anomaly_score" in body["prediction"]


def test_api_a08_empty_upload_error_code(client):
    r = client.post("/api/v1/audio/predict",
                    files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 422
    assert r.json()["error_code"] == "AUDIO_EMPTY"


def test_api_a09_corrupt_upload_error_code(client):
    r = client.post("/api/v1/audio/predict",
                    files={"file": ("bad.wav", b"xxxx-not-wav" * 20, "audio/wav")})
    assert r.status_code == 422
    assert r.json()["error_code"] == "AUDIO_UNREADABLE"


def test_api_sample_not_found(client):
    r = client.post("/api/v1/audio/predict/sample",
                   json={"sample_id": "does_not_exist_xyz"})
    assert r.status_code == 404
    assert r.json()["error_code"] == "SAMPLE_NOT_FOUND"


def test_api_info_route(client):
    r = client.get("/api/v1/audio/info")
    assert r.status_code == 200
    assert r.json()["dataset_id"] == "D04"


# ---------- 可选：真实训练模型冒烟（默认跳过） ----------

@pytest.mark.skipif(os.environ.get("QC_AUDIO_REAL_SMOKE") != "1",
                    reason="需要本地真实训练权重，设置 QC_AUDIO_REAL_SMOKE=1 运行")
def test_real_trained_model_smoke():
    from src.audio.inference import get_predictor
    p = get_predictor()
    assert p.threshold > 0
