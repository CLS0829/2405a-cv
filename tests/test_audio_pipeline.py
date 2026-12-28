"""工单03-2 任务1/3 数据管线测试。

覆盖测试用例：
    A03 不同长度音频 -> 统一特征维度
    A04 不同采样率   -> 自动重采样到 16k
    A08 空音频文件   -> 明确报错而不是崩溃
    A09 损坏音频     -> 明确报错（可追溯）
    A10 重复特征提取 -> 结果稳定
另外覆盖文件名解析、防泄漏划分、SNR 加噪与合成增强标记。
"""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.audio.config import AudioConfig
from src.audio.dataset import parse_filename, partition_records, check_no_leakage
from src.audio.features import FeatureExtractor, load_waveform, fix_length, AudioLoadError
from src.audio.augment import add_gaussian_noise, spec_augment


CFG = AudioConfig()


def _write_wav(path, sr=16000, seconds=10.0, data=None):
    n = int(sr * seconds)
    if data is None:
        t = np.linspace(0, seconds, n, endpoint=False, dtype=np.float32)
        data = 0.1 * np.sin(2 * np.pi * 440 * t)
    sf.write(str(path), data.astype(np.float32), sr)


# ---------- 文件名解析 ----------

def test_parse_train_filename_with_attributes(tmp_path):
    f = tmp_path / "section_03_source_train_normal_0000_serial_no_030_water.wav"
    rec = parse_filename(f)
    assert rec is not None
    assert rec.section == "03"
    assert rec.domain == "source"
    assert rec.split == "train"
    assert rec.label == "normal"
    assert rec.serial_no == "030"
    assert "water" in rec.attributes


def test_parse_test_anomaly_filename():
    f = type("P", (), {"stem": "section_01_target_test_anomaly_0012"})()
    rec = parse_filename(f)  # 不存在的路径也能解析名字（path 仅用于相对化失败兜底）
    assert rec.domain == "target" and rec.label == "anomaly" and rec.index == 12


def test_parse_bad_filename_returns_none(tmp_path):
    f = tmp_path / "random_no_rule.wav"
    assert parse_filename(f) is None


# ---------- 划分与泄漏 ----------

def _rec(sid, split, domain, label, section):
    return {
        "sample_id": sid, "split": split, "domain": domain,
        "label": label, "section": section,
    }


def test_partition_and_no_leakage():
    rows = [
        _rec("tr0", "train", "source", "normal", "00"),
        _rec("tr5", "train", "source", "normal", "05"),
        _rec("sn", "test", "source", "normal", "00"),
        _rec("sa", "test", "source", "anomaly", "00"),
        _rec("tn", "test", "target", "normal", "01"),
        _rec("ta", "test", "target", "anomaly", "01"),
    ]
    parts = partition_records(rows, CFG)
    assert len(parts["fit_normal"]) == 1
    assert len(parts["val_normal"]) == 1
    assert len(parts["source_test"]) == 2
    assert len(parts["target_test"]) == 2
    report = check_no_leakage(parts)
    assert report["ok"] is True
    assert report["sizes"]["source_test"] == 2


def test_leakage_detected_when_id_overlap():
    a = [_rec("x", "train", "source", "normal", "00")]
    b = [_rec("x", "test", "source", "anomaly", "00")]
    report = check_no_leakage({"fit_normal": a, "source_test": b})
    assert report["ok"] is False
    assert any("重复" in p for p in report["problems"])


# ---------- A03 长度统一 ----------

@pytest.mark.parametrize("seconds", [3.0, 10.0, 13.7])
def test_a03_variable_length_fixed_to_target(seconds, tmp_path):
    f = tmp_path / f"len_{seconds}.wav"
    _write_wav(f, seconds=seconds)
    wav = fix_length(load_waveform(f, CFG), CFG)
    assert wav.shape == (1, CFG.target_samples)
    fe = FeatureExtractor(CFG)
    mel = fe.log_mel(wav)
    # 无论原始长短，Mel 帧数只由目标采样点和 hop 决定
    expected_frames = CFG.target_samples // CFG.hop_length + 1
    assert mel.shape == (CFG.n_mels, expected_frames)


# ---------- A04 重采样 ----------

def test_a04_resample_8k_to_16k(tmp_path):
    f = tmp_path / "sr8k.wav"
    _write_wav(f, sr=8000, seconds=2.0)
    wav = load_waveform(f, CFG)
    assert wav.shape[-1] == int(16000 * 2.0)


# ---------- A08/A09 错误处理 ----------

def test_a08_empty_file_raises_clear_error(tmp_path):
    f = tmp_path / "empty.wav"
    f.write_bytes(b"")
    with pytest.raises(AudioLoadError):
        load_waveform(f, CFG)


def test_a09_corrupt_file_raises_clear_error(tmp_path):
    f = tmp_path / "broken.wav"
    f.write_bytes(b"this is not a wav file" * 20)
    with pytest.raises(AudioLoadError):
        load_waveform(f, CFG)


def test_missing_file_raises(tmp_path):
    with pytest.raises(AudioLoadError):
        load_waveform(tmp_path / "nope.wav", CFG)


# ---------- A10 稳定性 ----------

def test_a10_repeated_feature_extraction_identical(tmp_path):
    f = tmp_path / "stable.wav"
    _write_wav(f, seconds=4.0)
    fe = FeatureExtractor(CFG)
    mel1, meta1 = fe.extract_file(f)
    mel2, meta2 = fe.extract_file(f)
    assert np.allclose(mel1.numpy(), mel2.numpy(), atol=1e-6)
    assert meta1["frames"] == meta2["frames"]


# ---------- 增强 ----------

def test_snr_noise_reduces_estimated_snr():
    import torch
    torch.manual_seed(0)
    wav = 0.2 * torch.sin(torch.linspace(0, 100, 16000)).unsqueeze(0)
    noisy, spec = add_gaussian_noise(wav, snr_db=0.0, seed=1)
    assert spec.kind == "gaussian_noise" and spec.snr_db == 0.0
    assert noisy.shape == wav.shape
    # 0dB 时噪声能量应与信号能量接近
    residual_power = (noisy - wav).pow(2).mean().item()
    sig_power = wav.pow(2).mean().item()
    assert 0.5 < residual_power / sig_power < 2.0


def test_spec_augment_preserves_shape_and_runs():
    import torch
    mel = torch.randn(64, 313)
    out, spec = spec_augment(mel, seed=0)
    assert out.shape == mel.shape and spec.kind == "spec_augment"
