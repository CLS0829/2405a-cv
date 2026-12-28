"""音频读取、统一长度与 STFT / Log-Mel / MFCC 特征提取（任务1）。

不使用 librosa：环境里已有 soundfile + scipy + torch/torchaudio，
足以完成读取、重采样、STFT、Mel 滤波组与 DCT，避免在手机热点下额外装包。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf

from .config import AudioConfig, DEFAULT_CONFIG


class AudioLoadError(Exception):
    """音频无法读取（空文件 / 损坏 / 格式不支持）。对应测试 A08/A09。"""


def load_waveform(path: str | Path, cfg: AudioConfig = DEFAULT_CONFIG) -> torch.Tensor:
    """读取音频并统一为 [1, N] float32 单声道、目标采样率。

    - 空文件或采样点数为 0：抛 AudioLoadError（A08）；
    - 文件损坏 / 无法解码：抛 AudioLoadError（A09），由 API 层转成明确错误码。
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise AudioLoadError(f"音频文件为空或不存在: {path.name}")
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:  # soundfile 对损坏文件抛 RuntimeError/LibsndfileError
        raise AudioLoadError(f"音频损坏或格式不支持: {path.name} ({e})") from e
    if data.size == 0 or data.shape[0] == 0:
        raise AudioLoadError(f"音频没有有效采样点: {path.name}")

    wav = torch.from_numpy(np.ascontiguousarray(data.T))  # [C, N]
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)               # 多声道 -> 单声道
    if sr != cfg.sample_rate:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, cfg.sample_rate)
    return wav


def fix_length(wav: torch.Tensor, cfg: AudioConfig = DEFAULT_CONFIG) -> torch.Tensor:
    """把波形统一到 target_samples：短则尾部补零，长则按策略裁剪（A03）。"""
    target = cfg.target_samples
    n = wav.shape[-1]
    if n == target:
        return wav
    if n < target:
        return F.pad(wav, (0, target - n), mode=cfg.pad_mode)
    if cfg.long_audio_strategy == "first":
        return wav[:, :target]
    # 默认 center_crop
    start = max(0, (n - target) // 2)
    return wav[:, start:start + target]


def split_chunks(
    wav: torch.Tensor, cfg: AudioConfig = DEFAULT_CONFIG
) -> Iterator[torch.Tensor]:
    """长音频切片：按 target_duration 不重叠切，最后一段不足则补零。

    用于真实长录音推理；每个 chunk 独立打分后可由调用方聚合。
    """
    target = cfg.target_samples
    n = wav.shape[-1]
    if n <= target:
        yield fix_length(wav, cfg)
        return
    for start in range(0, n, target):
        chunk = wav[:, start:start + target]
        if chunk.shape[-1] < target:
            chunk = F.pad(chunk, (0, target - chunk.shape[-1]))
        yield chunk


class FeatureExtractor:
    """把定长波形转成 Log-Mel / MFCC。变换参数全部来自 AudioConfig。"""

    def __init__(self, cfg: AudioConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        import torchaudio.transforms as T

        self.mel_spec = T.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            power=2.0,
        )
        self.to_db = T.AmplitudeToDB(stype="power", top_db=cfg.mel_db_top_db)
        self.mfcc = T.MFCC(
            sample_rate=cfg.sample_rate,
            n_mfcc=cfg.n_mfcc,
            melkwargs={
                "n_fft": cfg.n_fft,
                "hop_length": cfg.hop_length,
                "win_length": cfg.win_length,
                "f_min": cfg.f_min,
                "f_max": cfg.f_max,
                "n_mels": cfg.n_mels,
            },
        )

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [1,N] -> Log-Mel [n_mels, frames]（去掉通道维）。"""
        mel = self.mel_spec(wav)
        db = self.to_db(mel)
        return db.squeeze(0)

    def mfcc_features(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [1,N] -> MFCC [n_mfcc, frames]。"""
        return self.mfcc(wav).squeeze(0)

    def waveform_for_plot(self, wav: torch.Tensor, max_points: int = 1000):
        """把波形抽稀成可直接给前端画图的一维 list（避免传 16 万个点）。"""
        x = wav.squeeze(0).numpy()
        if x.size > max_points:
            idx = np.linspace(0, x.size - 1, max_points).astype(int)
            x = x[idx]
        return [round(float(v), 5) for v in x]

    def extract_file(self, path: str | Path) -> Tuple[torch.Tensor, dict]:
        """一站式：读文件 -> 定长 -> Log-Mel，并返回元数据。"""
        info = sf.info(str(path))
        wav = fix_length(load_waveform(path, self.cfg), self.cfg)
        mel = self.log_mel(wav)
        meta = {
            "sample_rate": self.cfg.sample_rate,
            "duration_seconds": self.cfg.target_duration,
            "original_samplerate": info.samplerate,
            "original_duration": round(info.duration, 3),
            "channels": info.channels,
            "frames": int(mel.shape[-1]),
            "n_mels": self.cfg.n_mels,
        }
        return mel, meta
