"""音频推理封装（任务5）：输出工单统一 JSON，并严格区分异常分数与置信度。

两个易混字段的计算口径（接口文档同步说明，红线④）：
    anomaly_score : 把重构误差经“以验证阈值为中心”的 sigmoid 校准到 (0,1)，
                    表示相对正常阈值的异常程度，**不是异常概率**；
    confidence    : 本次判定离阈值边界的归一化间隔 |score-0.5|*2，
                    越靠近阈值越低、越应转人工复核；它也不是概率。
    原始重构误差 raw_error 与阈值 threshold 一并返回，保证可追溯、可复算。
"""
from __future__ import annotations

import time
from dataclasses import fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..common.paths import MODELS_DIR, dataset_dir
from .config import AudioConfig, AUDIO_CONFIG_VERSION
from .features import FeatureExtractor, load_waveform, fix_length
from .models import ConvAutoEncoder, MODEL_VERSION_AE
from .dataset import load_manifest

_PREDICTOR: Optional["AudioPredictor"] = None


def _config_from_dict(d: dict) -> AudioConfig:
    allowed = {f.name for f in fields(AudioConfig)}
    return AudioConfig(**{k: v for k, v in d.items() if k in allowed})


class AudioPredictor:
    def __init__(self, checkpoint_path: Optional[Path] = None, device: Optional[str] = None):
        ckpt_path = Path(checkpoint_path) if checkpoint_path else \
            MODELS_DIR / "audio" / "autoencoder_v1.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"音频模型不存在: {ckpt_path}；请先运行 python -m src.audio.train_ae")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.cfg = _config_from_dict(ckpt.get("config", {}))
        self.fe = FeatureExtractor(self.cfg)
        self.model = ConvAutoEncoder(n_mels=self.cfg.n_mels).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.threshold = float(ckpt["threshold"])
        self.threshold_quantile = float(ckpt.get("threshold_quantile", 0.99))
        self.scaler_mean = torch.tensor(ckpt["scaler_mean"], dtype=torch.float32).view(1, 1, -1, 1)
        self.scaler_std = torch.tensor(ckpt["scaler_std"], dtype=torch.float32).view(1, 1, -1, 1)
        self.model_version = ckpt.get("model_version", MODEL_VERSION_AE)
        # sigmoid 校准尺度：取阈值的 20% 作为“过渡宽度”，仅用于分数展示，不改变判定。
        self.calibration_scale = max(self.threshold * 0.20, 1e-6)
        self._id_to_path = None

    # ---- sample_id -> 真实文件 ----
    def _resolve_sample(self, sample_id: str) -> Path:
        if self._id_to_path is None:
            csv_path = dataset_dir("D04") / "processed" / "manifest.csv"
            root = Path(__file__).resolve().parents[2]
            mapping = {}
            if csv_path.exists():
                for row in load_manifest(csv_path):
                    mapping[row["sample_id"]] = root / row["path"]
            self._id_to_path = mapping
        if sample_id not in self._id_to_path:
            raise KeyError(f"manifest 中找不到 sample_id: {sample_id}")
        return self._id_to_path[sample_id]

    def predict_file(self, path: str | Path, sample_id: Optional[str] = None,
                     augmentation: str = "clean") -> dict:
        path = Path(path)
        t0 = time.perf_counter()
        # load_waveform 会在空文件/损坏时抛 AudioLoadError，由 API 转错误码
        wav = fix_length(load_waveform(path, self.cfg), self.cfg)
        result = self._predict_waveform(wav, sample_id or path.stem, augmentation)
        result["inference_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result

    def predict_sample_id(self, sample_id: str) -> dict:
        return self.predict_file(self._resolve_sample(sample_id), sample_id=sample_id)

    @torch.no_grad()
    def _predict_waveform(self, wav: torch.Tensor, sample_id: str, augmentation: str) -> dict:
        mel = self.fe.log_mel(wav).unsqueeze(0).unsqueeze(0)  # [1,1,64,T]
        mel = (mel - self.scaler_mean) / (self.scaler_std + 1e-6)
        mel = mel.to(self.device)
        raw_error = float(self.model.reconstruction_error(mel).item())

        # 校准异常分（阈值点 -> 0.5）
        anomaly_score = float(
            torch.sigmoid(torch.tensor((raw_error - self.threshold) / self.calibration_scale))
        )
        confidence = abs(anomaly_score - 0.5) * 2.0
        status = "abnormal" if raw_error >= self.threshold else "normal"
        needs_review = confidence < 0.30  # 分数紧贴阈值时提示人工复核

        return {
            "sample_id": sample_id,
            "dataset_id": "D04",
            "task_type": "audio_anomaly_detection",
            "model_version": self.model_version,
            "prediction": {
                "status": status,
                "anomaly_score": round(anomaly_score, 4),
                "confidence": round(float(confidence), 4),
                "raw_reconstruction_error": round(raw_error, 6),
                "threshold": round(self.threshold, 6),
                "needs_review": needs_review,
            },
            "features": {
                "sample_rate": self.cfg.sample_rate,
                "duration_seconds": self.cfg.target_duration,
                "n_mels": self.cfg.n_mels,
            },
            "augmentation": augmentation,
            "score_calibration": "sigmoid_centered_on_normal_val_quantile_threshold",
            "confidence_meaning": "margin_to_decision_boundary_not_probability",
            "config_version": AUDIO_CONFIG_VERSION,
        }


def get_predictor() -> AudioPredictor:
    """进程内单例，避免每次请求重新加载权重。"""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = AudioPredictor()
    return _PREDICTOR
