"""工单03-2 音频预处理 / 特征 / 阈值的统一配置。

为什么单独一个文件：
    工单明确要求“保存音频预处理配置和模型训练参数、所有实验可复现”。
    采样率、切片长度、Mel 参数、阈值分位数都集中在这里并带版本号，
    训练产物里会原样存一份，避免以后换了参数却对不上旧模型。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

# 配置版本：任何影响特征数值的参数改动都应升版本，防止新旧特征混用。
AUDIO_CONFIG_VERSION = "audio_preprocess.v1.0"
THRESHOLD_VERSION = "normal_val_quantile.v1.0"


@dataclass(frozen=True)
class AudioConfig:
    # ---- 输入标准化（任务1：统一采样率/声道/格式/长度）----
    sample_rate: int = 16000          # 统一重采样到 16kHz
    channels: int = 1                # 多声道平均为单声道
    target_duration: float = 10.0    # 统一成 10 秒（D04 原始就是 10s）
    pad_mode: str = "constant"       # 短音频尾部补零
    # 长音频策略：center_crop=取中间10s；也可在推理时用切片聚合，见 features.split_chunks
    long_audio_strategy: str = "center_crop"

    # ---- STFT / Mel / MFCC（任务1：三类特征）----
    n_fft: int = 1024
    hop_length: int = 512
    win_length: int = 1024
    n_mels: int = 64
    n_mfcc: int = 20
    f_min: float = 0.0
    f_max: float = 8000.0           # 16kHz 奈奎斯特频率以内
    mel_db_top_db: float = 80.0

    # ---- 数据划分（任务4：避免同 section/serial 泄漏）----
    # train 中预留 section 05 的“正常声音”只做阈值/归一化验证，不参与拟合。
    val_sections: Tuple[str, ...] = ("05",)

    # ---- 阈值（任务2：阈值由验证集决定，不碰测试标签）----
    # 无监督设定下没有异常验证样本，用“正常验证集重构误差”的高分位当阈值，
    # 含义是“把正常误报率控制在约 1-quantile”，而不是在测试集上挑最优阈值。
    threshold_quantile: float = 0.99

    # ---- 噪声鲁棒性（任务3：人工加噪，必须标记为合成增强数据）----
    # 工单要求至少 3 种噪声强度；这里给 4 档：干净 + 10/0/-5 dB。
    snr_conditions: Tuple[float, ...] = (10.0, 0.0, -5.0)

    @property
    def target_samples(self) -> int:
        return int(round(self.sample_rate * self.target_duration))

    def to_dict(self) -> dict:
        d = asdict(self)
        # tuple 转 list，方便写 JSON
        d["val_sections"] = list(self.val_sections)
        d["snr_conditions"] = list(self.snr_conditions)
        d["config_version"] = AUDIO_CONFIG_VERSION
        d["threshold_version"] = THRESHOLD_VERSION
        return d


DEFAULT_CONFIG = AudioConfig()
