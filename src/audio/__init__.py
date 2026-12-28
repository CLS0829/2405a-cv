"""工单03-2 音频算法包：D04 水泵异常检测、噪声鲁棒性与统一推理。

模块划分（对应工单任务1~5）：
    config    : 预处理/特征/阈值配置与版本号
    dataset   : MIMII 文件名解析、manifest、防泄漏划分
    features  : 读取、重采样、定长、STFT/Log-Mel/MFCC
    augment   : 人工加噪 / SpecAugment（合成增强数据，单独标记）
    models    : Log-Mel CNN 基线与 AutoEncoder
    train     : normal-only 训练、验证集阈值、指标落盘
    evaluate  : AUROC/AUPRC/Recall/F1/混淆矩阵、SNR 曲线、Badcase
    inference : 加载产物并输出“异常分数 vs 置信度”分离的统一结果
"""

from .config import AudioConfig, DEFAULT_CONFIG, AUDIO_CONFIG_VERSION
from .dataset import (
    AudioRecord,
    build_manifest,
    partition_records,
    check_no_leakage,
)
from .features import FeatureExtractor, load_waveform, fix_length, AudioLoadError

__all__ = [
    "AudioConfig",
    "DEFAULT_CONFIG",
    "AUDIO_CONFIG_VERSION",
    "AudioRecord",
    "build_manifest",
    "partition_records",
    "check_no_leakage",
    "FeatureExtractor",
    "load_waveform",
    "fix_length",
    "AudioLoadError",
]
