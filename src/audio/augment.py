"""噪声与特征增强（任务3）。

诚信红线（工单一票否决③）：
    这里生成的加噪样本是**人工合成增强测试/训练数据**，必须在样本元数据里
    标记 augmentation="synthetic_noise" 与目标 SNR，绝不能宣称为真实现场录音。
    真实环境噪声要等采集到单独目录后，用 augmentation="real_noise" 区分。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AugmentSpec:
    kind: str            # gaussian_noise / volume / spec_augment / clean
    snr_db: float | None = None
    gain_db: float | None = None
    note: str = "synthetic_augmentation_not_real_recording"


def add_gaussian_noise(wav: torch.Tensor, snr_db: float, seed: int | None = None):
    """按指定信噪比给波形加高斯白噪声。

    wav: [..., N]。返回 (加噪波形, AugmentSpec)。
    """
    gen = torch.Generator(device=wav.device)
    if seed is not None:
        gen.manual_seed(seed)
    noise = torch.randn(wav.shape, generator=gen, device=wav.device, dtype=wav.dtype)

    sig_power = wav.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-10)
    noise_power = noise.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-10)
    # 目标噪声功率 = 信号功率 / 10^(SNR/10)
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    noisy = wav + scale * noise
    spec = AugmentSpec(kind="gaussian_noise", snr_db=float(snr_db))
    return noisy, spec


def perturb_volume(wav: torch.Tensor, gain_db: float):
    """音量扰动：乘以 10^(gain_db/20)。"""
    gain = 10.0 ** (gain_db / 20.0)
    return wav * gain, AugmentSpec(kind="volume", gain_db=float(gain_db))


def spec_augment(
    mel: torch.Tensor,
    time_mask: int = 40,
    freq_mask: int = 8,
    n_time_masks: int = 1,
    n_freq_masks: int = 1,
    seed: int | None = None,
):
    """在 Log-Mel 上做时间遮挡 / 频带遮挡（SpecAugment）。

    mel: [n_mels, frames]。遮挡区用该段均值填充，避免引入突兀的 0。
    """
    gen = torch.Generator(device=mel.device)
    if seed is not None:
        gen.manual_seed(seed)
    out = mel.clone()
    n_mels, frames = out.shape
    fill = float(out.mean())

    for _ in range(n_freq_masks):
        width = int(torch.randint(0, freq_mask + 1, (1,), generator=gen))
        if width <= 0 or width >= n_mels:
            continue
        f0 = int(torch.randint(0, n_mels - width, (1,), generator=gen))
        out[f0:f0 + width, :] = fill

    for _ in range(n_time_masks):
        width = int(torch.randint(0, time_mask + 1, (1,), generator=gen))
        if width <= 0 or width >= frames:
            continue
        t0 = int(torch.randint(0, frames - width, (1,), generator=gen))
        out[:, t0:t0 + width] = fill

    return out, AugmentSpec(kind="spec_augment")
