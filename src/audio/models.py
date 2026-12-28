"""音频模型（任务2）。

两条思路都给真实可训练实现：
    1) ConvAutoEncoder：无监督“正常样本建模”。只用正常声音训练，
       异常声音重构误差大，用误差作为异常分数。这是 D04 标签现状下的主模型
       （train 全 normal，异常只在测试集，不能拿测试异常训练，否则泄漏）。
    2) MelCNN：有监督分类基线。仅在“按 section 隔离、训练折内确有异常标签”
       的对照实验中使用（见 train_supervised_cnn），不与 normal-only 主协议混用。

异常分数与置信度是两件事（红线④）：
    模型直接输出的是重构误差 / logit；校准到 [0,1] 的 anomaly_score 与
    “离阈值多远”的 confidence 在 inference.py 里分别计算，不能写成同一个数。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_VERSION_AE = "audio_ae_v1.0"
MODEL_VERSION_CNN = "audio_cnn_v1.0"


class ConvAutoEncoder(nn.Module):
    """输入 [B,1,64,T] Log-Mel，输出同形状重构。

    三次 stride=2 下采样，再三次上采样，最后插值回原始时频尺寸，
    避免转置卷积尺寸对不齐。
    """

    def __init__(self, n_mels: int = 64, base_ch: int = 32):
        super().__init__()
        self.n_mels = n_mels
        self.enc = nn.Sequential(
            nn.Conv2d(1, base_ch, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 4), nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch, 1, 3, padding=1),
        )

    def forward(self, x):
        target_hw = x.shape[-2:]
        z = self.enc(x)
        y = self.dec(z)
        if y.shape[-2:] != target_hw:
            y = F.interpolate(y, size=target_hw, mode="bilinear", align_corners=False)
        return y

    @torch.no_grad()
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """每条样本的平均平方重构误差，返回 [B]。"""
        self.eval()
        yhat = self.forward(x)
        return F.mse_loss(yhat, x, reduction="none").mean(dim=(1, 2, 3))


class MelCNN(nn.Module):
    """Log-Mel + CNN 有监督分类器（工单02 基线形态的可训练实现）。"""

    def __init__(self, n_mels: int = 64, num_classes: int = 1, base_ch: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, base_ch, 3, padding=1), nn.BatchNorm2d(base_ch), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1), nn.BatchNorm2d(base_ch * 2), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1), nn.BatchNorm2d(base_ch * 4), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(base_ch * 4, num_classes)

    def embed(self, x):
        return self.features(x).flatten(1)

    def forward(self, x):
        return self.classifier(self.embed(x)).squeeze(-1)
