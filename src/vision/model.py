"""模型工厂：当前提供 D03 的 ResNet18 二分类基线。

工单 1.3 基线原则：使用简单通用模型，不允许在没有对照实验记录的情况下
直接换成优化模型。后续若换模型，应在 experiments/ 保留对照。
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """加载 ImageNet 预训练 ResNet18，替换最后全连接层为 2 分类。"""
    pretrained_loaded = False
    if pretrained:
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            model = models.resnet18(weights=weights)
            pretrained_loaded = True
        except Exception as e:  # 离线/下载失败时退化，并把真实状态挂到模型上
            print(f"[model] 警告: ImageNet 预训练权重加载失败({repr(e)[:120]})，"
                  f"本次将从零训练，train_meta 会如实记录 pretrained_loaded=false。")
            model = models.resnet18(weights=None)
    else:
        model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    model.pretrained_loaded = pretrained_loaded
    return model
