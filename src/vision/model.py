"""模型工厂：D03 铸件分类骨干网络。

工单03-1 任务3要求“对比不同骨干网络”，因此在工单02 ResNet18 基线之外，
增加本机已缓存权重的 wide_resnet50_2 作为对照（不强制联网下载新骨干）。

工单 1.3 基线原则：使用简单通用模型；换骨干必须在 experiments/ 保留对照，
不能在没有对照记录的情况下直接替换线上版本。
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

# 仅登记本机/官方可复现的骨干与对应 ImageNet 权重枚举。
_BACKBONES = {
    "resnet18": {
        "ctor": models.resnet18,
        "weights_enum": "ResNet18_Weights",
        "weights_attr": "IMAGENET1K_V1",
    },
    "wide_resnet50_2": {
        "ctor": models.wide_resnet50_2,
        "weights_enum": "Wide_ResNet50_2_Weights",
        "weights_attr": "IMAGENET1K_V1",
    },
}


def list_backbones() -> list[str]:
    return list(_BACKBONES.keys())


def build_classifier(backbone: str = "resnet18", num_classes: int = 2,
                     pretrained: bool = True) -> nn.Module:
    """构建迁移学习分类器，把最后全连接层替换为 `num_classes` 输出。

    预训练权重不可用（离线且本地无缓存）时退化为随机初始化，
    并把真实状态挂到 `model.pretrained_loaded`，由训练 meta 如实记录。
    """
    if backbone not in _BACKBONES:
        raise ValueError(
            f"不支持的骨干: {backbone}，可选 {list_backbones()}")

    spec = _BACKBONES[backbone]
    ctor = spec["ctor"]
    weights = None
    if pretrained:
        try:
            enum_cls = getattr(models, spec["weights_enum"])
            weights = getattr(enum_cls, spec["weights_attr"])
        except AttributeError:
            weights = None

    pretrained_loaded = False
    try:
        model = ctor(weights=weights) if weights is not None else ctor(weights=None)
        # 只有确实拿到权重对象才视为预训练加载成功；构造时若需联网且失败会进 except。
        pretrained_loaded = weights is not None
    except Exception as e:  # 离线/下载失败时退化，不阻断训练
        print(f"[model] 警告: {backbone} 预训练权重加载失败({repr(e)[:120]})，"
              f"本次将从零训练，train_meta 会如实记录 pretrained_loaded=false。")
        model = ctor(weights=None)
        pretrained_loaded = False

    # resnet / wide_resnet 系列的分类头都叫 fc。
    if not hasattr(model, "fc") or not isinstance(model.fc, nn.Linear):
        raise TypeError(f"骨干 {backbone} 结构与预期不符（缺少 Linear fc 层）。")
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    model.pretrained_loaded = pretrained_loaded
    model.backbone_name = backbone
    return model


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """工单02 兼容入口：等价于 build_classifier('resnet18', ...)。"""
    return build_classifier("resnet18", num_classes, pretrained)
