"""D03 铸件分类数据集：从划分 CSV 读取，灰度图转 3 通道并做迁移学习预处理。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms

from ..common.paths import PROJECT_ROOT


class AddGaussianNoise(nn.Module):
    """在 ToTensor 后的 [0,1] 张量上加轻度高斯噪声（模拟拍摄噪点）。

    以 nn.Module 实现而非 lambda，便于 Windows 多进程 pickle；
    教学场景默认 p 较小，避免把缺陷纹理淹没。
    """

    def __init__(self, std: float = 0.02, p: float = 0.25):
        super().__init__()
        self.std = float(std)
        self.p = float(p)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0 or torch.rand(1).item() > self.p:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp_(0.0, 1.0)


def build_transforms(image_size: int = 224, train: bool = True,
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                    profile: str = "baseline"):
    """构造预处理流水线。

    - train=False：验证/测试只做确定性缩放与归一化，profile 不生效。
    - profile="baseline"：工单02 温和增强（翻转/小角度旋转/轻度颜色抖动），
      保持与 resnet18-d03-v0.1.0 一致，便于复现。
    - profile="robust"：工单03-1 任务3 的增强对照，在不改变缺陷形态的前提下，
      增加轻微尺度/平移（RandomResizedCrop）、稍大旋转与光照抖动、
      轻度模糊与传感器噪声，模拟距离/光照/失焦/噪点变化。

    铸件是固定顶视拍摄，不使用强透视/强扭曲，避免人为制造不存在的缺陷形态。
    """
    if not train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    if profile == "baseline":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    if profile == "robust":
        return transforms.Compose([
            # scale 下限 0.85、比例接近 1，只模拟轻微距离/平移，不剧烈裁切缺陷。
            transforms.RandomResizedCrop(
                image_size, scale=(0.85, 1.0), ratio=(0.96, 1.04),
                antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15,
                                   saturation=0.08, hue=0.02),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.02, p=0.25),
            transforms.Normalize(mean=mean, std=std),
        ])

    raise ValueError(f"未知增强 profile: {profile}（可选 baseline/robust）")


class CastingCSVDataset(Dataset):
    """读取 prepare 阶段生成的 train/val/test CSV。

    CSV 中的 path 相对项目根；损坏样本在 prepare 已标记，这里默认跳过。
    """

    def __init__(self, csv_path: str | Path, transform=None, skip_corrupt: bool = True):
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"划分文件不存在: {csv_path}")
        df = pd.read_csv(csv_path)
        if skip_corrupt and "corrupt" in df.columns:
            df = df[~df["corrupt"].fillna(False)]
        df = df[df["label_idx"].isin([0, 1])].reset_index(drop=True)

        self.df = df
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, rel_path: str) -> Path:
        p = Path(rel_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve(row["path"])
        # 原始为灰度图，转 RGB 以匹配 ImageNet 预训练权重的 3 通道输入
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label_idx"])
        return image, label, row["path"]
