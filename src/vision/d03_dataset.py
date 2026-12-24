"""D03 铸件分类数据集：从划分 CSV 读取，灰度图转 3 通道并做迁移学习预处理。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ..common.paths import PROJECT_ROOT


def build_transforms(image_size: int = 224, train: bool = True,
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """训练集做温和增强；验证/测试只做确定性缩放与归一化。

    铸件是固定顶视拍摄，使用翻转/小角度旋转符合物理合理性；
    不做会改变缺陷形态的强扭曲。
    """
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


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
