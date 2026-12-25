"""D02 MVTec 图像与像素 Mask 的读取、对齐预处理。

关键点：异常检测要做像素级评测，图像 resize 到 224x224 时，
Mask 必须用最近邻插值（不能用双线性，否则会产生非 0/1 的中间灰度），
且二者输出尺寸完全一致，保证异常热力图能和 GT 区域逐像素比较。
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ..common.paths import PROJECT_ROOT

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_path(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def build_image_transform(image_size: int = 224,
                          mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """图像：直接缩放到正方形（MVTec 主体居中，Baseline 接受轻微形变），再归一化。"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def load_image(path: str | Path) -> Image.Image:
    p = resolve_path(path)
    return Image.open(p).convert("RGB")


def load_mask(path: str | Path | None, image_size: int = 224,
              threshold: int = 127) -> np.ndarray:
    """返回与模型输入同尺寸的 0/1 uint8 Mask；无 Mask（正常样本）返回全 0。"""
    if not path or not isinstance(path, str) or not path.strip():
        return np.zeros((image_size, image_size), dtype=np.uint8)
    p = resolve_path(path)
    if not p.exists():
        return np.zeros((image_size, image_size), dtype=np.uint8)
    with Image.open(p) as m:
        m = m.convert("L").resize((image_size, image_size),
                                  Image.Resampling.NEAREST)
        arr = np.asarray(m, dtype=np.uint8)
    return (arr > threshold).astype(np.uint8)


def image_to_tensor(image: Image.Image, tfm) -> torch.Tensor:
    return tfm(image)


def overlay_heatmap(image: Image.Image, anomaly_map: np.ndarray,
                    alpha: float = 0.45) -> Image.Image:
    """把异常分数图按 JET 配色叠加到原图，用于热力图证据可视化。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = image.convert("RGB").resize(
        (anomaly_map.shape[1], anomaly_map.shape[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(base).astype(np.float32) / 255.0
    am = anomaly_map.astype(np.float32)
    lo, hi = float(am.min()), float(am.max())
    norm = (am - lo) / (hi - lo + 1e-8)
    cmap = plt.get_cmap("jet")
    heat = cmap(norm)[..., :3].astype(np.float32)
    blended = (1 - alpha) * arr + alpha * heat
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))
