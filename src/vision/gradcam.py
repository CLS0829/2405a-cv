"""Grad-CAM 可解释性（工单03-1 任务3）。

重要口径（工单原文要求）：
    D03 只有图像级 OK/NG 标签，**没有像素级缺陷标注**。
    因此 Grad-CAM 热力图只能表示“模型做出该分类决策时主要关注的区域”，
    **不能当成真实缺陷分割掩码/像素级定位结果**，也不能据此计算分割 IoU。

实现为不依赖第三方 grad-cam 包的教学版：
    目标层卷积激活 A 与梯度 G -> 通道权重 alpha=GAP(G)
    -> CAM=ReLU(sum_k alpha_k A_k) -> 上采样到输入尺寸并归一化到 [0,1]。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def find_last_conv_layer(model: torch.nn.Module) -> torch.nn.Module:
    """优先取 resnet/wide_resnet 的 layer4 最后一个 block；否则取最后一个 Conv2d。"""
    layer4 = getattr(model, "layer4", None)
    if layer4 is not None:
        last_block = layer4[-1]
        # Bottleneck/BasicBlock 内最后一个卷积；没有 conv3 时用 conv2。
        conv = getattr(last_block, "conv3", None) or getattr(last_block, "conv2", None)
        if isinstance(conv, torch.nn.Conv2d):
            return conv

    last_conv = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise ValueError("模型中未找到卷积层，无法计算 Grad-CAM。")
    return last_conv


class GradCAM:
    """对单个目标层注册前向/反向 hook，生成类激活图。

    用法::

        with GradCAM(model) as cam:
            mask, class_idx, logits = cam.generate(x, target_class=1)
    """

    def __init__(self, model: torch.nn.Module, target_layer=None):
        self.model = model
        self.target_layer = target_layer or find_last_conv_layer(model)
        self._activations = None
        self._gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        # 新版推荐 full backward hook；对 resnet 结构稳定。
        self._bwd_handle = self.target_layer.register_full_backward_hook(
            self._save_gradient)

    def _save_activation(self, _module, _inputs, output):
        self._activations = output

    def _save_gradient(self, _module, _grad_input, grad_output):
        self._gradients = grad_output[0]

    def generate(self, x: torch.Tensor, target_class: int | None = None):
        """生成单张图的 CAM。

        参数 x: [1,3,H,W]，建议设置 requires_grad_(True)。
        返回 (cam[H,W] float32 in [0,1], target_class, logits)。
        """
        if x.ndim != 4 or x.size(0) != 1:
            raise ValueError("GradCAM.generate 仅支持 batch_size=1 的单张图像。")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[:, target_class].sum()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("未捕获到激活/梯度，请确认目标层与前向反向过程。")

        activations = self._activations
        gradients = self._gradients
        # 通道权重：梯度在空间维 GAP。
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                           align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy().astype(np.float32)
        cam = self._normalize(cam)

        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()
        return cam, int(target_class), logits.detach()

    @staticmethod
    def _normalize(cam: np.ndarray) -> np.ndarray:
        lo, hi = float(cam.min()), float(cam.max())
        if hi - lo < 1e-8:
            return np.zeros_like(cam, dtype=np.float32)
        return (cam - lo) / (hi - lo)

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()
        self._activations = None
        self._gradients = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def overlay_cam(image: Image.Image | np.ndarray, cam: np.ndarray,
                alpha: float = 0.45) -> Image.Image:
    """把 CAM 以 JET 伪彩叠加到原图，返回 PIL RGB 图。"""
    if isinstance(image, Image.Image):
        base = np.array(image.convert("RGB"))
    else:
        base = np.asarray(image)
        if base.ndim == 2:
            base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    h, w = base.shape[:2]
    if cam.shape[:2] != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8),
                             cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = (base.astype(np.float32) * (1 - alpha)
               + heat.astype(np.float32) * alpha)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def cam_for_pil(model, pil_image: Image.Image, transform, device,
                target_class: int | None = None):
    """便捷封装：PIL 图 -> 预处理 -> CAM + 叠加图 + softmax 概率。

    返回 dict: cam, overlay(PIL), target_class, probs(np.ndarray)。
    """
    image = pil_image.convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    x.requires_grad_(True)
    with GradCAM(model) as cam_engine:
        cam, class_idx, logits = cam_engine.generate(x, target_class)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    overlay = overlay_cam(image, cam)
    return {"cam": cam, "overlay": overlay,
            "target_class": class_idx, "probs": probs}


def save_overlay(overlay: Image.Image, out_path: str | Path) -> Path:
    """用 PIL 保存，规避 Windows 中文路径下 cv2.imwrite 静默失败。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_path)
    return out_path
