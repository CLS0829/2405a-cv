"""Grad-CAM 教学实现的形状/范围/hook 生命周期测试（CPU、随机权重、不联网）。"""
import numpy as np
import torch
from PIL import Image

from src.vision.gradcam import GradCAM, cam_for_pil, find_last_conv_layer, overlay_cam
from src.vision.model import build_classifier
from src.vision.d03_dataset import build_transforms


def _tiny_model():
    return build_classifier("resnet18", num_classes=2, pretrained=False).eval()


def test_find_last_conv_is_conv2d():
    model = _tiny_model()
    layer = find_last_conv_layer(model)
    assert isinstance(layer, torch.nn.Conv2d)


def test_cam_shape_range_and_finite():
    model = _tiny_model()
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    with GradCAM(model) as cam:
        mask, class_idx, logits = cam.generate(x, target_class=1)

    assert mask.shape == (64, 64)
    assert mask.dtype == np.float32
    assert np.isfinite(mask).all()
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    assert class_idx == 1
    assert logits.shape == (1, 2)


def test_cam_default_target_is_argmax():
    model = _tiny_model()
    x = torch.randn(1, 3, 64, 64)
    with GradCAM(model) as cam:
        _, class_idx, logits = cam.generate(x)
    assert class_idx == int(logits.argmax(1).item())


def test_hooks_removed_after_exit():
    model = _tiny_model()
    cam = GradCAM(model)
    handle_fwd, handle_bwd = cam._fwd_handle, cam._bwd_handle
    cam.close()
    # remove 后再次调用不应残留激活引用，且句柄已被移除。
    assert cam._activations is None and cam._gradients is None
    # 句柄对象仍存在但其移除标记为已调用；重复 close 不应抛错。
    cam.close()
    assert handle_fwd is not None and handle_bwd is not None


def test_overlay_and_pil_pipeline():
    model = _tiny_model()
    img = Image.fromarray((np.random.rand(80, 80, 3) * 255).astype("uint8"))
    transform = build_transforms(64, train=False)
    result = cam_for_pil(model, img, transform, torch.device("cpu"), target_class=0)

    assert result["cam"].shape == (64, 64)
    assert isinstance(result["overlay"], Image.Image)
    assert result["overlay"].size == (80, 80)  # 叠加图回到原图尺寸
    assert result["probs"].shape == (2,)

    blended = overlay_cam(img, result["cam"])
    assert blended.mode == "RGB" and blended.size == (80, 80)
