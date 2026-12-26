"""D03 增强 profile 与噪声模块测试。"""
import torch

from src.vision.d03_dataset import AddGaussianNoise, build_transforms


def test_baseline_and_robust_output_shape():
    x = torch.randn(3, 260, 260)  # 模拟 PIL 转 Tensor 前的尺寸不固定也可
    # build_transforms 接收 PIL，因此这里直接验证 Compose 可构造且对 PIL 生效。
    from PIL import Image
    img = Image.fromarray((torch.rand(260, 260, 3).numpy() * 255).astype("uint8"))

    for profile in ("baseline", "robust"):
        t = build_transforms(224, train=True, profile=profile)
        out = t(img)
        assert out.shape == (3, 224, 224)
        assert torch.isfinite(out).all()

    eval_t = build_transforms(224, train=False, profile="robust")
    assert eval_t(img).shape == (3, 224, 224)


def test_invalid_profile_raises():
    try:
        build_transforms(224, train=True, profile="not_exist")
    except ValueError:
        return
    raise AssertionError("未知 profile 应抛出 ValueError")


def test_gaussian_noise_disabled_when_p_zero():
    noise = AddGaussianNoise(std=0.1, p=0.0)
    x = torch.rand(3, 8, 8)
    assert torch.equal(noise(x), x)


def test_gaussian_noise_clamps_range():
    noise = AddGaussianNoise(std=0.5, p=1.0)
    x = torch.ones(3, 8, 8)
    out = noise(x)
    assert out.min() >= 0.0 and out.max() <= 1.0
