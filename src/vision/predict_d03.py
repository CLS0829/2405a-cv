"""D03 模型推理器：加载已注册权重，输出统一结构化结果。

被 FastAPI 后端和批量评测共同调用，保证“单样本推理”和“批量评测”
走同一套预处理与模型加载逻辑（避免两处结果不一致）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Union

import torch
from PIL import Image, ImageOps

from ..common.config import load_config, resolve_project_path
from ..common.paths import PROJECT_ROOT
from .d03_dataset import build_transforms
from .model import build_classifier


class ModelNotFoundError(FileNotFoundError):
    """指定的模型版本/权重不存在（对应 TC20）。"""


class D03Predictor:
    def __init__(self, model_version: str | None = None,
                 config_name: str = "d03_casting.yaml", device: str | None = None):
        self.cfg = load_config(config_name)
        self.model_dir = resolve_project_path(self.cfg["model"]["weights_dir"])
        self.threshold = float(self.cfg["inference"]["threshold_ng"])
        self.image_size = int(self.cfg["dataset"]["image_size"])
        self.mean, self.std = self.cfg["dataset"]["mean"], self.cfg["dataset"]["std"]
        self.idx_to_label = {int(k): v for k, v in
                              self.cfg["dataset"]["idx_to_label"].items()}
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))

        weights_path, resolved_version = self._resolve_weights(model_version)
        self.model_version = resolved_version
        try:
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        except Exception as e:
            raise ModelNotFoundError(f"权重加载失败: {weights_path} ({e})") from e
        # 工单03-1 消融权重会记录 backbone；工单02 旧 checkpoint 无此字段，按 resnet18。
        backbone = ckpt.get("backbone", "resnet18") if isinstance(ckpt, dict) else "resnet18"
        self.backbone = backbone
        self.model = build_classifier(backbone, num_classes=2, pretrained=False).to(self.device)
        state = ckpt.get("state_dict", ckpt)
        self.model.load_state_dict(state)
        self.model.eval()
        self.transform = build_transforms(self.image_size, False, self.mean, self.std)

    def _resolve_weights(self, model_version: str | None):
        if model_version:
            wp = self.model_dir / f"{model_version}.pt"
            if not wp.exists():
                raise ModelNotFoundError(
                    f"模型版本 {model_version} 不存在：{wp}。"
                    f"可用版本见 {self.model_dir / 'registry.jsonl'}")
            return wp, model_version

        latest = self.model_dir / "latest.json"
        if not latest.exists():
            raise ModelNotFoundError(
                f"未找到模型指针 {latest}，请先运行 python scripts/train_d03.py")
        info = json.loads(latest.read_text(encoding="utf-8"))
        wp = PROJECT_ROOT / info["weights"]
        if not wp.exists():
            raise ModelNotFoundError(f"latest 指向的权重不存在: {wp}")
        return wp, info.get("model_version", "unknown")

    @torch.no_grad()
    def _softmax_probs(self, rgb_image: Image.Image):
        x = self.transform(rgb_image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        return torch.softmax(logits, dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def predict_pil(self, image: Image.Image, tta: bool = False) -> dict:
        rgb = image.convert("RGB")
        t0 = time.time()
        probs = self._softmax_probs(rgb)
        if tta:
            # 工单05 推理优化：原图 + 水平翻转两视图概率平均，不改变权重。
            flip_probs = self._softmax_probs(ImageOps.mirror(rgb))
            probs = (probs + flip_probs) / 2.0
        latency_ms = round((time.time() - t0) * 1000, 1)
        ng_prob = float(probs[1])
        pred_idx = 1 if ng_prob >= self.threshold else 0
        return {
            "dataset_id": "D03",
            "model_version": self.model_version,
            "label": self.idx_to_label[pred_idx],
            "label_idx": pred_idx,
            "ok_prob": float(probs[0]),
            "ng_prob": ng_prob,
            "confidence": float(max(probs)),
            "threshold_ng": self.threshold,
            "latency_ms": latency_ms,
        }

    def predict_path(self, image_path: Union[str, Path], tta: bool = False) -> dict:
        p = Path(image_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"输入图片不存在: {p}")
        with Image.open(p) as im:
            result = self.predict_pil(im, tta=tta)
        result["input_path"] = str(image_path).replace("\\", "/")
        return result

    def predict_paths(self, paths: List[Union[str, Path]], tta: bool = False) -> List[dict]:
        # 教学基线样本量不大，逐张推理即可；统一走 predict_path 保证一致
        return [self.predict_path(p, tta=tta) for p in paths]
