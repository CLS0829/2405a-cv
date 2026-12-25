"""D02 PatchCore 视觉异常检测 Baseline（不依赖 faiss / librosa 等额外安装）。

算法主线（与工单 1.3 技术栈一致）：
1. 用 ImageNet 预训练 WideResNet50_2 的 layer2/layer3 局部特征描述正常图像；
2. 每张正常图的每个空间位置得到一个 patch 向量，子采样后构成“正常记忆库”；
3. 推理时，每个 patch 到记忆库的最近邻距离即局部异常分数，reshape+上采样+平滑
   得到像素级异常热力图；图像分数取最高的 top 1% 像素均值；
4. 阈值只能由**未进入记忆库的正常 val 分数分位数**确定，不能看 test 标签。

检索用 PyTorch 分块矩阵乘在 GPU 上完成（等价于暴力 L2 最近邻），
避免为高维特征安装 faiss；CPU 也可运行，只是更慢。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import MODELS_DIR, PROJECT_ROOT, ensure_dir
from .d02_dataset import (build_image_transform, image_to_tensor, load_image,
                          resolve_path)

logger = get_logger("d02_patchcore")

BACKBONE_FILE = "wide_resnet50_2-95faca4d.pth"
GIT_CANDIDATES = [
    "git",
    r"C:\Program Files\Git\cmd\git.exe",
    r"C:\Program Files (x86)\Git\cmd\git.exe",
    str(Path.home() / r"AppData\Local\Programs\Git\cmd\git.exe"),
    r"D:\Git\cmd\git.exe",
]


class ModelNotFoundError(FileNotFoundError):
    """模型权重或本地骨干缓存不存在。"""


def git_commit() -> str:
    """尽量获取当前 commit；PATH 没有 git 时尝试常见安装路径，失败返回 unknown。"""
    for exe in GIT_CANDIDATES:
        try:
            out = subprocess.run([exe, "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0:
                return out.stdout.strip()[:12]
        except Exception:
            continue
    return "unknown"


class WideResNet50Features(torch.nn.Module):
    """截取 WideResNet50 的 layer2/layer3，拼接为密集 patch 特征。"""

    def __init__(self, device: torch.device):
        super().__init__()
        from torchvision.models import wide_resnet50_2

        net = wide_resnet50_2(weights=None)
        state = self._load_cached_backbone()
        net.load_state_dict(state)

        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2   # 512 通道, stride 8
        self.layer3 = net.layer3   # 1024 通道, stride 16
        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.device = device
        self.feature_dim = 512 + 1024

    @staticmethod
    def _load_cached_backbone() -> dict:
        candidates = [
            Path(torch.hub.get_dir()) / "checkpoints" / BACKBONE_FILE,
            Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / BACKBONE_FILE,
        ]
        cache = next((p for p in candidates if p.exists()), None)
        if cache is None:
            # 热点/离线环境不允许悄悄下载大权重，直接给出可执行提示。
            raise ModelNotFoundError(
                "未在本机 torch 缓存找到 WideResNet50 权重 "
                f"{BACKBONE_FILE}（已查找 {[str(p) for p in candidates]}）。\n"
                "请在有网络时运行一次：python -c \""
                "from torchvision.models import wide_resnet50_2, "
                "Wide_ResNet50_2_Weights; "
                "wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)\""
            )
        try:
            return torch.load(cache, map_location="cpu", weights_only=True)
        except Exception:
            return torch.load(cache, map_location="cpu", weights_only=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        # 把 stride16 的 layer3 上采样到 layer2 尺寸后拼接，兼顾局部纹理与语义
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        # 3x3 局部平均，平滑 patch 特征（PatchCore 常用邻域聚合）
        f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)
        return f  # [B, 1536, H, W]


class PatchCore:
    """按类别维护正常 patch 记忆库并计算最近邻异常图。"""

    def __init__(self, device: Optional[str] = None,
                 max_patches_per_category: int = 20000,
                 score_top_fraction: float = 0.01,
                 image_size: int = 224,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 image_quantile: float = 0.99, pixel_quantile: float = 0.999,
                 extractor: Optional[WideResNet50Features] = None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_patches = int(max_patches_per_category)
        self.top_fraction = float(score_top_fraction)
        self.image_size = int(image_size)
        self.image_q = float(image_quantile)
        self.pixel_q = float(pixel_quantile)
        self.tfm = build_image_transform(self.image_size, mean, std)
        self._extractor = extractor
        self.banks: Dict[str, torch.Tensor] = {}
        self.thresholds: Dict[str, dict] = {"image": {}, "pixel": {}}
        self.val_score_summary: Dict[str, list] = {}
        self.meta: dict = {}

    @property
    def extractor(self) -> WideResNet50Features:
        if self._extractor is None:
            self._extractor = WideResNet50Features(self.device)
        return self._extractor

    @staticmethod
    def _knn_min_dist(queries: torch.Tensor, bank: torch.Tensor,
                      chunk: int = 4096) -> torch.Tensor:
        """分块计算每个 query 到 bank 的最小 L2 距离（等价 1-NN）。"""
        b2 = (bank * bank).sum(dim=1)  # [N]
        outs = []
        for s in range(0, queries.shape[0], chunk):
            q = queries[s:s + chunk]
            q2 = (q * q).sum(dim=1, keepdim=True)          # [Q,1]
            d2 = q2 + b2.unsqueeze(0) - 2.0 * (q @ bank.t())
            d2 = torch.clamp(d2, min=0.0)
            outs.append(torch.sqrt(d2.min(dim=1).values + 1e-12))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def _tokens_batch(self, images: List[Image.Image]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        xs = torch.stack([image_to_tensor(im, self.tfm) for im in images]).to(self.device)
        f = self.extractor(xs)
        b, c, h, w = f.shape
        tokens = f.permute(0, 2, 3, 1).reshape(-1, c)
        return tokens.float().cpu(), (h, w)

    def fit_category(self, category: str, image_paths: List[str],
                     batch_size: int = 16, seed: int = 42) -> Tuple[int, int]:
        """用某类全部正常训练图构建（子采样后的）记忆库。"""
        rng = np.random.default_rng(seed)
        chunks: List[torch.Tensor] = []
        grid = (0, 0)
        batch: List[Image.Image] = []

        def flush():
            nonlocal batch, grid
            if not batch:
                return
            tokens, grid = self._tokens_batch(batch)
            chunks.append(tokens)
            batch = []

        for p in image_paths:
            batch.append(load_image(p))
            if len(batch) >= batch_size:
                flush()
        flush()

        tokens = torch.cat(chunks, dim=0)
        n_total = tokens.shape[0]
        if n_total > self.max_patches:
            idx = rng.choice(n_total, self.max_patches, replace=False)
            tokens = tokens[torch.as_tensor(idx, dtype=torch.long)]
        self.banks[category] = tokens.float()
        logger.info("类别 %s 记忆库: %d patch（原始 %d），grid=%s",
                    category, tokens.shape[0], n_total, grid)
        return n_total, tokens.shape[0]

    @torch.no_grad()
    def anomaly_map(self, image: Image.Image, category: str
                    ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """返回 224x224 异常分数图、图像级分数、特征网格尺寸。"""
        if category not in self.banks:
            raise KeyError(f"记忆库中没有类别 {category}，可用：{list(self.banks)}")
        from scipy.ndimage import gaussian_filter

        tokens, grid = self._tokens_batch([image])
        tokens = tokens.to(self.device)
        bank = self.banks[category].to(self.device)
        dist = self._knn_min_dist(tokens, bank)
        h, w = grid
        am = dist.reshape(h, w).cpu().numpy()

        am_up = F.interpolate(
            torch.from_numpy(am)[None, None].float(),
            size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )[0, 0].numpy()
        am_up = gaussian_filter(am_up, sigma=4)

        k = max(1, int(self.image_size * self.image_size * self.top_fraction))
        top_mean = float(np.sort(am_up.ravel())[-k:].mean())
        return am_up.astype(np.float32), top_mean, grid

    def calibrate_thresholds(self, val_df: pd.DataFrame) -> dict:
        """只用未进记忆库的正常 val 图确定图像/像素阈值（分位数）。"""
        from collections import defaultdict

        scores: Dict[str, List[float]] = defaultdict(list)
        pixels: Dict[str, List[np.ndarray]] = defaultdict(list)
        for r in val_df.itertuples(index=False):
            with Image.open(resolve_path(r.path)) as im:
                am, score, _ = self.anomaly_map(im.convert("RGB"), r.category)
            scores[r.category].append(score)
            pixels[r.category].append(am.ravel())

        summary = {}
        for cat in scores:
            s = np.asarray(scores[cat], dtype=np.float64)
            p = np.concatenate(pixels[cat], axis=0)
            img_thr = float(np.quantile(s, self.image_q))
            pix_thr = float(np.quantile(p, self.pixel_q))
            self.thresholds["image"][cat] = img_thr
            self.thresholds["pixel"][cat] = pix_thr
            summary[cat] = {
                "val_count": int(len(s)),
                "image_score_min": float(s.min()),
                "image_score_median": float(np.median(s)),
                "image_score_max": float(s.max()),
                "image_threshold": img_thr,
                "pixel_threshold": pix_thr,
            }
        self.val_score_summary = summary
        return summary

    # ---------- 持久化 ----------
    def save(self, version_dir: Path, extra_meta: Optional[dict] = None) -> Path:
        version_dir = ensure_dir(version_dir)
        torch.save({c: b for c, b in self.banks.items()},
                   version_dir / "memory_bank.pt")
        (version_dir / "thresholds.json").write_text(
            json.dumps(self.thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
        meta = {
            "model_name": "patchcore",
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "feature_dim": self.extractor.feature_dim if self._extractor else 1536,
            "image_size": self.image_size,
            "score_top_fraction": self.top_fraction,
            "max_patches_per_category": self.max_patches,
            "image_quantile": self.image_q,
            "pixel_quantile": self.pixel_q,
            "thresholds": self.thresholds,
            "val_summary": self.val_score_summary,
            "bank_sizes": {c: list(b.shape) for c, b in self.banks.items()},
            "git_commit": git_commit(),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        if extra_meta:
            meta.update(extra_meta)
        (version_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return version_dir

    @classmethod
    def load(cls, version_dir: Path, device: Optional[str] = None) -> "PatchCore":
        version_dir = Path(version_dir)
        meta = json.loads((version_dir / "meta.json").read_text(encoding="utf-8"))
        obj = cls(
            device=device,
            max_patches_per_category=meta.get("max_patches_per_category", 20000),
            score_top_fraction=meta.get("score_top_fraction", 0.01),
            image_size=meta.get("image_size", 224),
            image_quantile=meta.get("image_quantile", 0.99),
            pixel_quantile=meta.get("pixel_quantile", 0.999),
        )
        bank_file = version_dir / "memory_bank.pt"
        try:
            obj.banks = torch.load(bank_file, map_location="cpu", weights_only=True)
        except Exception:
            obj.banks = torch.load(bank_file, map_location="cpu", weights_only=False)
        obj.thresholds = meta.get("thresholds", {"image": {}, "pixel": {}})
        obj.val_score_summary = meta.get("val_summary", {})
        obj.meta = meta
        return obj


def register_model(model_root: Path, model_version: str, version_dir: Path,
                   meta: dict) -> None:
    """写 latest.json / class_map.json / registry.jsonl，与 D03 注册风格一致。"""
    ensure_dir(model_root)
    weights_rel = str((version_dir / "memory_bank.pt").relative_to(PROJECT_ROOT)).replace("\\", "/")
    latest = {
        "model_version": model_version,
        "model_name": "patchcore",
        "dataset_id": "D02",
        "version_dir": str(version_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "weights": weights_rel,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (model_root / "latest.json").write_text(
        json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    (model_root / "class_map.json").write_text(
        json.dumps({"0": "normal", "1": "anomaly",
                    "normal": 0, "anomaly": 1}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    registry = model_root / "registry.jsonl"
    record = {
        "model_version": model_version,
        "dataset_id": "D02",
        "model_name": "patchcore",
        "weights": weights_rel,
        "meta": str((version_dir / "meta.json").relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "git_commit": meta.get("git_commit", "unknown"),
        "created_at": meta.get("created_at"),
    }
    with registry.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class D02Predictor:
    """供 API 与批量评测共用的 D02 推理器（单图 + 类别）。"""

    def __init__(self, model_version: Optional[str] = None,
                 config_name: str = "d02_mvtec.yaml", device: Optional[str] = None):
        self.cfg = load_config(config_name)
        self.model_root = resolve_project_path(self.cfg["model"]["weights_dir"])
        self.image_size = int(self.cfg["dataset"]["image_size"])
        self.device = device
        self.version_dir, self.model_version = self._resolve(model_version)
        self.core = PatchCore.load(self.version_dir, device=device)

    def _resolve(self, model_version: Optional[str]) -> Tuple[Path, str]:
        if model_version:
            vd = self.model_root / model_version
            if not (vd / "meta.json").exists():
                raise ModelNotFoundError(f"模型版本不存在或不完整: {vd}")
            return vd, model_version
        latest = self.model_root / "latest.json"
        if not latest.exists():
            raise ModelNotFoundError(f"未找到 {latest}，请先运行 python scripts/train_d02.py")
        info = json.loads(latest.read_text(encoding="utf-8"))
        vd = PROJECT_ROOT / info["version_dir"]
        if not (vd / "meta.json").exists():
            raise ModelNotFoundError(f"latest 指向的版本目录不完整: {vd}")
        return vd, info.get("model_version", "unknown")

    def threshold_for(self, category: str) -> float:
        thr = self.core.thresholds.get("image", {}).get(category)
        if thr is None:  # 兜底：所有类别阈值的均值（正常情况下不会走到）
            vals = list(self.core.thresholds.get("image", {}).values())
            if not vals:
                raise ModelNotFoundError("模型缺少图像阈值 thresholds.json")
            thr = float(np.mean(vals))
        return float(thr)

    def predict_pil_with_map(self, image: Image.Image, category: str) -> Tuple[dict, np.ndarray]:
        t0 = time.time()
        am, score, _ = self.core.anomaly_map(image.convert("RGB"), category)
        latency = round((time.time() - t0) * 1000, 1)
        thr = self.threshold_for(category)
        pred_idx = 1 if score >= thr else 0
        result = {
            "dataset_id": "D02",
            "model_version": self.model_version,
            "category": category,
            "label": "anomaly" if pred_idx == 1 else "normal",
            "label_idx": pred_idx,
            "anomaly_score": round(float(score), 6),
            "threshold_image": round(thr, 6),
            "latency_ms": latency,
        }
        return result, am

    def predict_path(self, image_path: str | Path, category: str) -> dict:
        p = resolve_path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"输入图片不存在: {p}")
        with Image.open(p) as im:
            result, _ = self.predict_pil_with_map(im, category)
        result["input_path"] = str(image_path).replace("\\", "/")
        return result
