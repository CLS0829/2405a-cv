"""把 D04 的 Log-Mel 预先算好缓存，避免每个 epoch 重复读 2GB wav。

缓存内容（体积较大，已在 .gitignore 忽略，不进 Git）：
    processed/cache/<group>_mel.npy   float16, [N, n_mels, frames]
    processed/cache/<group>_meta.csv  与 npy 行对齐的 sample_id/label/section/domain

噪声鲁棒性评估不在缓存上做：SNR 必须加到**波形域**，因此噪声测试集由
NoiseWaveformDataset 实时读 wav -> 加噪 -> 提 Mel，并显式带 augmentation 标记。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..common.paths import dataset_dir, ensure_dir
from .config import AudioConfig, DEFAULT_CONFIG
from .dataset import AudioRecord, build_manifest
from .features import FeatureExtractor, load_waveform, fix_length
from .augment import add_gaussian_noise

CACHE_VERSION = "mel_cache.v1"


def cache_dir() -> Path:
    return ensure_dir(dataset_dir("D04") / "processed" / "cache")


def _group_of(rec) -> str:
    d = rec["domain"] if isinstance(rec, dict) else rec.domain
    s = rec["split"] if isinstance(rec, dict) else rec.split
    if s == "train":
        return "train"
    return "source_test" if d == "source" else "target_test"


def build_cache(cfg: AudioConfig = DEFAULT_CONFIG, force: bool = False) -> Dict[str, int]:
    """按 train/source_test/target_test 三组提取并落盘 Mel。返回每组条数。"""
    out_dir = cache_dir()
    manifest_csv = dataset_dir("D04") / "processed" / "manifest.csv"
    records = build_manifest(out_csv=manifest_csv)

    groups: Dict[str, List[AudioRecord]] = {"train": [], "source_test": [], "target_test": []}
    for r in records:
        groups[_group_of(r)].append(r)

    fe = FeatureExtractor(cfg)
    root = Path(__file__).resolve().parents[2]
    counts: Dict[str, int] = {}

    for name, rows in groups.items():
        npy_path = out_dir / f"{name}_mel.npy"
        meta_path = out_dir / f"{name}_meta.csv"
        if npy_path.exists() and meta_path.exists() and not force:
            counts[name] = len(rows)
            continue

        mels = np.zeros((len(rows), cfg.n_mels, cfg.target_samples // cfg.hop_length + 1),
                        dtype=np.float16)
        metas = []
        for i, r in enumerate(rows):
            wav = fix_length(load_waveform(root / r.path, cfg), cfg)
            mel = fe.log_mel(wav)
            mels[i] = mel.to(torch.float16).numpy()
            metas.append({
                "sample_id": r.sample_id, "path": r.path, "label": r.label,
                "section": r.section, "domain": r.domain, "split": r.split,
                "attributes": r.attributes,
            })
            if (i + 1) % 500 == 0:
                print(f"  [{name}] {i + 1}/{len(rows)}", flush=True)

        np.save(npy_path, mels)
        with meta_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(metas[0].keys()))
            w.writeheader()
            w.writerows(metas)
        counts[name] = len(rows)

    (out_dir / "cache_version.txt").write_text(
        f"{CACHE_VERSION}\n{cfg.to_dict()}\n", encoding="utf-8")
    return counts


class MelDataset(Dataset):
    """从内存 npy 读取，按行索引返回 [1, n_mels, frames] float32。"""

    def __init__(self, mel: np.ndarray, indices: Sequence[int], labels: Optional[Sequence[str]] = None):
        self.mel = mel
        self.indices = list(indices)
        # normal=0, anomaly=1；无标签（训练正常段）时默认全 0
        if labels is None:
            self.y = [0] * len(self.indices)
        else:
            self.y = [1 if labels[i] == "anomaly" else 0 for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = torch.from_numpy(self.mel[j].astype(np.float32)).unsqueeze(0)
        return x, self.y[i], j


def load_group(name: str):
    """读取某个缓存组的 mel 与 meta(dict list)。"""
    import csv
    d = cache_dir()
    mel = np.load(d / f"{name}_mel.npy")
    with (d / f"{name}_meta.csv").open("r", encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f))
    return mel, meta


class NoiseWaveformDataset(Dataset):
    """噪声鲁棒评估：实时读波形 -> 按 SNR 加合成噪声 -> 提 Mel。

    augmentation 标记固定为 synthetic_gaussian，避免被当成真实噪声（红线③）。
    """

    def __init__(self, rows: Sequence[dict], cfg: AudioConfig, snr_db: Optional[float],
                 seed_base: int = 1234):
        self.rows = rows
        self.cfg = cfg
        self.snr_db = snr_db  # None 表示干净
        self.seed_base = seed_base
        self.fe = FeatureExtractor(cfg)
        self.root = Path(__file__).resolve().parents[2]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wav = fix_length(load_waveform(self.root / r["path"], self.cfg), self.cfg)
        aug = "clean"
        if self.snr_db is not None:
            wav, spec = add_gaussian_noise(wav, self.snr_db, seed=self.seed_base + i)
            aug = f"synthetic_{spec.kind}_{self.snr_db:g}dB"
        mel = self.fe.log_mel(wav).unsqueeze(0)
        y = 1 if r["label"] == "anomaly" else 0
        return mel, y, r["sample_id"], aug


if __name__ == "__main__":
    print(build_cache())
