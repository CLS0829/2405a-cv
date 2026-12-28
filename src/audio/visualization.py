"""音频报告图：分数分布、ROC、噪声鲁棒曲线、波形+Mel（任务1/3/5）。

全部用 matplotlib Agg 落 PNG，不依赖图形界面；网页也可直接复用这些图。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文 Windows 优先用微软雅黑/黑体，避免报告图里中文变成方块
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_score_distribution(normal, anomaly, threshold, out_path: Path, title: str):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.2))
    bins = np.linspace(
        min(float(np.min(normal)), float(np.min(anomaly))),
        max(float(np.max(normal)), float(np.max(anomaly))), 50,
    )
    plt.hist(normal, bins=bins, alpha=0.6, label="normal", color="#3b82f6", density=True)
    plt.hist(anomaly, bins=bins, alpha=0.6, label="anomaly", color="#ef4444", density=True)
    plt.axvline(threshold, color="#111827", linestyle="--", linewidth=1.5,
                label=f"threshold={threshold:.4f}")
    plt.xlabel("reconstruction error")
    plt.ylabel("density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    return out_path


def plot_roc(labels, scores, out_path: Path, title: str):
    from sklearn.metrics import roc_curve, auc
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(labels)
    s = np.asarray(scores)
    if len(set(y.tolist())) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, s)
    a = auc(fpr, tpr)
    plt.figure(figsize=(5.2, 5.0))
    plt.plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUROC={a:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="#9ca3af")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    return out_path


def plot_snr_curve(rows: Sequence[Dict], out_path: Path, title: str = "SNR robustness"):
    """rows: [{'condition':'clean'/'10dB'/..., 'auroc':..,'recall_anomaly':..,'normal_fpr':..}]"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = {"clean": 0, "10dB": 1, "0dB": 2, "-5dB": 3}
    rows = sorted(rows, key=lambda r: order.get(r["condition"], 9))
    x = list(range(len(rows)))
    labels = [r["condition"] for r in rows]
    plt.figure(figsize=(7, 4.2))
    for key, name, color in [
        ("auroc", "AUROC", "#2563eb"),
        ("recall_anomaly", "Recall(异常)", "#ef4444"),
        ("normal_false_positive_rate", "正常误报率", "#f59e0b"),
    ]:
        ys = [r.get(key) for r in rows]
        if any(v is None for v in ys):
            continue
        plt.plot(x, ys, marker="o", label=name, color=color)
    plt.xticks(x, labels)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("噪声条件（人工合成加噪，非真实采集）")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    return out_path


def plot_waveform_mel(wav, mel, out_path: Path, title: str = ""):
    """wav: 一维 numpy；mel: [n_mels, frames]。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5))
    axes[0].plot(np.asarray(wav)[:160000], linewidth=0.6, color="#2563eb")
    axes[0].set_title("waveform")
    axes[0].set_xlabel("sample")
    axes[1].imshow(np.asarray(mel), aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Log-Mel")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("mel bin")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    return out_path
