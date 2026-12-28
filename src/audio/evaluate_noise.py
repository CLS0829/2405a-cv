"""任务3：噪声鲁棒性评估（A05 低噪 / A06 强噪）。

对同一批 source_test 波形人工加高斯噪声到 10/0/-5 dB，连同干净基线评估。
红线：这些是**人工合成增强测试样本**（augmentation=synthetic_gaussian_*），
不能宣称为真实现场噪声录音；真实环境噪声需另行采集并标记 real_noise。

阈值固定为干净验证集得到的 threshold，不在噪声集上重新选阈值——
只有这样才能真实暴露“噪声导致正常误报上升”。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..common.paths import REPORTS_DIR, MODELS_DIR, ensure_dir
from .config import DEFAULT_CONFIG
from .data_cache import NoiseWaveformDataset, load_group
from .inference import AudioPredictor
from .metrics import evaluate_scores
from . import visualization as viz


@torch.no_grad()
def _score_loader(predictor: AudioPredictor, loader):
    scores, labels, ids = [], [], []
    for mel, y, sid, aug in loader:
        mel = mel.to(predictor.device)
        mel = (mel - predictor.scaler_mean.to(mel.device)) / \
              (predictor.scaler_std.to(mel.device) + 1e-6)
        err = predictor.model.reconstruction_error(mel)
        scores.extend(err.cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
        ids.extend(list(sid))
    return labels, scores, ids


def run(limit: int | None = None, batch_size: int = 16):
    predictor = AudioPredictor()
    _, meta = load_group("source_test")
    if limit:
        # 分层取前 limit 条，保证正常/异常都有
        normals = [m for m in meta if m["label"] == "normal"][: limit // 2]
        anomalies = [m for m in meta if m["label"] == "anomaly"][: limit // 2]
        meta = normals + anomalies

    conditions = [("clean", None)] + [(f"{snr:g}dB", snr) for snr in DEFAULT_CONFIG.snr_conditions]
    rows = []
    details = {}
    for name, snr in conditions:
        ds = NoiseWaveformDataset(meta, DEFAULT_CONFIG, snr_db=snr)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        labels, scores, ids = _score_loader(predictor, loader)
        m = evaluate_scores(labels, scores, predictor.threshold)
        m["condition"] = name
        m["augmentation"] = "clean" if snr is None else f"synthetic_gaussian_{name}"
        rows.append(m)
        details[name] = {"labels": labels, "scores": scores, "ids": ids}
        print(f"[{name}] AUROC={m['auroc']} Recall={m['recall_anomaly']:.3f} "
              f"FPR={m['normal_false_positive_rate']:.3f} F1={m['f1']:.3f}", flush=True)

    out_dir = ensure_dir(REPORTS_DIR / "audio")
    report = {
        "model_version": predictor.model_version,
        "threshold": predictor.threshold,
        "threshold_note": "固定为干净正常验证集99分位, 未在噪声集重调",
        "data": "D04 source_test",
        "n_per_condition": len(meta),
        "synthetic_not_real": True,
        "conditions": rows,
    }
    (out_dir / "noise_robustness_v1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    viz.plot_snr_curve(rows, out_dir / "figures" / "snr_curve.png")
    print(f"[saved] {out_dir / 'noise_robustness_v1.json'}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="仅调试用：每类取前N/2条")
    args = ap.parse_args()
    run(limit=args.limit)
