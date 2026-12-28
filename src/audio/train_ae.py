"""工单03-2 主模型：normal-only AutoEncoder 训练 + 阈值 + 源/目标域评估。

合规协议（对应一票否决②）：
    * 只用 train 中的正常声音拟合；section 05 正常声音留作验证与定阈值；
    * source_test / target_test 的正常+异常只在最终评估时使用，不参与训练/选阈值；
    * target_test 是 D04 内部跨工况域偏移，不等于未到位的 D05，不宣称 D05 泛化。

运行：
    set PYTHONPATH=.
    python -m src.audio.train_ae --epochs 20
产物：
    models/audio/autoencoder_v1.pt          权重+配置+scaler+阈值（不进 Git）
    reports/audio/metrics_ae_v1.json        真实指标
    reports/audio/figures/*.png             分布图/ROC
    reports/audio/badcases_ae_v1.csv        FP/FN 清单（待人工复核，不自动归因）
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..common.paths import MODELS_DIR, REPORTS_DIR, ensure_dir
from .config import AudioConfig, DEFAULT_CONFIG, AUDIO_CONFIG_VERSION, THRESHOLD_VERSION
from .data_cache import load_group
from .dataset import partition_records
from .metrics import threshold_from_normal_val, evaluate_scores, roc_curve_points
from .models import ConvAutoEncoder, MODEL_VERSION_AE
from . import visualization as viz


def _indices_by_section(meta, sections, label="normal"):
    secs = {str(s) for s in sections}
    return [i for i, m in enumerate(meta)
            if m["label"] == label and str(m["section"]) in secs]


def _all_indices(meta):
    return list(range(len(meta)))


@torch.no_grad()
def _scores(model, mel, indices, mean, std, device, batch=128):
    model.eval()
    out = []
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 1, -1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 1, -1, 1)
    for s in range(0, len(indices), batch):
        idx = indices[s:s + batch]
        x = torch.from_numpy(mel[idx].astype(np.float32)).unsqueeze(1)
        x = (x - mean_t) / (std_t + 1e-6)
        x = x.to(device)
        err = model.reconstruction_error(x)
        out.append(err.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train(epochs=20, batch_size=64, lr=1e-3, seed=42, cfg: AudioConfig = DEFAULT_CONFIG):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    train_mel, train_meta = load_group("train")
    src_mel, src_meta = load_group("source_test")
    tgt_mel, tgt_meta = load_group("target_test")

    parts = partition_records(train_meta, cfg)
    # partition 返回 dict；这里用 sample_id -> 行号 映射，避免依赖对象类型
    sid_to_i = {m["sample_id"]: i for i, m in enumerate(train_meta)}
    fit_idx = [sid_to_i[r["sample_id"] if isinstance(r, dict) else r.sample_id]
               for r in parts["fit_normal"]]
    val_idx = [sid_to_i[r["sample_id"] if isinstance(r, dict) else r.sample_id]
               for r in parts["val_normal"]]
    print(f"[split] fit={len(fit_idx)} val={len(val_idx)} "
          f"source={len(src_meta)} target={len(tgt_meta)}")

    # 归一化统计只来自 fit 正常段（按 Mel 频带）
    fit_arr = train_mel[fit_idx].astype(np.float32)
    mean = fit_arr.mean(axis=(0, 2), keepdims=False)
    std = fit_arr.std(axis=(0, 2), keepdims=False)

    mean_t = torch.tensor(mean).view(1, 1, -1, 1)
    std_t = torch.tensor(std).view(1, 1, -1, 1)
    x_fit = torch.from_numpy(fit_arr).unsqueeze(1)
    x_fit = (x_fit - mean_t) / (std_t + 1e-6)
    dl = DataLoader(TensorDataset(x_fit), batch_size=batch_size, shuffle=True)

    model = ConvAutoEncoder(n_mels=cfg.n_mels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(x_fit)

        val_scores = _scores(model, train_mel, val_idx, mean, std, device)
        val_loss = float(val_scores.mean())
        history.append({"epoch": ep, "train_loss": train_loss, "val_recon_error": val_loss})
        print(f"  epoch {ep:02d}/{epochs} train_mse={train_loss:.5f} val_err={val_loss:.5f}",
              flush=True)

    # 阈值：仅由验证正常段高分位决定
    val_scores = _scores(model, train_mel, val_idx, mean, std, device)
    threshold = threshold_from_normal_val(val_scores, cfg.threshold_quantile)
    empirical_fpr = float((val_scores >= threshold).mean())

    def eval_group(mel, meta, name):
        idx = list(range(len(meta)))
        scores = _scores(model, mel, idx, mean, std, device)
        labels = [1 if m["label"] == "anomaly" else 0 for m in meta]
        metrics = evaluate_scores(labels, scores, threshold)
        roc = roc_curve_points(labels, scores)
        # 图
        fig_dir = ensure_dir(REPORTS_DIR / "audio" / "figures")
        normal_s = scores[[i for i, y in enumerate(labels) if y == 0]]
        anom_s = scores[[i for i, y in enumerate(labels) if y == 1]]
        viz.plot_score_distribution(
            normal_s, anom_s, threshold,
            fig_dir / f"score_dist_{name}.png", f"{name} reconstruction score")
        if roc is not None:
            viz.plot_roc(labels, scores, fig_dir / f"roc_{name}.png", f"ROC {name}")
        # 逐样本结果，供 badcase 与 API 抽样
        rows = []
        for i, m in enumerate(meta):
            pred = "anomaly" if scores[i] >= threshold else "normal"
            err_type = ""
            if m["label"] == "normal" and pred == "anomaly":
                err_type = "FP"
            elif m["label"] == "anomaly" and pred == "normal":
                err_type = "FN"
            rows.append({
                "sample_id": m["sample_id"], "domain": m["domain"],
                "section": m["section"], "label": m["label"],
                "prediction": pred, "score": float(scores[i]),
                "threshold": threshold, "error_type": err_type,
                "augmentation": "clean",
            })
        return metrics, roc, rows

    src_metrics, src_roc, src_rows = eval_group(src_mel, src_meta, "source_test")
    tgt_metrics, tgt_roc, tgt_rows = eval_group(tgt_mel, tgt_meta, "target_test")

    # Badcase CSV（只列 FP/FN，归因留空给人工，不自动编造）
    bc_path = REPORTS_DIR / "audio" / "badcases_ae_v1.csv"
    ensure_dir(bc_path.parent)
    bad = [r for r in src_rows + tgt_rows if r["error_type"] in ("FP", "FN")]
    with bc_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(src_rows[0].keys()))
        w.writeheader()
        w.writerows(bad)

    report = {
        "model_version": MODEL_VERSION_AE,
        "config_version": AUDIO_CONFIG_VERSION,
        "threshold_version": THRESHOLD_VERSION,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_seconds": round(time.time() - t0, 1),
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "data_sizes": {"fit_normal": len(fit_idx), "val_normal": len(val_idx),
                       "source_test": len(src_meta), "target_test": len(tgt_meta)},
        "threshold": threshold,
        "threshold_quantile": cfg.threshold_quantile,
        "val_normal_empirical_fpr": empirical_fpr,
        "source_test": src_metrics,
        "target_test": tgt_metrics,
        "roc_source": src_roc,
        "roc_target": tgt_roc,
        "badcase_count": len(bad),
        "notes": [
            "normal-only无监督AutoEncoder; 异常标签未参与训练或阈值选择",
            "阈值来自section05正常验证集99分位",
            "target_test为D04内部跨工况域偏移; D05独立数据集未到位, 不宣称D05泛化",
            "anomaly_score与confidence在推理层分别计算, 见inference.py",
        ],
    }
    metrics_path = REPORTS_DIR / "audio" / "metrics_ae_v1.json"
    ensure_dir(metrics_path.parent)
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    ckpt_dir = ensure_dir(MODELS_DIR / "audio")
    ckpt_path = ckpt_dir / "autoencoder_v1.pt"
    torch.save({
        "model_state": model.state_dict(),
        "model_version": MODEL_VERSION_AE,
        "config": cfg.to_dict(),
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "threshold": threshold,
        "threshold_quantile": cfg.threshold_quantile,
        "history": history,
    }, ckpt_path)

    print("[source]", json.dumps({k: src_metrics[k] for k in
          ("auroc", "auprc", "recall_anomaly", "f1", "normal_false_positive_rate")}, ensure_ascii=False))
    print("[target]", json.dumps({k: tgt_metrics[k] for k in
          ("auroc", "auprc", "recall_anomaly", "f1", "normal_false_positive_rate")}, ensure_ascii=False))
    print(f"[saved] {metrics_path}")
    print(f"[saved] {ckpt_path}")
    print(f"[badcases] {len(bad)} -> {bc_path}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
