"""任务2 对照：Log-Mel CNN 有监督分类 + 按 section 留一交叉验证。

为什么需要这个脚本 / 它的边界（重要）：
    D04 官方 train 目录只有正常声音，异常标签只存在于 source/target_test。
    因此“有监督 CNN”无法在不碰测试异常的情况下按官方协议训练。这里把
    source_test 按设备 section(00/01/02) 做 Leave-One-Section-Out：
    用其中两个 section 的正常+异常训练，预测没见过的第三个 section，
    每条样本都由不含其设备的模型打分，避免同 section 泄漏。

    这是**有监督上限对照实验**，用于和 normal-only AutoEncoder 比较两类思路，
    样本量小、且使用了测试目录中的异常标签，不能与 AE 的无监督指标宣称为
    “同一训练协议”，也不能代表官方 benchmark 成绩。
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..common.paths import REPORTS_DIR, ensure_dir
from .config import DEFAULT_CONFIG
from .data_cache import load_group
from .models import MelCNN, MODEL_VERSION_CNN
from .metrics import evaluate_scores, roc_curve_points


def _fit_scaler(x: np.ndarray):
    mean = x.mean(axis=(0, 2), keepdims=True)
    std = x.std(axis=(0, 2), keepdims=True)
    return mean, std


def run(epochs: int = 40, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mel, meta = load_group("source_test")
    sections = sorted({m["section"] for m in meta})
    labels = np.array([1 if m["label"] == "anomaly" else 0 for m in meta])
    sec_arr = np.array([m["section"] for m in meta])

    oof_score = np.zeros(len(meta), dtype=np.float32)
    fold_reports = []

    for held in sections:
        tr = np.where(sec_arr != held)[0]
        te = np.where(sec_arr == held)[0]
        mean, std = _fit_scaler(mel[tr].astype(np.float32))

        mean_t = torch.tensor(mean.reshape(1, 1, -1, 1))
        std_t = torch.tensor(std.reshape(1, 1, -1, 1))

        def prep(idx):
            x = torch.from_numpy(mel[idx].astype(np.float32)).unsqueeze(1)
            x = (x - mean_t) / (std_t + 1e-6)
            y = torch.from_numpy(labels[idx].astype(np.float32))
            return x, y

        xtr, ytr = prep(tr)
        xte, _ = prep(te)
        dl = DataLoader(TensorDataset(xtr, ytr), batch_size=32, shuffle=True)

        model = MelCNN(n_mels=DEFAULT_CONFIG.n_mels).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(epochs):
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(xte), 64):
                logits.append(model(xte[s:s + 64].to(device)).cpu())
            prob = torch.sigmoid(torch.cat(logits)).numpy()
        oof_score[te] = prob

        m = evaluate_scores(labels[te], prob, 0.5)
        fold_reports.append({"held_out_section": held, **{
            k: m[k] for k in ("n", "auroc", "auprc", "recall_anomaly", "f1",
                              "normal_false_positive_rate")}})
        print(f"[fold held={held}] AUROC={m['auroc']} Recall={m['recall_anomaly']:.3f} "
              f"F1={m['f1']:.3f}", flush=True)

    overall = evaluate_scores(labels, oof_score, 0.5)
    report = {
        "model_version": MODEL_VERSION_CNN + "-section-oof",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "supervised_leave_one_section_out_on_source_test",
        "warning": "使用source_test异常标签做有监督对照; 与normal-only AE训练协议不同, 不可直接当作同协议基线提升",
        "epochs": epochs, "sections": sections,
        "overall_oof": {k: overall[k] for k in
                        ("auroc", "auprc", "precision_anomaly", "recall_anomaly",
                         "f1", "normal_false_positive_rate", "confusion_matrix")},
        "folds": fold_reports,
        "roc": roc_curve_points(labels, oof_score),
    }
    out = ensure_dir(REPORTS_DIR / "audio") / "metrics_cnn_cv_v1.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[overall OOF]", json.dumps(report["overall_oof"], ensure_ascii=False))
    print(f"[saved] {out}")
    return report


if __name__ == "__main__":
    run()
