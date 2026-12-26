"""D03 工单03-1 任务3：骨干 / 数据增强 / 类别权重消融实验。

严格口径：
- 训练只用 train.csv，best epoch 与早停只看 val.csv；
- NG 阈值只允许在 val 概率上选择（见 src/evaluation/d03_threshold.py）；
- test_clean.csv 在配置与阈值全部锁定后只评估一次，**不根据 test 结果回头调参**；
- 每个变体保存为独立权重 ablation_<variant>.pt，**不更新 latest.json**，
  因此不会自动替换工单02线上 resnet18-d03-v0.1.0；是否切换由 val/test 对照与人工确认决定。

用法：
  python scripts/run_d03_ablation.py --variants robust,weightoff
  python scripts/run_d03_ablation.py --variants wide50 --epochs 12
  python scripts/run_d03_ablation.py --variants all
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, ensure_dataset_dirs  # noqa: E402
from src.common.seed import set_seed  # noqa: E402
from src.vision.d03_dataset import CastingCSVDataset, build_transforms  # noqa: E402
from src.vision.model import build_classifier  # noqa: E402
from src.evaluation.evaluate_d03 import compute_metrics, plot_confusion  # noqa: E402
from src.evaluation.d03_threshold import (  # noqa: E402
    best_f1_threshold, max_recall_with_precision_floor, metrics_at_threshold)

# 预注册的消融配置：除被研究变量外，其余超参与工单02基线保持一致。
VARIANTS = {
    # 更强但物理合理的增强（尺度/平移/光照/模糊/噪声），resnet18 + 类别加权。
    "robust": {"backbone": "resnet18", "profile": "robust",
               "class_weight": True, "batch_size": 64},
    # 去掉类别加权，验证温和不均衡下加权损失的实际作用。
    "weightoff": {"backbone": "resnet18", "profile": "baseline",
                  "class_weight": False, "batch_size": 64},
    # 骨干对比：wide_resnet50_2（本机已缓存 ImageNet 权重），batch 调小防显存不足。
    "wide50": {"backbone": "wide_resnet50_2", "profile": "baseline",
               "class_weight": True, "batch_size": 32},
}


def git_info() -> dict:
    def run(args):
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run(["git", "rev-parse", "HEAD"]),
            "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(run(["git", "status", "--porcelain"]))}


def collect_probs(model, loader, device):
    """返回 y_true, ng_prob, paths（不更新参数）。"""
    model.eval()
    ys, ps, paths = [], [], []
    with torch.no_grad():
        for x, y, p in loader:
            logits = model(x.to(device))
            prob = torch.softmax(logits, dim=1)[:, 1]
            ys.append(y.numpy())
            ps.append(prob.cpu().numpy())
            paths.extend(list(p))
    return np.concatenate(ys), np.concatenate(ps), paths


def train_one(variant: str, cfg: dict, paths: dict, device,
              epochs: int, patience: int, lr: float):
    spec = VARIANTS[variant]
    img_size = int(cfg["dataset"]["image_size"])
    mean, std = cfg["dataset"]["mean"], cfg["dataset"]["std"]
    seed = int(cfg["split"]["seed"])
    set_seed(seed)

    train_ds = CastingCSVDataset(
        paths["splits"] / "train.csv",
        build_transforms(img_size, True, mean, std, profile=spec["profile"]))
    val_ds = CastingCSVDataset(
        paths["splits"] / "val.csv",
        build_transforms(img_size, False, mean, std))
    nw = 0 if platform.system() == "Windows" else int(cfg["train"].get("num_workers", 4))
    bs = spec["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=nw, pin_memory=torch.cuda.is_available())
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    counts = train_ds.df["label_idx"].value_counts().to_dict()
    if spec["class_weight"]:
        total = sum(counts.values())
        weights = torch.tensor(
            [total / (2 * counts.get(i, 1)) for i in range(2)],
            dtype=torch.float32, device=device)
    else:
        weights = None
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_classifier(spec["backbone"], num_classes=2,
                             pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=float(cfg["train"].get("weight_decay", 1e-4)))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"ablation_{variant}"
    run_dir = ROOT / "experiments" / "D03" / "ablation" / f"{run_id}_{version}"
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_path = paths["weights"] / f"{version}.pt"

    best_f1, best_epoch, bad = -1.0, -1, 0
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)

        vy, vp, _ = collect_probs(model, val_dl, device)
        val_pred = (vp >= 0.5).astype(int)
        val_metrics = compute_metrics(vy, val_pred)
        row = {"epoch": epoch, "train_loss": train_loss,
               "val_accuracy": val_metrics["accuracy"],
               "val_precision_NG": val_metrics["precision_NG"],
               "val_recall_NG": val_metrics["recall_NG"],
               "val_f1_NG": val_metrics["f1_NG"]}
        history.append(row)
        print(f"[{variant}] epoch {epoch:02d}/{epochs} loss={train_loss:.4f} "
              f"val P={row['val_precision_NG']:.4f} R={row['val_recall_NG']:.4f} "
              f"F1={row['val_f1_NG']:.4f}", flush=True)

        if val_metrics["f1_NG"] > best_f1:
            best_f1, best_epoch, bad = val_metrics["f1_NG"], epoch, 0
            torch.save({"state_dict": model.state_dict(),
                        "epoch": epoch, "val_metrics": val_metrics,
                        "class_to_idx": cfg["dataset"]["class_to_idx"],
                        "image_size": img_size,
                        "backbone": spec["backbone"],
                        "variant": variant}, weights_path)
        else:
            bad += 1
            if bad >= patience:
                print(f"[{variant}] val F1 连续 {patience} 轮未提升，早停。", flush=True)
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False,
                                 encoding="utf-8-sig")

    # 载入最佳 checkpoint，再做 val 概率/阈值与 test 评估。
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    val_y, val_p, _ = collect_probs(model, val_dl, device)
    thr_f1 = best_f1_threshold(val_y, val_p)
    thr_prec = max_recall_with_precision_floor(val_y, val_p, min_precision=0.99)
    threshold_info = {
        "note": "阈值仅由 val 概率选择；test 不参与阈值/早停/骨干选择。",
        "threshold_0.5": metrics_at_threshold(val_y, val_p, 0.5),
        "val_best_f1": {k: v for k, v in thr_f1.items() if k != "candidates"},
        "val_precision_floor_0.99": (
            {k: v for k, v in thr_prec.items() if k != "candidates"}
            if thr_prec else None),
    }
    (run_dir / "val_thresholds.json").write_text(
        json.dumps(threshold_info, ensure_ascii=False, indent=2), encoding="utf-8")

    test_csv = paths["splits"] / "test_clean.csv"
    if not test_csv.exists():
        test_csv = paths["splits"] / "test.csv"
    test_ds = CastingCSVDataset(
        test_csv, build_transforms(img_size, False, mean, std))
    test_dl = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)
    ty, tp, tpaths = collect_probs(model, test_dl, device)

    def eval_test(threshold: float, tag: str):
        pred = (tp >= threshold).astype(int)
        m = compute_metrics(ty, pred)
        return tag, threshold, m, pred

    test_results = [eval_test(0.5, "fixed_0.5")]
    selected_thr = float(thr_f1["threshold"])
    if abs(selected_thr - 0.5) > 1e-9:
        test_results.append(eval_test(selected_thr, "val_best_f1_threshold"))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pred_rows = []
    idx_to_label = {0: "OK", 1: "NG"}
    pred_at_05 = (tp >= 0.5).astype(int)
    for i, pth in enumerate(tpaths):
        pred_rows.append({
            "case_id": f"D03_TESTCLEAN_{i:04d}",
            "input_path": pth,
            "gt_label": idx_to_label[int(ty[i])],
            "gt_idx": int(ty[i]),
            "pred_label": idx_to_label[int(pred_at_05[i])],
            "pred_idx": int(pred_at_05[i]),
            "ng_prob": float(tp[i]),
            "confidence": float(max(tp[i], 1 - tp[i])),
            "model_version": version,
            "correct": bool(pred_at_05[i] == ty[i]),
        })
    pred_df = pd.DataFrame(pred_rows)
    pred_csv = paths["predictions"] / f"D03_test_clean_{version}_{ts}.csv"
    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    metrics_payload = {
        "variant": variant,
        "backbone": spec["backbone"],
        "augment_profile": spec["profile"],
        "class_balanced_loss": spec["class_weight"],
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "test_csv": test_csv.name,
        "n_test": int(len(ty)),
        "thresholds": {},
        "predictions_csv": str(pred_csv.relative_to(ROOT)).replace("\\", "/"),
    }
    for tag, thr, m, pred in test_results:
        metrics_payload["thresholds"][tag] = {"threshold": thr, **m}
        fig = paths["reports"] / "figures" / f"D03_cm_test_clean_{version}_{ts}_{tag}.png"
        plot_confusion(m["confusion_matrix"], fig)

    metrics_json = paths["reports"] / "metrics" / f"D03_test_clean_{version}_{ts}.json"
    metrics_json.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    meta = {
        "run_id": run_id, "variant": variant, "dataset_id": "D03",
        "model_version": version, "spec": spec,
        "params": {"epochs": epochs, "patience": patience, "lr": lr,
                   "seed": seed, "image_size": img_size},
        "train_size": len(train_ds), "val_size": len(val_ds),
        "best_epoch": best_epoch, "best_val_f1": best_f1,
        "duration_sec": round(time.time() - t0, 1),
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__,
                        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "git": git_info(),
        "weights": str(weights_path.relative_to(ROOT)).replace("\\", "/"),
        "updated_latest_pointer": False,
    }
    (run_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 释放显存，便于串行跑下一个变体。
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    primary = metrics_payload["thresholds"]["fixed_0.5"]
    print(f"[{variant}] TEST@0.5 acc={primary['accuracy']:.4f} "
          f"P={primary['precision_NG']:.4f} R={primary['recall_NG']:.4f} "
          f"F1={primary['f1_NG']:.4f} CM={primary['confusion_matrix']}", flush=True)
    return metrics_payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all",
                    help="逗号分隔: robust,weightoff,wide50 或 all")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config("d03_casting.yaml")
    paths = ensure_dataset_dirs(cfg)
    epochs = args.epochs or int(cfg["train"]["epochs"])
    patience = args.patience or int(cfg["train"].get("early_stop_patience", 4))
    lr = float(cfg["train"]["lr"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device} | variants={args.variants} | epochs={epochs}")

    if args.variants == "all":
        variants = list(VARIANTS.keys())
    else:
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        bad = [v for v in variants if v not in VARIANTS]
        if bad:
            raise ValueError(f"未知变体 {bad}，可选 {list(VARIANTS)}")

    all_metrics = []
    for v in variants:
        all_metrics.append(train_one(v, cfg, paths, device, epochs, patience, lr))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = paths["reports"] / "metrics" / f"D03_ablation_summary_{ts}.json"
    summary.write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(f"\n汇总已保存: {summary}")
    print("说明：所有 test 指标均为锁定配置后的一次性评估；未更新 latest 指针。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
