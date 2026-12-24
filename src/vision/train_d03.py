"""D03 ResNet18 OK/NG 基线训练。

产出（权重被 .gitignore 忽略，元数据入库便于追溯）：
  models/D03_Casting/<version>.pt                 最佳权重
  models/D03_Casting/class_map.json               类别映射
  models/D03_Casting/latest.json                  当前可推理版本指针
  models/D03_Casting/registry.jsonl               模型注册记录（追加）
  experiments/D03/<run_id>/history.csv            每 epoch 指标
  experiments/D03/<run_id>/train_meta.json        数据/模型/参数/git/指标全记录

用法：
  python scripts/train_d03.py                 # 用 configs/d03_casting.yaml
  python scripts/train_d03.py --epochs 2 --batch-size 32   # 临时覆盖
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
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path, ensure_dataset_dirs  # noqa: E402
from src.common.logging_utils import get_logger  # noqa: E402
from src.common.seed import set_seed  # noqa: E402
from src.vision.d03_dataset import CastingCSVDataset, build_transforms  # noqa: E402
from src.vision.model import build_resnet18  # noqa: E402

logger = get_logger("d03_train")


def git_info() -> dict:
    """记录当前代码版本，保证实验可复现（工单 F11 / 5.1）。"""
    def run(args):
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
    }


def evaluate(model, loader, device, criterion):
    model.eval()
    losses, all_y, all_p = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(loss.item())
            all_y.append(y.cpu().numpy())
            all_p.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_p)
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="d03_casting.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = ensure_dataset_dirs(cfg)
    tcfg = cfg["train"]
    epochs = args.epochs or tcfg["epochs"]
    batch_size = args.batch_size or tcfg["batch_size"]
    lr = args.lr or tcfg["lr"]
    seed = int(cfg["split"]["seed"])
    set_seed(seed)

    device = torch.device(tcfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    logger.info("设备: %s | torch %s | cuda %s", device, torch.__version__,
                torch.version.cuda if torch.cuda.is_available() else "N/A")

    img_size = int(cfg["dataset"]["image_size"])
    mean, std = cfg["dataset"]["mean"], cfg["dataset"]["std"]
    train_ds = CastingCSVDataset(paths["splits"] / "train.csv",
                                 build_transforms(img_size, True, mean, std))
    val_ds = CastingCSVDataset(paths["splits"] / "val.csv",
                               build_transforms(img_size, False, mean, std))
    logger.info("train=%d val=%d", len(train_ds), len(val_ds))

    # Windows 下多进程加载偶发不稳定，worker 数保守取 2
    nw = 0 if platform.system() == "Windows" else int(tcfg.get("num_workers", 4))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=nw, pin_memory=torch.cuda.is_available())
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw)

    # 类别加权，缓解 OK/NG 不均衡（NG 较多）
    counts = train_ds.df["label_idx"].value_counts().to_dict()
    class_weights = None
    if tcfg.get("class_balanced_loss", True):
        total = sum(counts.values())
        class_weights = torch.tensor(
            [total / (2 * counts.get(i, 1)) for i in range(2)],
            dtype=torch.float32, device=device)
        logger.info("类别样本数: %s -> 权重 %s", counts, class_weights.cpu().tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_resnet18(num_classes=2, pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                weight_decay=float(tcfg.get("weight_decay", 1e-4)))

    version = cfg["model"]["version"]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "experiments" / "D03" / f"{run_id}_{version}"
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = paths["weights"]
    weights_path = weights_dir / f"{version}.pt"

    best_f1, best_epoch, patience, bad_epochs = -1.0, -1, int(tcfg.get("early_stop_patience", 4)), 0
    history = []
    started = datetime.now().isoformat(timespec="seconds")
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
        val_metrics = evaluate(model, val_dl, device, criterion)
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        logger.info("epoch %02d/%d train_loss=%.4f val_acc=%.4f P=%.4f R=%.4f F1=%.4f",
                    epoch, epochs, train_loss, val_metrics["accuracy"],
                    val_metrics["precision"], val_metrics["recall"], val_metrics["f1"])

        if val_metrics["f1"] > best_f1:
            best_f1, best_epoch = val_metrics["f1"], epoch
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(),
                        "epoch": epoch, "val_metrics": val_metrics,
                        "class_to_idx": cfg["dataset"]["class_to_idx"],
                        "image_size": img_size}, weights_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("验证 F1 连续 %d 轮未提升，提前停止。", patience)
                break

    finished = datetime.now().isoformat(timespec="seconds")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, encoding="utf-8-sig")

    # 类别映射与 latest 指针（API 据此加载当前版本）
    class_map = {"0": "OK", "1": "NG", "idx_to_label": cfg["dataset"]["idx_to_label"]}
    (weights_dir / "class_map.json").write_text(
        json.dumps(class_map, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = {"model_version": version, "weights": str(weights_path.relative_to(ROOT)).replace("\\", "/"),
              "class_map": "models/D03_Casting/class_map.json",
              "best_epoch": best_epoch, "best_val_f1": best_f1, "updated_at": finished}
    (weights_dir / "latest.json").write_text(
        json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = ROOT / "data_versions" / "D03_manifest_v1.0.json"
    manifest_stats = {}
    if manifest_path.exists():
        manifest_stats = json.loads(manifest_path.read_text(encoding="utf-8")).get("stats", {})

    meta = {
        "run_id": run_id,
        "dataset_id": "D03",
        "dataset_version": cfg["dataset"]["version"],
        "manifest_stats": manifest_stats,
        "model_name": cfg["model"]["name"],
        "model_version": version,
        "pretrained_requested": True,
        "pretrained_loaded": bool(getattr(model, "pretrained_loaded", False)),
        "params": {"epochs": epochs, "batch_size": batch_size, "lr": lr,
                   "weight_decay": float(tcfg.get("weight_decay", 1e-4)),
                   "seed": seed, "image_size": img_size,
                   "class_balanced_loss": bool(tcfg.get("class_balanced_loss", True))},
        "split_counts": {"train": len(train_ds), "val": len(val_ds)},
        "best_epoch": best_epoch,
        "best_val_metrics": {"f1": best_f1},
        "started_at": started,
        "finished_at": finished,
        "duration_sec": round(time.time() - t0, 1),
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__,
                        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "git": git_info(),
        "weights": latest["weights"],
        "history_csv": str((run_dir / "history.csv").relative_to(ROOT)).replace("\\", "/"),
    }
    (run_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 模型注册（JSONL，后续由 API/SQLite 统一管理）
    registry = weights_dir / "registry.jsonl"
    with registry.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"model_version": version, "created_at": finished,
                            "weights": latest["weights"], "best_val_f1": best_f1,
                            "git_commit": meta["git"]["commit"],
                            "dataset_version": cfg["dataset"]["version"]},
                           ensure_ascii=False) + "\n")

    logger.info("训练完成，最佳 val F1=%.4f @epoch %d", best_f1, best_epoch)
    logger.info("权重: %s", weights_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
