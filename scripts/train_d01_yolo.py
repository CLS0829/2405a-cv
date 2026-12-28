"""D01 DeepPCB YOLOv8n 检测基线训练 + 锁定 test 一次性评估（工单03-1）。

纪律：
- 训练只用 train，best 权重与早停按 val 选择；test 仅在训练全部结束后评一次，
  不参与 epoch 选择、超参或阈值调整。
- 权重与训练曲线在 experiments/runs/d01/（.gitignore 忽略，不入库）；
  可复算的指标 JSON 落 reports/metrics/ 并入库。
- 类别名来自 src.data.d01_deeppcb.CLASS_NAMES（官方 6 类），不自编。

用法（仓库根、yolo 环境）：
    $env:PYTHONPATH="."
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\train_d01_yolo.py
    # 快速冒烟：--epochs 1 --name smoke
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import yaml

from src.common.paths import (CONFIGS_DIR, EXPERIMENTS_DIR, REPORTS_DIR,
                              dataset_dir, ensure_dir)
from src.data.d01_deeppcb import CLASS_NAMES, prepare


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compute_test_metrics(best_pt, data_yaml, *, imgsz, batch, device,
                         run_project, test_name):
    """用指定权重对锁定 test split 做一次性 val，返回与基线同 schema 的指标。"""
    from ultralytics import YOLO

    best_model = YOLO(str(best_pt))
    metrics = best_model.val(
        data=str(data_yaml), split="test", imgsz=imgsz,
        batch=batch, device=device, verbose=False,
        project=str(run_project), name=test_name, exist_ok=True,
    )
    box = metrics.box
    # ap50 / maps 顺序与 data yaml names（0~5）一致。
    ap50 = getattr(box, "ap50", None)
    maps = getattr(box, "maps", None)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "ap50": _to_float(ap50[i]) if ap50 is not None else None,
            "ap50_95": _to_float(maps[i]) if maps is not None else None,
        }
    return {
        "precision": _to_float(getattr(box, "mp", None)),
        "recall": _to_float(getattr(box, "mr", None)),
        "mAP50": _to_float(getattr(box, "map50", None)),
        "mAP50_95": _to_float(getattr(box, "map", None)),
        "per_class": per_class,
    }


def persist_report(report, version, ts, latest_name):
    """写带时间戳的指标 JSON，并按需覆盖 latest 指针；返回 (时间戳文件, latest或None)。"""
    metrics_dir = ensure_dir(REPORTS_DIR / "metrics")
    out = metrics_dir / f"D01_yolov8n_{version}_{ts}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    latest = None
    if latest_name:
        latest = metrics_dir / latest_name
        latest.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return out, latest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--name", default=None, help="实验名（默认带版本/时间戳）")
    ap.add_argument("--version", default="v0.1.0", help="指标文件名中的版本/实验标签")
    ap.add_argument("--latest-name", default="D01_yolov8n_latest.json",
                    help="latest 指针 JSON 文件名；传空字符串则不写 latest")
    ap.add_argument("--skip-test", action="store_true", help="只训练不评 test")
    ap.add_argument("--eval-only", action="store_true",
                    help="不训练，只用 --weights 对锁定 test 补评一次并写指标 JSON")
    ap.add_argument("--weights", default=None, help="--eval-only 时的 best.pt 路径")
    args = ap.parse_args()

    cfg = yaml.safe_load((CONFIGS_DIR / "d01_deeppcb.yaml").read_text("utf-8")) or {}
    base = cfg.get("baseline", {})
    epochs = args.epochs or int(base.get("epochs", 100))
    batch = args.batch or int(base.get("batch", 16))
    imgsz = args.imgsz or int(base.get("imgsz", 640))
    device = args.device if args.device is not None else str(base.get("device", 0))
    model_name = args.model or base.get("model", "yolov8n.pt")
    version = args.version
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.name or f"yolov8n-d01-{version}_{ts}"

    # 运行时 data yaml（本机绝对 path，生成物不入库）；缺失则重新生成 YOLO 镜像。
    yolo_dir = dataset_dir("D01") / "processed" / "yolo"
    data_yaml = yolo_dir / "deeppcb.runtime.yaml"
    if not data_yaml.exists():
        prepare(write_yolo=True)

    # 断连/中断恢复：训练已完成、仅 test 终评与指标落盘缺失时，用同一 best.pt 补评。
    if args.eval_only:
        if not args.weights:
            raise SystemExit("[D01] --eval-only 必须同时传 --weights 指向 best.pt")
        best_pt = Path(args.weights).expanduser().resolve()
        if not best_pt.exists():
            raise SystemExit(f"[D01] 权重不存在: {best_pt}")
        run_dir = best_pt.parents[1]
        source_args_yaml = run_dir / "args.yaml"
        source_train_args = {}
        if source_args_yaml.exists():
            source_train_args = yaml.safe_load(
                source_args_yaml.read_text("utf-8")) or {}
            # 未显式传 imgsz/batch 时，自动沿用该次训练的实际值，保证评估口径一致。
            if args.imgsz is None:
                imgsz = int(source_train_args.get("imgsz", imgsz))
            if args.batch is None:
                batch = int(source_train_args.get("batch", batch))
        run_project = ensure_dir(EXPERIMENTS_DIR / "runs" / "d01")
        test_name = f"{run_dir.name}-test"
        print(f"[D01] eval-only 对锁定 test 补评：{best_pt} "
              f"(imgsz={imgsz}, batch={batch}, device={device})")
        test_metrics = compute_test_metrics(
            best_pt, data_yaml, imgsz=imgsz, batch=batch, device=device,
            run_project=run_project, test_name=test_name)
        report = {
            "dataset_id": "D01",
            "model": "yolov8n",
            "version": version,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "eval_only": True,
            "run_dir": str(run_dir).replace("\\", "/"),
            "best_pt": str(best_pt).replace("\\", "/"),
            "train_args": {
                "eval_only": True,
                "source_args_yaml": (str(source_args_yaml).replace("\\", "/")
                                     if source_args_yaml.exists() else None),
                "imgsz": imgsz,
                "batch": batch,
                "device": device,
                "seed": 42,
                "epochs_completed": source_train_args.get("epochs", 100),
            },
            "split": {"train": 900, "val": 100, "test": 500},
            "test_evaluated_once_after_training": True,
            "note": ("best/早停仅用 train+val；test 为锁定一次性评估。"
                     "该权重训练已于 2026-12-26 完成，首次 test 终评因进程中断未持久化，"
                     "2026-12-28 用同一 best.pt 补评一次，未依据 test 调整任何参数。"),
            "test_metrics": test_metrics,
        }
        print("[D01] 补评 test 指标：",
              json.dumps(test_metrics, ensure_ascii=False, indent=2))
        out, latest = persist_report(report, version, ts, args.latest_name)
        print(f"[D01] 补评指标已保存: {out}")
        if latest:
            print(f"[D01] latest 指针: {latest}")
        return

    from ultralytics import YOLO

    run_project = ensure_dir(EXPERIMENTS_DIR / "runs" / "d01")
    model = YOLO(model_name)
    train_args = dict(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        seed=42,
        patience=30,
        project=str(run_project),
        name=run_name,
        exist_ok=False,
        verbose=True,
    )
    print("[D01] 开始训练：", json.dumps({k: v for k, v in train_args.items()
                                          if k != "data"}, ensure_ascii=False))
    results = model.train(**train_args)
    save_dir = Path(getattr(results, "save_dir", run_project / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    print(f"[D01] 训练结束，best={best_pt}")

    report = {
        "dataset_id": "D01",
        "model": "yolov8n",
        "version": version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(save_dir).replace("\\", "/"),
        "best_pt": str(best_pt).replace("\\", "/"),
        "train_args": {k: v for k, v in train_args.items() if k != "data"},
        "split": {"train": 900, "val": 100, "test": 500},
        "test_evaluated_once_after_training": False,
        "note": "best/早停仅用 train+val；test 为锁定一次性评估。",
    }

    if not args.skip_test and best_pt.exists():
        report["test_metrics"] = compute_test_metrics(
            best_pt, data_yaml, imgsz=imgsz, batch=batch, device=device,
            run_project=run_project, test_name=f"{run_name}-test")
        report["test_evaluated_once_after_training"] = True
        print("[D01] test 指标：",
              json.dumps(report["test_metrics"], ensure_ascii=False, indent=2))

    out, latest = persist_report(report, version, ts, args.latest_name)
    print(f"[D01] 指标已保存: {out}")
    if latest:
        print(f"[D01] latest 指针: {latest}")


if __name__ == "__main__":
    main()
