"""聚合多个 D02 模型版本在同一 source(test/golden) 上的评测指标。

用于工单03-1 多种子/多策略对照：从 reports/metrics 下取每个版本最新一次评测 JSON，
结合模型 meta.json 记录的采样种子/分辨率/阈值，输出 Markdown 表与 mean±std。

用法：
  python scripts/aggregate_d02_versions.py --source test \
      patchcore-d02-v0.1.0 \
      patchcore-d02-v0.2.0-res256 \
      patchcore-d02-v0.2.0-res256-s123
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path  # noqa: E402

METRIC_COLS = [
    ("image_auroc", "Image AUROC"),
    ("pixel_auroc", "Pixel AUROC"),
    ("aupro", "AUPRO"),
    ("image_precision", "Precision"),
    ("image_recall", "Recall"),
    ("image_f1", "F1"),
    ("accuracy", "Acc"),
]


def latest_metric(metrics_dir: Path, source: str, version: str) -> Path | None:
    files = sorted(metrics_dir.glob(f"D02_{source}_{version}_*.json"))
    return files[-1] if files else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--source", default="test", choices=["test", "golden"])
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    cfg = load_config("d02_mvtec.yaml")
    model_root = resolve_project_path(cfg["model"]["weights_dir"])
    metrics_dir = ROOT / "reports" / "metrics"

    rows = []
    for ver in args.versions:
        mj = latest_metric(metrics_dir, args.source, ver)
        if mj is None:
            print(f"[跳过] 未找到 {ver} 的 {args.source} 指标 JSON", file=sys.stderr)
            continue
        d = json.loads(mj.read_text(encoding="utf-8"))
        meta_f = model_root / ver / "meta.json"
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}
        screw = (d.get("per_category") or {}).get("screw", {})
        bottle = (d.get("per_category") or {}).get("bottle", {})
        rows.append({
            "version": ver,
            "sample_seed": meta.get("sample_seed", meta.get("split_seed", 42)),
            "image_size": d.get("pixel_resolution", meta.get("image_size")),
            "metric_file": mj.name,
            "image_auroc": d.get("image_auroc"),
            "pixel_auroc": d.get("pixel_auroc"),
            "aupro": d.get("aupro"),
            "image_precision": d.get("image_precision"),
            "image_recall": d.get("image_recall"),
            "image_f1": d.get("image_f1"),
            "accuracy": d.get("accuracy"),
            "confusion_matrix": d.get("confusion_matrix"),
            "screw_auroc": screw.get("image_auroc"),
            "screw_recall": screw.get("recall"),
            "bottle_auroc": bottle.get("image_auroc"),
            "thr_image": d.get("thresholds_image"),
        })

    if not rows:
        print("没有可聚合的版本。", file=sys.stderr)
        return 1

    headers = ["版本", "seed", "尺寸"] + [label for _, label in METRIC_COLS] + \
              ["混淆[[TN,FP],[FN,TP]]", "screw AUROC", "screw Recall"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for r in rows:
        line = [r["version"], str(r["sample_seed"]), str(r["image_size"])]
        for key, _ in METRIC_COLS:
            v = r.get(key)
            line.append(f"{v:.4f}" if isinstance(v, (int, float)) else "-")
        cm = r.get("confusion_matrix")
        line.append(json.dumps(cm) if cm else "-")
        line.append(f"{r['screw_auroc']:.4f}" if r.get("screw_auroc") is not None else "-")
        line.append(f"{r['screw_recall']:.4f}" if r.get("screw_recall") is not None else "-")
        print("| " + " | ".join(line) + " |")

    # 仅对同尺寸的多种子组做 mean±std（样本标准差 ddof=1）。
    print("\n## 数值列 mean±std（按相同 image_size 分组，n=版本数）")
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["image_size"], []).append(r)
    summary = {}
    for size, grp in groups.items():
        if len(grp) < 2:
            continue
        print(f"\nimage_size={size}，n={len(grp)}")
        print("| 指标 | mean | std(ddof=1) | min | max |")
        print("|---|---:|---:|---:|---:|")
        summary[str(size)] = {}
        for key, label in METRIC_COLS + [("screw_auroc", "screw AUROC"),
                                         ("screw_recall", "screw Recall")]:
            vals = [g[key] for g in grp if isinstance(g.get(key), (int, float))]
            if len(vals) < 2:
                continue
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
            std = var ** 0.5
            summary[str(size)][key] = {"mean": mean, "std": std,
                                       "min": min(vals), "max": max(vals), "n": len(vals)}
            print(f"| {label} | {mean:.4f} | {std:.4f} | {min(vals):.4f} | {max(vals):.4f} |")
        # 阈值波动
        print("\n图像阈值（bottle / screw）各版本：")
        for g in grp:
            ti = g.get("thr_image") or {}
            print(f"- {g['version']}: bottle={ti.get('bottle')}, screw={ti.get('screw')}")

    payload = {"generated_at": datetime.now().isoformat(timespec="seconds"),
               "source": args.source, "rows": rows, "summary": summary}
    if args.out_json:
        out = Path(args.out_json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 已保存: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
