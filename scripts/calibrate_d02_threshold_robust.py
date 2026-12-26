"""D02 阈值稳健校准分析（工单03-1 E3）。

两种模式：

1) 默认（无需 GPU / 不重新推理）：扫描 models/D02_MVTec 下各版本的
   thresholds.json 与 meta.json(val_summary)，量化每类正常 val 样本量、
   阈值-最大值间距、Wilks 样本量，并按分辨率聚合跨采样种子的阈值波动带。

       python scripts/calibrate_d02_threshold_robust.py

2) --rescore VERSION [VERSION ...]：加载指定模型，对固定 val.csv 重新计算
   每类图像异常分数（仅正常样本），保存原始分数并给出 q 分位 bootstrap 区间、
   最大值阈值与 bootstrap 保守上界。**不使用 test/Golden，不覆盖 thresholds.json，
   不更新 latest.json。**

       python scripts/calibrate_d02_threshold_robust.py \
           --rescore patchcore-d02-v0.1.0 patchcore-d02-v0.2.0-res256

输出：reports/metrics/D02_threshold_robust_<timestamp>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path  # noqa: E402
from src.common.paths import REPORTS_DIR, ensure_dir  # noqa: E402
from src.evaluation.d02_threshold_robust import (  # noqa: E402
    aggregate_threshold_bands, bootstrap_quantile_ci, calibration_warnings,
    expected_tail_count, quantile_threshold, robust_normal_threshold,
    wilks_min_sample_size)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def discover_versions(model_root: Path, only: list[str] | None) -> list[Path]:
    if only:
        dirs = [model_root / v for v in only]
        missing = [str(d) for d in dirs if not (d / "thresholds.json").exists()]
        if missing:
            raise FileNotFoundError(f"以下版本缺少 thresholds.json: {missing}")
        return dirs
    if not model_root.exists():
        return []
    return sorted(d for d in model_root.iterdir()
                  if d.is_dir() and (d / "thresholds.json").exists())


def build_static_report(cfg: dict, version_dirs: list[Path], q: float) -> tuple[list, list]:
    """从 thresholds.json + meta.json 提取每版本每类的正常校准信息。"""
    categories = cfg["dataset"]["categories"]
    rows: list[dict] = []
    band_records: list[dict] = []

    for vd in version_dirs:
        version = vd.name
        thr_doc = _load_json(vd / "thresholds.json")
        meta = _load_json(vd / "meta.json")
        img_thr = thr_doc.get("image", {}) or meta.get("thresholds", {}).get("image", {})
        val_summary = meta.get("val_summary", {}) or {}
        image_size = int(meta.get("image_size", cfg["dataset"]["image_size"]))
        sample_seed = meta.get("sample_seed")

        for cat in categories:
            thr = img_thr.get(cat)
            if thr is None:
                continue
            thr = float(thr)
            vs = val_summary.get(cat, {}) if isinstance(val_summary, dict) else {}
            n = vs.get("val_count")
            score_max = vs.get("image_score_max")
            score_median = vs.get("image_score_median")

            warnings: list[str] = []
            tail = None
            if n is not None and score_max is not None:
                n = int(n)
                score_max = float(score_max)
                tail = expected_tail_count(n, q)
                warnings = calibration_warnings(n, q, thr, score_max)
            else:
                warnings.append("meta.json 缺少 val_count/image_score_max，"
                                "无法做样本量与极值间距分析（可用 --rescore 重算）。")

            row = {
                "version": version,
                "category": cat,
                "image_size": image_size,
                "sample_seed": sample_seed,
                "val_count": n,
                "image_threshold": thr,
                "image_score_max": score_max,
                "image_score_median": score_median,
                "expected_tail_count": tail,
                "wilks_min_n_95_for_q": wilks_min_sample_size(q, 0.95),
                "warnings": warnings,
            }
            rows.append(row)
            band_records.append({
                "version": version,
                "category": cat,
                "image_size": image_size,
                "sample_seed": sample_seed,
                "threshold": thr,
            })

    bands = aggregate_threshold_bands(band_records)
    return rows, list(bands.values())


def rescore_versions(cfg: dict, versions: list[str], q: float,
                     n_boot: int, seed: int) -> dict:
    """加载模型对固定正常 val 重算图像分数并做 bootstrap（仅正常样本）。"""
    from PIL import Image

    from src.vision.d02_dataset import resolve_path
    from src.vision.patchcore_d02 import D02Predictor

    splits = resolve_project_path(cfg["dataset"]["splits_dir"])
    val_df = pd.read_csv(splits / "val.csv")
    val_df = val_df[~val_df.get("corrupt", False).fillna(False)]

    scores_dir = ensure_dir(REPORTS_DIR / "metrics" / "d02_val_scores")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out: dict[str, dict] = {}

    for version in versions:
        predictor = D02Predictor(model_version=version)
        image_size = int(getattr(predictor.core, "image_size",
                                cfg["dataset"]["image_size"]))
        per_cat: dict[str, list[float]] = {}
        for cat in cfg["dataset"]["categories"]:
            sub = val_df[val_df["category"] == cat]
            scores: list[float] = []
            for r in sub.itertuples(index=False):
                with Image.open(resolve_path(r.path)) as im:
                    _, score, _ = predictor.core.anomaly_map(im.convert("RGB"), cat)
                scores.append(float(score))
            per_cat[cat] = scores

            boot = bootstrap_quantile_ci(scores, q, n_boot=n_boot, seed=seed)
            robust_max = robust_normal_threshold(
                scores, method="max", quantile=q, n_boot=n_boot, seed=seed)
            robust_up = robust_normal_threshold(
                scores, method="bootstrap_upper", quantile=q,
                n_boot=n_boot, seed=seed)
            out.setdefault(version, {})[cat] = {
                "image_size": image_size,
                "n": len(scores),
                "scores": scores,
                "quantile_q": quantile_threshold(scores, q),
                "bootstrap": boot,
                "threshold_max": robust_max["threshold"],
                "threshold_bootstrap_upper": robust_up["threshold"],
                "warnings": robust_up["warnings"],
            }

        score_file = scores_dir / f"{version}_{ts}.json"
        score_file.write_text(
            json.dumps({"version": version, "created_at": ts,
                        "quantile": q, "scores": per_cat},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"[rescore] {version}: 原始 val 分数 -> {score_file}")

    return out


def print_markdown(rows: list[dict], bands: list[dict],
                   rescored: dict | None) -> None:
    print("\n## 各版本正常校准阈值（仅 val，未用 test）\n")
    print("| 分辨率 | 类别 | 版本 | seed | n | 阈值 | val最大 | 期望尾部 | 告警数 |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['image_size']} | {r['category']} | {r['version']} | "
              f"{r['sample_seed']} | {r['val_count']} | "
              f"{r['image_threshold']:.4f} | "
              f"{r['image_score_max'] if r['image_score_max'] is not None else float('nan'):.4f} | "
              f"{r['expected_tail_count'] if r['expected_tail_count'] is not None else '—'} | "
              f"{len(r['warnings'])} |")

    print("\n## 跨种子阈值波动带（按分辨率/类别）\n")
    print("| 分辨率 | 类别 | 版本数 | 均值 | 标准差 | min | max | 极差 | CV |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in bands:
        cv = "—" if b["cv"] is None else f"{b['cv']:.4f}"
        print(f"| {b['image_size']} | {b['category']} | {b['n_versions']} | "
              f"{b['mean']:.4f} | {b['std']:.4f} | {b['min']:.4f} | "
              f"{b['max']:.4f} | {b['range']:.4f} | {cv} |")

    if rescored:
        print("\n## Bootstrap 区间（--rescore）\n")
        print("| 版本 | 类别 | n | q点估计 | 95% CI | bootstrap上界 | 最大值 |")
        print("|---|---|---:|---:|---|---:|---:|")
        for v, cats in rescored.items():
            for cat, d in cats.items():
                ci = d["bootstrap"]
                print(f"| {v} | {cat} | {d['n']} | {ci['point']:.4f} | "
                      f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
                      f"{d['threshold_bootstrap_upper']:.4f} | "
                      f"{d['threshold_max']:.4f} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None,
                    help="只分析指定版本（默认扫描全部含 thresholds.json 的版本）")
    ap.add_argument("--rescore", nargs="*", default=None,
                    help="加载模型对 val 重算分数并 bootstrap 的版本")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    cfg = load_config("d02_mvtec.yaml")
    q = float(cfg["inference"]["image_threshold_quantile"])
    model_root = resolve_project_path(cfg["model"]["weights_dir"])

    version_dirs = discover_versions(model_root, args.models)
    rows, bands = build_static_report(cfg, version_dirs, q)

    rescored = None
    if args.rescore:
        rescored = rescore_versions(cfg, args.rescore, q, args.boot, args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ensure_dir(REPORTS_DIR / "metrics")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "quantile": q,
        "method_note": (
            "仅使用未进入记忆库的正常 val 分数；未使用 test/Golden 标签，"
            "未覆盖模型 thresholds.json，未更新 latest。bootstrap 上界/max 为"
            "保守正常阈值，不代表召回更优；按召回选阈值需独立异常验证集。"),
        "wilks_min_n_95_for_q": wilks_min_sample_size(q, 0.95),
        "versions": rows,
        "bands": bands,
        "rescored": rescored,
    }
    out_path = out_dir / f"D02_threshold_robust_{ts}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    latest = out_dir / "D02_threshold_robust_latest.json"
    latest.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    print_markdown(rows, bands, rescored)
    print(f"\nJSON: {out_path}")
    print(f"latest: {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
