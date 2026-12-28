"""工单05-03 D03 模型迭代：固定测试集上的优化前后真实对比。

流程：
1) 固定集 = datasets/D03_Casting/splits/test_clean.csv（651，去泄漏），生成带指纹清单；
2) val_clean 上只做一次阈值校准（F1 最优），阈值不允许在 test 上选；
3) 同一批 test 样本对比 4 个组合：
   A 基线：单次前向 + 配置阈值
   B 仅阈值校准
   C 仅 TTA(水平翻转概率平均)
   D TTA + 校准阈值（优化后）
4) 逐条概率落 CSV，指标/延迟/版本写 reports/eval/wo05_optimization.json；
   错误样本落 wo05_badcases_after.csv 供 Badcase 工单导入。

用法：
  python scripts/eval/run_d03_iteration.py            # 真实推理(val+test)并汇总
  python scripts/eval/run_d03_iteration.py --from-csv # 用已保存概率离线重算
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path  # noqa: E402
from src.evaluation.d03_iteration import (  # noqa: E402
    FIXED_SET_ID, append_iteration_record, build_manifest,
    calibrate_threshold, compare_before_after, metrics_at, write_manifest,
)
from src.vision.predict_d03 import D03Predictor  # noqa: E402

EVAL_DIR = ROOT / "reports" / "eval"
PRED_DIR = ROOT / "experiments" / "predictions"
SPLITS = ROOT / "datasets" / "D03_Casting" / "splits"


def git_info() -> dict:
    git = r"D:\Git\cmd\git.exe"
    if not Path(git).exists():
        git = "git"
    def run(args):
        try:
            return subprocess.run([git, *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=15).stdout.strip()
        except Exception:
            return ""
    return {"commit": run(["rev-parse", "HEAD"]),
            "short": run(["rev-parse", "--short", "HEAD"]),
            "branch": run(["rev-parse", "--abbrev-ref", "HEAD"])}


def infer_split(predictor: D03Predictor, csv_path: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "corrupt" in df.columns:
        df = df[~df["corrupt"].fillna(False)]
    df = df[df["label_idx"].isin([0, 1])].reset_index(drop=True)

    rows = []
    t_all = time.time()
    for i, r in df.iterrows():
        img_path = ROOT / str(r["path"])
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            t0 = time.time()
            p_base = predictor._softmax_probs(rgb)
            lat_base = (time.time() - t0) * 1000
            t1 = time.time()
            p_flip = predictor._softmax_probs(ImageOps.mirror(rgb))
            lat_tta = (time.time() - t1) * 1000 + lat_base  # 两视图总耗时
        p_tta = (p_base + p_flip) / 2.0
        rows.append({
            "case_id": f"D03_FIXED_{i:04d}",
            "path": str(r["path"]).replace("\\", "/"),
            "gt_label": str(r["label"]),
            "gt_idx": int(r["label_idx"]),
            "ng_base": float(p_base[1]),
            "ng_tta": float(p_tta[1]),
            "lat_base_ms": round(lat_base, 2),
            "lat_tta_ms": round(lat_tta, 2),
        })
        if (i + 1) % 100 == 0:
            print(f"  {csv_path.name}: {i+1}/{len(df)}", flush=True)
    out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"  完成 {len(out)} 条，用时 {time.time()-t_all:.1f}s -> {out_csv.name}")
    return out


def evaluate_combo(test_df: pd.DataFrame, ng_col: str, threshold: float,
                   lat_col: str) -> dict:
    m = metrics_at(test_df["gt_idx"], test_df[ng_col], threshold)
    lat = test_df[lat_col]
    m["latency_ms_mean"] = round(float(lat.mean()), 2)
    m["latency_ms_p95"] = round(float(np.percentile(lat, 95)), 2)
    return m


def run(from_csv: bool) -> dict:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("d03_casting.yaml")
    config_threshold = float(cfg["inference"]["threshold_ng"])

    # 1) 固定清单（指纹）
    manifest_meta = write_manifest(SPLITS / "test_clean.csv",
                                  ROOT / "datasets" / "fixed_eval")
    fp = manifest_meta["fingerprint"]

    val_csv = SPLITS / "val_clean.csv"
    if not val_csv.exists():
        val_csv = SPLITS / "val.csv"
    test_probs_csv = PRED_DIR / "wo05_d03_test_probs.csv"
    val_probs_csv = PRED_DIR / "wo05_d03_val_probs.csv"

    if not from_csv:
        predictor = D03Predictor()
        model_version = predictor.model_version
        print(f"[1/3] 验证集推理（用于阈值校准）: {val_csv.name}")
        infer_split(predictor, val_csv, val_probs_csv)
        print("[2/3] 固定测试集推理（基线+TTA概率）")
        infer_split(predictor, SPLITS / "test_clean.csv", test_probs_csv)
    else:
        if not test_probs_csv.exists() or not val_probs_csv.exists():
            raise FileNotFoundError("缺少已保存概率 CSV，不能 --from-csv 离线重算")
        model_version = "resnet18-d03-v0.1.0"

    val_df = pd.read_csv(val_probs_csv)
    test_df = pd.read_csv(test_probs_csv)

    # 3) 阈值只在 val 上选（分别对 base / tta 概率校准）
    cal_base = calibrate_threshold(val_df["gt_idx"], val_df["ng_base"])
    cal_tta = calibrate_threshold(val_df["gt_idx"], val_df["ng_tta"])
    th_base_cal = cal_base["best_threshold"]
    th_tta_cal = cal_tta["best_threshold"]

    # 4) test 上四组合
    combos = {
        "A_baseline_cfg_threshold": evaluate_combo(
            test_df, "ng_base", config_threshold, "lat_base_ms"),
        "B_threshold_calibrated": evaluate_combo(
            test_df, "ng_base", th_base_cal, "lat_base_ms"),
        "C_tta_cfg_threshold": evaluate_combo(
            test_df, "ng_tta", config_threshold, "lat_tta_ms"),
        "D_tta_calibrated": evaluate_combo(
            test_df, "ng_tta", th_tta_cal, "lat_tta_ms"),
    }
    before = combos["A_baseline_cfg_threshold"]
    after = combos["D_tta_calibrated"]
    comparison = compare_before_after(before, after)

    # 5) 优化后仍错误样本（供 Badcase 导入）
    pred_d = (test_df["ng_tta"] >= th_tta_cal).astype(int)
    bad_mask = pred_d.values != test_df["gt_idx"].values
    bad = test_df[bad_mask].copy()
    bad["pred_idx_D"] = (bad["ng_tta"] >= th_tta_cal).astype(int).values
    bad_path = EVAL_DIR / "wo05_badcases_after.csv"
    bad.to_csv(bad_path, index=False, encoding="utf-8-sig")

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fixed_set": {"id": FIXED_SET_ID, "fingerprint": fp,
                      "total": manifest_meta["total"],
                      "OK": manifest_meta["OK"], "NG": manifest_meta["NG"],
                      "manifest": manifest_meta["manifest_json"]},
        "model_weight_version": model_version,
        "weight_changed": False,
        "optimization": "水平翻转TTA概率平均 + 验证集F1阈值校准（仅推理策略，未重新训练）",
        "thresholds": {
            "config": config_threshold,
            "val_calibrated_base": th_base_cal,
            "val_calibrated_tta": th_tta_cal,
            "val_selection_metric": cal_tta["selection_metric"],
            "val_best_tta": {k: cal_tta["best"][k] for k in
                             ("accuracy", "precision_NG", "recall_NG", "f1_NG", "FP", "FN")},
        },
        "combos_test": combos,
        "comparison_A_vs_D": comparison,
        "badcase_after_count": int(len(bad)),
        "badcase_csv": str(bad_path.relative_to(ROOT)).replace("\\", "/"),
        "test_probs_csv": str(test_probs_csv.relative_to(ROOT)).replace("\\", "/"),
        "val_probs_csv": str(val_probs_csv.relative_to(ROOT)).replace("\\", "/"),
        "git": git_info(),
        "note": "阈值仅由 val_clean 选出；test_clean 仅用于最终评估。指标为真实推理结果。",
    }
    out_json = EVAL_DIR / "wo05_optimization.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 版本追溯：关联权重/代码/固定测试集/指标/性能基准。
    batch_path = EVAL_DIR / "wo05_batch_benchmark.json"
    batch = json.loads(batch_path.read_text(encoding="utf-8")) if batch_path.exists() else None
    append_iteration_record(EVAL_DIR / "iteration_registry.jsonl", {
        "domain": "D03",
        "weight_version_before": model_version,
        "weight_version_after": model_version,
        "weight_changed": False,
        "strategy_before": "single-view + config threshold",
        "strategy_after": "TTA + val-calibrated threshold (+ optional batch inference)",
        "code_git": result["git"],
        "fixed_set": {"id": FIXED_SET_ID, "fingerprint": fp, "total": manifest_meta["total"]},
        "metrics_before": before,
        "metrics_after": after,
        "delta": comparison["delta"],
        "batch_benchmark": {
            "qps_before": batch["before_batch1"]["qps"],
            "qps_after": batch["after_batch64"]["qps"],
            "speedup_qps": batch["speedup_qps"],
            "prediction_agreement": batch["prediction_agreement"],
        } if batch else None,
        "report_json": str(out_json.relative_to(ROOT)).replace("\\", "/"),
    })
    print("\n===== 优化前后对比（同一固定测试集 n=%d）=====" % manifest_meta["total"])
    for name, m in combos.items():
        print(f"{name:32s} acc={m['accuracy']:.4f} P={m['precision_NG']:.4f} "
              f"R={m['recall_NG']:.4f} F1={m['f1_NG']:.4f} FP={m['FP']} FN={m['FN']} "
              f"lat={m['latency_ms_mean']}ms")
    print("delta:", json.dumps(comparison["delta"], ensure_ascii=False))
    print("结果:", out_json)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", action="store_true", help="不加载模型，用已保存概率重算")
    args = ap.parse_args()
    run(args.from_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
