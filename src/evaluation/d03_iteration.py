"""工单05 D03 模型迭代：固定测试集指纹、阈值校准、TTA 概率融合、前后对比。

设计原则（对应工单05-03）：
- 阈值/策略只能在验证集(val)上选择，最终效果在固定测试集(test_clean)上评估，
  不能直接在测试集上挑阈值再报同一测试集成绩（数据泄漏/换集制造提升）。
- 本模块只放纯算法与清单逻辑，不依赖 GPU/权重，便于 pytest 回归；
  真实推理由 scripts/eval/ 下脚本调用 D03Predictor 完成。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# 固定评测集版本：D03 官方 test 经 dedupe_leakage_d03 去重后的 test_clean。
FIXED_SET_ID = "D03_test_clean_v1"
LABEL_NG = 1
LABEL_OK = 0


def fingerprint_rows(rows: Sequence[Dict]) -> str:
    """对固定样本清单（路径+标签+md5）计算稳定指纹，作为测试集版本号。"""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: str(x.get("case_id") or x.get("path"))):
        line = "|".join([
            str(r.get("case_id", "")),
            str(r.get("path", "")),
            str(r.get("label_idx", "")),
            str(r.get("md5", "")),
        ])
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def build_manifest(clean_csv: Path) -> Tuple[List[Dict], str, Dict]:
    """从 test_clean.csv 生成固定清单行、指纹与统计。

    返回 (samples, fingerprint, stats)。只保留 label_idx∈{0,1} 且非损坏样本。
    """
    df = pd.read_csv(clean_csv)
    if "corrupt" in df.columns:
        df = df[~df["corrupt"].fillna(False)]
    df = df[df["label_idx"].isin([0, 1])].copy()
    df = df.reset_index(drop=True)
    samples: List[Dict] = []
    for i, r in df.iterrows():
        samples.append({
            "case_id": f"D03_FIXED_{i:04d}",
            "path": str(r["path"]).replace("\\", "/"),
            "label": str(r["label"]),
            "label_idx": int(r["label_idx"]),
            "md5": str(r.get("md5", "")),
            "source": "D03 casting public dataset, deduped test_clean",
        })
    fp = fingerprint_rows(samples)
    stats = {
        "total": len(samples),
        "OK": int((df["label_idx"] == 0).sum()),
        "NG": int((df["label_idx"] == 1).sum()),
        "source_csv": str(clean_csv).replace("\\", "/"),
    }
    return samples, fp, stats


def write_manifest(clean_csv: Path, out_dir: Path) -> Dict:
    """落盘固定测试集清单 JSON + CSV，返回 manifest 元信息。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, fp, stats = build_manifest(clean_csv)
    meta = {
        "fixed_set_id": FIXED_SET_ID,
        "fingerprint": fp,
        "label_basis": "官方目录标签 ok_front/def_front（未全部人工复核，如实标注）",
        "leakage_control": "由 dedupe_leakage_d03.py 剔除与训练集重复样本",
        **stats,
    }
    payload = {"meta": meta, "samples": samples}
    json_path = out_dir / f"{FIXED_SET_ID}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(samples).to_csv(out_dir / f"{FIXED_SET_ID}.csv",
                                index=False, encoding="utf-8-sig")
    meta["manifest_json"] = str(json_path).replace("\\", "/")
    return meta


def average_probabilities(prob_list: Sequence[Sequence[float]]) -> List[float]:
    """TTA：对多次增强视图的 softmax 概率做算术平均。"""
    arr = np.asarray(prob_list, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("prob_list 必须是非空的二维概率数组")
    mean = arr.mean(axis=0)
    s = mean.sum()
    if s <= 0:
        raise ValueError("概率和为 0，无法归一化")
    return (mean / s).tolist()


def predict_with_threshold(ng_probs: Sequence[float], threshold: float) -> np.ndarray:
    return (np.asarray(ng_probs, dtype=np.float64) >= threshold).astype(int)


def metrics_at(y_true: Sequence[int], ng_probs: Sequence[float],
               threshold: float) -> Dict:
    """计算给定阈值下的二分类指标（NG 为正类）。"""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score)
    y = np.asarray(y_true, dtype=int)
    pred = predict_with_threshold(ng_probs, threshold)
    cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_NG": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_NG": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_NG": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "TN": int(tn),
        "confusion_matrix": cm,
        "support": {"OK": int((y == 0).sum()), "NG": int((y == 1).sum())},
    }


def calibrate_threshold(y_true: Sequence[int], ng_probs: Sequence[float],
                        min_recall: float = 0.0,
                        grid: Optional[Iterable[float]] = None) -> Dict:
    """只允许在验证集上调用：扫描阈值，选 F1 最高（可加 NG 召回下限约束）。

    返回 {best_threshold, best, candidates}。若没有阈值满足召回下限，
    退化为 F1 最优并把 constraint_satisfied=False，由调用方如实记录。
    """
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.01), 4)
    candidates = [metrics_at(y_true, ng_probs, float(t)) for t in grid]
    feasible = [m for m in candidates if m["recall_NG"] + 1e-9 >= min_recall]
    pool = feasible if feasible else candidates
    best = max(pool, key=lambda m: (m["f1_NG"], m["recall_NG"], -m["threshold"]))
    return {
        "best_threshold": best["threshold"],
        "constraint": {"min_recall_NG": min_recall,
                       "satisfied": bool(feasible)},
        "best": best,
        "selection_metric": "f1_NG" + (f" under recall>={min_recall}" if min_recall else ""),
        "candidates": candidates,
    }


def compare_before_after(before: Dict, after: Dict) -> Dict:
    """生成优化前后差值表（变化情况由真实测试值计算，不做美化）。"""
    keys = ["accuracy", "precision_NG", "recall_NG", "f1_NG", "FP", "FN"]
    delta = {}
    for k in keys:
        if k in before and k in after:
            b, a = before[k], after[k]
            delta[k] = round(a - b, 6) if isinstance(b, float) else int(a - b)
    latency_b = before.get("latency_ms_mean")
    latency_a = after.get("latency_ms_mean")
    if latency_b is not None and latency_a is not None:
        delta["latency_ms_mean"] = round(latency_a - latency_b, 3)
    return {"before": before, "after": after, "delta": delta}


def append_iteration_record(registry_path: Path, record: Dict) -> Path:
    """把一次优化迭代（模型/代码/测试集/指标版本关联）追加为 JSONL。

    只追加不改写历史，满足工单05-03-04 版本追溯；返回文件路径。
    """
    import json
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"iteration_id": record.get("iteration_id")
              or datetime_now_id(), **record}
    with registry_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return registry_path


def datetime_now_id() -> str:
    from datetime import datetime
    return "iter_" + datetime.now().strftime("%Y%m%d_%H%M%S")


def load_iterations(registry_path: Path) -> List[Dict]:
    import json
    p = Path(registry_path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
