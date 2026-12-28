"""工单05-03 系统优化：D03 批量推理前后基准（同一固定测试集）。

优化前：逐张单样本前向（batch=1，含读图/预处理/前向）。
优化后：批量堆叠前向（batch=64），eval 模式下 BN 使用 running stats，
       单样本结果与 batch 大小无关，预测应与逐张完全一致（允许浮点误差）。

输出 reports/eval/wo05_batch_benchmark.json，不改动模型权重。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.vision.predict_d03 import D03Predictor  # noqa: E402

OUT = ROOT / "reports" / "eval" / "wo05_batch_benchmark.json"
CSV = ROOT / "datasets" / "D03_Casting" / "splits" / "test_clean.csv"


def load_items(n: int | None):
    df = pd.read_csv(CSV)
    if "corrupt" in df.columns:
        df = df[~df["corrupt"].fillna(False)]
    df = df[df["label_idx"].isin([0, 1])].reset_index(drop=True)
    if n:
        df = df.head(n)
    return [(ROOT / p, int(y)) for p, y in zip(df["path"], df["label_idx"])]


def run_batch(predictor: D03Predictor, items, batch_size: int):
    ys, preds, probs = [], [], []
    latencies = []
    use_cuda = predictor.device.type == "cuda"
    t_start = time.perf_counter()
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        imgs, labels = [], []
        t0 = time.perf_counter()
        for path, y in chunk:
            with Image.open(path) as im:
                imgs.append(predictor.transform(im.convert("RGB")))
            labels.append(y)
        x = torch.stack(imgs).to(predictor.device)
        with torch.no_grad():
            logits = predictor.model(x)
            if use_cuda:
                torch.cuda.synchronize()
            p = torch.softmax(logits, dim=1).cpu().numpy()
        dt = (time.perf_counter() - t0) * 1000
        latencies.append(dt / len(chunk))  # 摊到单张
        for j, y in enumerate(labels):
            ng = float(p[j][1])
            preds.append(1 if ng >= predictor.threshold else 0)
            probs.append(ng)
            ys.append(y)
    total_s = time.perf_counter() - t_start
    ys = np.array(ys); preds = np.array(preds)
    acc = float((ys == preds).mean())
    return {
        "batch_size": batch_size,
        "total_seconds": round(total_s, 3),
        "qps": round(len(items) / total_s, 2),
        "latency_ms_per_image_mean": round(float(np.mean(latencies)), 3),
        "latency_ms_per_image_p95": round(float(np.percentile(latencies, 95)), 3),
        "accuracy": acc,
        "pred_positive": int(preds.sum()),
    }, preds, probs


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None  # 可限样本数快速跑
    predictor = D03Predictor()
    items = load_items(n)
    print(f"样本 {len(items)} 张，设备 {predictor.device}，模型 {predictor.model_version}")

    # 预热
    run_batch(predictor, items[:16], 1)

    before, pred_b, prob_b = run_batch(predictor, items, 1)
    after, pred_a, prob_a = run_batch(predictor, items, 64)

    agreement = float((pred_b == pred_a).mean())
    prob_max_diff = float(np.max(np.abs(np.array(prob_b) - np.array(prob_a))))
    speedup = round(after["qps"] / max(before["qps"], 1e-9), 2)

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_version": predictor.model_version,
        "n": len(items),
        "before_batch1": before,
        "after_batch64": after,
        "speedup_qps": speedup,
        "prediction_agreement": agreement,
        "prob_max_abs_diff": prob_max_diff,
        "note": "同一固定 test_clean；eval 模式 BN 用 running stats，批量不改变单样本判定。",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
