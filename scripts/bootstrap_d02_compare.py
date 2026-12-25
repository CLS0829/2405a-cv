"""D02 两版模型配对统计对比（工单03-1 E1 显著性分析）。

为什么需要它：
- 单次 test/Golden 上的 AUROC、Recall 是抽样估计，直接比大小无法判断差异是否来自抽样波动。
- 本脚本对“同一批样本”做配对 bootstrap（两个模型共用重采样索引），给出指标差值的 95% 百分位区间。
- 对固定阈值下的异常检出对错，使用 McNemar 精确检验：只关注两模型结论不一致的样本，
  “漏检->检出”的数量 b 与“检出->漏检”的数量 c 是否显著不对称。

注意（诚实边界）：
- 阈值固定为各模型在正常 val 上校准的结果，bootstrap 只重采样评测集，
  不包含训练随机性与 val 阈值校准的波动；训练侧稳定性需多种子实验另行评估。
- 仅使用留存预测 CSV 中的真实分数与 pred 列，不重新推理、不修改任何模型。

用法：
  python scripts/bootstrap_d02_compare.py \
      --source test --tag test \
      --baseline experiments/predictions/D02_test_patchcore-d02-v0.1.0_20261225_133811.csv \
      --candidate experiments/predictions/D02_test_patchcore-d02-v0.2.0-res256_20261225_143522.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "reports" / "metrics"

METRIC_KEYS = ["image_auroc", "recall", "f1", "accuracy"]


def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def metrics_pack(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "image_auroc": _safe_auroc(y, score),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def bootstrap_paired(df: pd.DataFrame, b: int, seed: int) -> dict:
    """对同一批样本配对重采样，返回点估计、各自 CI 与候选-基线差值 CI。"""
    y = df["gt"].to_numpy(int)
    sb = df["score_base"].to_numpy(float)
    sc = df["score_cand"].to_numpy(float)
    pb = df["pred_base"].to_numpy(int)
    pc = df["pred_cand"].to_numpy(int)
    n = len(df)

    base_point = metrics_pack(y, sb, pb)
    cand_point = metrics_pack(y, sc, pc)

    diffs = {k: [] for k in METRIC_KEYS}
    base_boot = {k: [] for k in METRIC_KEYS}
    cand_boot = {k: [] for k in METRIC_KEYS}
    rng = np.random.default_rng(seed)

    for _ in range(b):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        mb = metrics_pack(y[idx], sb[idx], pb[idx])
        mc = metrics_pack(y[idx], sc[idx], pc[idx])
        for k in METRIC_KEYS:
            if np.isnan(mb[k]) or np.isnan(mc[k]):
                continue
            base_boot[k].append(mb[k])
            cand_boot[k].append(mc[k])
            diffs[k].append(mc[k] - mb[k])

    def ci(arr):
        a = np.asarray(arr, dtype=float)
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    out = {}
    for k in METRIC_KEYS:
        out[k] = {
            "baseline": base_point[k],
            "candidate": cand_point[k],
            "delta": cand_point[k] - base_point[k],
            "delta_ci95": ci(diffs[k]),
            "baseline_ci95": ci(base_boot[k]),
            "candidate_ci95": ci(cand_boot[k]),
            "delta_ci_excludes_zero": bool(
                np.isfinite(ci(diffs[k])[0])
                and (ci(diffs[k])[0] > 0 or ci(diffs[k])[1] < 0)
            ),
        }
    return out


def mcnemar_on_positives(df: pd.DataFrame) -> dict:
    """只在真实异常样本上比较两版阈值预测：b=漏检->检出，c=检出->漏检。"""
    pos = df[df["gt"] == 1]
    improved = int(((pos.pred_base == 0) & (pos.pred_cand == 1)).sum())
    regressed = int(((pos.pred_base == 1) & (pos.pred_cand == 0)).sum())
    discordant = improved + regressed
    if discordant > 0:
        # 双侧精确二项检验：在“结论不一致”的样本中，改善与退化是否等概率。
        p = float(binomtest(improved, discordant, 0.5, alternative="two-sided").pvalue)
    else:
        p = 1.0
    return {
        "positive_samples": int(len(pos)),
        "baseline_detected": int((pos.pred_base == 1).sum()),
        "candidate_detected": int((pos.pred_cand == 1).sum()),
        "miss_to_hit_b": improved,
        "hit_to_miss_c": regressed,
        "discordant": discordant,
        "mcnemar_exact_p": p,
        "significant_0.05": bool(p < 0.05),
    }


def load_aligned(base_csv: Path, cand_csv: Path) -> pd.DataFrame:
    b = pd.read_csv(base_csv)
    c = pd.read_csv(cand_csv)
    cols = ["case_id", "category", "gt_idx", "anomaly_score", "pred_idx"]
    b = b[cols].rename(
        columns={"gt_idx": "gt", "anomaly_score": "score_base", "pred_idx": "pred_base"}
    )
    c = c[["case_id", "gt_idx", "anomaly_score", "pred_idx"]].rename(
        columns={"gt_idx": "gt_c", "anomaly_score": "score_cand", "pred_idx": "pred_cand"}
    )
    df = b.merge(c, on="case_id", how="inner", validate="one_to_one")
    if len(df) != len(b) or len(df) != len(c):
        raise ValueError(
            f"case_id 未完全对齐: base={len(b)} cand={len(c)} merged={len(df)}"
        )
    if not (df["gt"] == df["gt_c"]).all():
        raise ValueError("同一 case_id 的 gt 标签不一致，禁止对比。")
    return df


def print_section(title: str, boot: dict, mc: dict | None):
    print(f"\n### {title}")
    print("| 指标 | 基线 | 候选 | 差值 | 差值95%CI | CI不含0 |")
    print("|---|---:|---:|---:|---|:---:|")
    for k in METRIC_KEYS:
        r = boot[k]
        lo, hi = r["delta_ci95"]
        flag = "是" if r["delta_ci_excludes_zero"] else "否"
        print(
            f"| {k} | {r['baseline']:.4f} | {r['candidate']:.4f} | "
            f"{r['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {flag} |"
        )
    if mc is not None:
        print(
            f"\nMcNemar（仅真实异常 n={mc['positive_samples']}）："
            f"漏检→检出 b={mc['miss_to_hit_b']}，检出→漏检 c={mc['hit_to_miss_c']}，"
            f"双侧精确 p={mc['mcnemar_exact_p']:.4g}"
            + ("（p<0.05，不对称变化显著）" if mc["significant_0.05"] else "（p≥0.05，尚不能认为显著）")
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--source", default="test", help="test / golden，用于输出命名")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    base_csv = (ROOT / args.baseline).resolve() if not Path(args.baseline).is_absolute() else Path(args.baseline)
    cand_csv = (ROOT / args.candidate).resolve() if not Path(args.candidate).is_absolute() else Path(args.candidate)

    df = load_aligned(base_csv, cand_csv)
    result = {
        "source": args.source,
        "B": args.B,
        "seed": args.seed,
        "baseline_csv": str(base_csv.relative_to(ROOT)),
        "candidate_csv": str(cand_csv.relative_to(ROOT)),
        "n": int(len(df)),
        "note": "配对bootstrap仅重采样评测集；阈值固定自val，未含训练/阈值校准随机性。",
        "overall": bootstrap_paired(df, args.B, args.seed),
        "mcnemar_overall": mcnemar_on_positives(df),
    }
    print_section(f"整体（n={len(df)}，source={args.source}）", result["overall"], result["mcnemar_overall"])

    screw = df[df["category"] == "screw"]
    if len(screw) > 0:
        result["screw"] = {
            "n": int(len(screw)),
            "bootstrap": bootstrap_paired(screw, args.B, args.seed + 1),
            "mcnemar_positive": mcnemar_on_positives(screw),
        }
        print_section(
            f"screw 子集（n={len(screw)}）",
            result["screw"]["bootstrap"],
            result["screw"]["mcnemar_positive"],
        )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = METRICS_DIR / f"D02_bootstrap_{args.source}_v0.1_vs_v0.2res256_{ts}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON 已保存: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
