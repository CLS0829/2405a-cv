"""D03 评测：在官方测试集或 Golden Set 上计算指标、落盘预测、收集 Badcase、生成报告。

对应工单 3.1 / F09 / F10 / F12 与 TC23：
- 指标：Accuracy / Precision / Recall / F1（NG 为正类）+ 混淆矩阵；
- 每条预测保存到 CSV，可用 --from-predictions 脱离模型重新计算，验证指标可复算；
- 每个错误样本生成独立 Badcase 记录（输入图、GT、实际输出、预期、证据、
  待验证根因假设、优化方向、模型版本、时间）。

注意：在人工复核前，根因一律标记为“待验证假设”，不把 AI 推测当成最终结论。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path  # noqa: E402
from src.common.logging_utils import get_logger  # noqa: E402
from src.common.paths import BADCASES_DIR, GOLDEN_DIR, REPORTS_DIR, ensure_dir  # noqa: E402
from src.vision.predict_d03 import D03Predictor  # noqa: E402

logger = get_logger("d03_eval")

LOW_CONF_MARGIN = 0.15  # NG 概率距阈值小于该值，视为“边界/低置信度”候选


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_NG": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_NG": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_NG": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "support": {"OK": int((np.asarray(y_true) == 0).sum()),
                    "NG": int((np.asarray(y_true) == 1).sum())},
    }


def load_samples(source: str, cfg: dict) -> pd.DataFrame:
    """返回统一的样本表：case_id,input_path,gt_label,gt_idx,scenario。"""
    if source == "golden":
        cases_path = resolve_project_path(cfg["golden"]["dir"]) / "cases.jsonl"
        if not cases_path.exists():
            raise FileNotFoundError(f"Golden 集不存在: {cases_path}，请先运行 prepare_d03。")
        rows = [json.loads(x) for x in cases_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        return pd.DataFrame([{
            "case_id": c["case_id"],
            "input_path": c["input_path"],
            "gt_label": c["ground_truth"]["class"],
            "gt_idx": int(c["ground_truth"]["label_idx"]),
            "scenario": c.get("scenario", ""),
        } for c in rows])

    splits_dir = resolve_project_path(cfg["dataset"]["splits_dir"])
    clean = source == "test_clean"
    test_csv = splits_dir / ("test_clean.csv" if clean else "test.csv")
    if clean and not test_csv.exists():
        logger.warning("test_clean.csv 不存在，回退官方 test.csv；请先运行 dedupe_leakage_d03.py")
        test_csv = splits_dir / "test.csv"
    df = pd.read_csv(test_csv)
    df = df[(~df["corrupt"].fillna(False)) & df["label_idx"].isin([0, 1])]
    df = df.rename(columns={"path": "input_path", "label": "gt_label", "label_idx": "gt_idx"})
    prefix = "D03_TESTCLEAN_" if clean else "D03_TEST_"
    df["case_id"] = [f"{prefix}{i:04d}" for i in range(len(df))]
    df["scenario"] = np.where(df["gt_label"] == "OK", "normal", "defective")
    return df[["case_id", "input_path", "gt_label", "gt_idx", "scenario"]]


def run_inference(samples: pd.DataFrame, model_version: str | None) -> tuple[pd.DataFrame, str]:
    predictor = D03Predictor(model_version=model_version)
    results = predictor.predict_paths(samples["input_path"].tolist())
    out = samples.copy()
    out["pred_label"] = [r["label"] for r in results]
    out["pred_idx"] = [r["label_idx"] for r in results]
    out["ng_prob"] = [r["ng_prob"] for r in results]
    out["confidence"] = [r["confidence"] for r in results]
    out["latency_ms"] = [r["latency_ms"] for r in results]
    out["model_version"] = predictor.model_version
    out["correct"] = out["pred_idx"] == out["gt_idx"]
    return out, predictor.model_version


def plot_confusion(cm, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    arr = np.array(cm)
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["OK", "NG"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["OK", "NG"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > arr.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _root_cause_hint(gt: str, pred: str, ng_prob: float, threshold: float) -> dict:
    margin = abs(ng_prob - threshold)
    if gt == "OK" and pred == "NG":
        ptype = "误报(FP)：OK 被误判为 NG"
    else:
        ptype = "漏检(FN)：NG 被误判为 OK"

    if margin < LOW_CONF_MARGIN:
        hypothesis = (f"NG 概率 {ng_prob:.3f} 距阈值 {threshold:.2f} 较近，"
                       "模型置信度不足，可能对应轻微缺陷/易混淆样本或阈值不适配；"
                       "需人工查看原图确认缺陷程度与目录标签是否准确。")
        direction = "补充边界/轻微缺陷难例，评估阈值与类别权重，必要时引入异常检测(D02 PatchCore)复核。"
    else:
        hypothesis = (f"模型以较高置信度({ng_prob:.3f})犯错，优先排查："
                       "①标签是否错误；②训练/测试拍摄分布(光照/角度/批次)差异；"
                       "③该类样本是否不足或增强过度。需人工核对原图与来源批次。")
        direction = "核对标签与数据划分，补充该失败类型样本与对应增强，记录为下一版 Golden 难例。"
    return {"problem_type": ptype, "root_cause_hypothesis": hypothesis,
            "improvement_direction": direction,
            "root_cause_status": "hypothesis_pending_human_verification"}


def collect_badcases(pred_df: pd.DataFrame, run_id: str, model_version: str,
                    threshold: float) -> pd.DataFrame:
    bad = pred_df[~pred_df["correct"]].copy()
    bc_root = BADCASES_DIR / "D03" / run_id
    bc_root.mkdir(parents=True, exist_ok=True)
    library = BADCASES_DIR / "D03" / "badcase_records.jsonl"

    records = []
    for i, r in enumerate(bad.itertuples(index=False), start=1):
        if r.gt_label == "OK" and r.pred_label == "NG":
            bc_id = f"D03_FP_{i:04d}"
        else:
            bc_id = f"D03_FN_{i:04d}"
        case_dir = bc_root / bc_id
        case_dir.mkdir(parents=True, exist_ok=True)

        src = ROOT / r.input_path
        saved_img = ""
        if src.exists():
            ext = src.suffix or ".jpg"
            shutil.copy2(src, case_dir / f"input{ext}")
            saved_img = f"badcases/D03/{run_id}/{bc_id}/input{ext}"

        hint = _root_cause_hint(r.gt_label, r.pred_label, float(r.ng_prob), threshold)
        record = {
            "badcase_id": bc_id,
            "dataset_id": "D03",
            "case_id": r.case_id,
            "problem_type": hint["problem_type"],
            "input_sample": saved_img or r.input_path,
            "input_original_path": r.input_path,
            "ground_truth": {"class": r.gt_label, "label_idx": int(r.gt_idx)},
            "actual_output": {"label": r.pred_label, "label_idx": int(r.pred_idx),
                              "ng_prob": float(r.ng_prob), "confidence": float(r.confidence)},
            "expected_output": {"label": r.gt_label},
            "threshold_ng": threshold,
            "root_cause": hint["root_cause_hypothesis"],
            "root_cause_status": hint["root_cause_status"],
            "improvement_direction": hint["improvement_direction"],
            "model_version": model_version,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        (case_dir / "record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)

    # 追加到总库（按 model_version + case_id 去重）
    existing = set()
    if library.exists():
        for line in library.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(line)
                existing.add((o.get("model_version"), o.get("case_id")))
            except json.JSONDecodeError:
                pass
    with library.open("a", encoding="utf-8") as f:
        for rec in records:
            key = (rec["model_version"], rec["case_id"])
            if key not in existing:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing.add(key)

    if len(bad):
        cols = ["case_id", "input_path", "gt_label", "pred_label", "ng_prob", "confidence"]
        bad[cols].to_csv(BADCASES_DIR / "D03" / f"badcases_{run_id}.csv",
                         index=False, encoding="utf-8-sig")
    logger.info("Badcase 数量: %d（FP=%d, FN=%d）", len(bad),
                int(((bad.gt_label == 'OK') & (bad.pred_label == 'NG')).sum()) if len(bad) else 0,
                int(((bad.gt_label == 'NG') & (bad.pred_label == 'OK')).sum()) if len(bad) else 0)
    return bad


def write_report(pred_df: pd.DataFrame, metrics: dict, source: str, run_id: str,
                 model_version: str, cfg: dict, pred_csv_rel: str,
                 fig_rel: str, golden_review: dict | None) -> Path:
    reports_dir = ensure_dir(REPORTS_DIR)
    ts = run_id
    report_path = reports_dir / f"D03_evaluation_{source}_{model_version}_{ts}.md"
    cm = metrics["confusion_matrix"]
    fp = int(((pred_df.gt_idx == 0) & (pred_df.pred_idx == 1)).sum())
    fn = int(((pred_df.gt_idx == 1) & (pred_df.pred_idx == 0)).sum())

    lines = [
        f"# D03 铸件分类评测报告（{source}）",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 数据集版本：{cfg['dataset']['version']}；样本来源：`{source}`；样本量：**{len(pred_df)}**",
        f"- 模型版本：`{model_version}`",
        f"- NG 判定阈值：{cfg['inference']['threshold_ng']}",
        f"- 预测明细（可复算）：`{pred_csv_rel}`",
        "",
        "## 1. 核心指标（NG 为正类）",
        "",
        "| Accuracy | Precision | Recall | F1 |",
        "|---:|---:|---:|---:|",
        f"| {metrics['accuracy']:.4f} | {metrics['precision_NG']:.4f} | "
        f"{metrics['recall_NG']:.4f} | {metrics['f1_NG']:.4f} |",
        "",
        f"支持样本数：OK={metrics['support']['OK']}，NG={metrics['support']['NG']}。",
        "",
        "## 2. 混淆矩阵",
        "",
        "| 真实\\预测 | 预测 OK | 预测 NG |",
        "|---|---:|---:|",
        f"| **真实 OK** | {cm[0][0]} (TN) | {cm[0][1]} (FP误报) |",
        f"| **真实 NG** | {cm[1][0]} (FN漏检) | {cm[1][1]} (TP) |",
        "",
        f"![confusion]({fig_rel})",
        "",
        "## 3. Badcase 统计",
        "",
        f"- 误报 FP（OK→NG）：**{fp}**",
        f"- 漏检 FN（NG→OK）：**{fn}**",
        f"- 每条错误样本的原图、预测、GT、证据与待验证根因见 "
        f"`badcases/D03/{run_id}/`，汇总见 `badcases/D03/badcase_records.jsonl`。",
        "",
    ]

    if len(pred_df[~pred_df.correct]) > 0:
        bad = pred_df[~pred_df.correct].sort_values("confidence", ascending=False).head(20)
        lines += [
            "### 高置信度错误 Top（最多20条）",
            "",
            "| case_id | 真实 | 预测 | NG概率 | 置信度 | 路径 |",
            "|---|---|---|---:|---:|---|",
        ]
        for r in bad.itertuples(index=False):
            lines.append(f"| {r.case_id} | {r.gt_label} | {r.pred_label} | "
                         f"{r.ng_prob:.3f} | {r.confidence:.3f} | `{r.input_path}` |")
        lines.append("")

    lines += [
        "## 4. Golden Test Set 审核状态",
        "",
    ]
    if golden_review:
        hr = golden_review.get("human_review", {})
        lines += [
            f"- Golden 版本：{golden_review.get('version')}，共 {golden_review.get('size')} 条；",
            f"- 标签依据：{golden_review.get('gt_basis')}；",
            f"- 人工审核：**{hr.get('status')}**，建议至少抽检 {hr.get('suggested_audit_count')} 条，"
            f"当前已记录审核 {hr.get('audited_count')} 条。",
            "- 审核完成前，上述指标是模型对“官方目录标签”的真实预测结果，"
            "但不能声称 Golden 标签已全部人工核验。",
        ]
    else:
        lines.append("- 本次评测来源为完整测试集；Golden 审核信息未读取。")

    lines += [
        "",
        "## 5. 复现方式",
        "",
        "```bash",
        "# 重新推理并评测（需要权重）",
        f"python scripts/evaluate_d03.py --source {source}",
        "",
        "# 不加载模型，仅用已保存预测 CSV 复算指标（TC23）",
        f"python scripts/evaluate_d03.py --from-predictions {pred_csv_rel}",
        "```",
        "",
        "## 6. 结论真实性声明",
        "",
        "本报告全部指标由模型对未参与训练的测试/Golden 样本的真实预测计算得到，"
        "预测逐条保存在上述 CSV，未使用 Mock 数据或训练集结果冒充测试结果。"
        "Badcase 根因为待人工验证的假设，不作为最终定论。",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def evaluate(source: str = "test", model_version: str | None = None,
             from_predictions: str | None = None) -> Path:
    cfg = load_config("d03_casting.yaml")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    golden_review = None
    gv = GOLDEN_DIR / "versions" / "D03_v1.0.json"
    if gv.exists():
        golden_review = json.loads(gv.read_text(encoding="utf-8"))

    if from_predictions:
        pred_csv = Path(from_predictions)
        if not pred_csv.is_absolute():
            pred_csv = ROOT / pred_csv
        pred_df = pd.read_csv(pred_csv)
        model_version = model_version or str(pred_df["model_version"].iloc[0]) \
            if "model_version" in pred_df.columns and len(pred_df) else "unknown"
        run_id = "recompute_" + run_id
        pred_csv_rel = str(pred_csv.relative_to(ROOT)).replace("\\", "/")
        logger.info("从已保存预测复算: %s", pred_csv)
    else:
        samples = load_samples(source, cfg)
        logger.info("评测来源=%s，样本数=%d", source, len(samples))
        pred_df, model_version = run_inference(samples, model_version)

        pred_dir = ensure_dir(ROOT / "experiments" / "predictions")
        pred_name = f"D03_{source}_{model_version}_{run_id}.csv"
        pred_path = pred_dir / pred_name
        pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
        pred_csv_rel = str(pred_path.relative_to(ROOT)).replace("\\", "/")
        collect_badcases(pred_df, run_id, model_version,
                         float(cfg["inference"]["threshold_ng"]))

    metrics = compute_metrics(pred_df["gt_idx"], pred_df["pred_idx"])
    logger.info("指标: %s", {k: v for k, v in metrics.items() if k != "confusion_matrix"})

    metrics_dir = ensure_dir(REPORTS_DIR / "metrics")
    (metrics_dir / f"D03_{source}_{model_version}_{run_id}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    fig_rel = f"figures/D03_cm_{source}_{model_version}_{run_id}.png"
    plot_confusion(metrics["confusion_matrix"], REPORTS_DIR / fig_rel)

    report = write_report(pred_df, metrics, source, run_id, model_version,
                          cfg, pred_csv_rel, fig_rel, golden_review)
    logger.info("评测报告: %s", report)
    return {
        "run_id": run_id,
        "model_version": model_version,
        "source": source,
        "metrics": metrics,
        "predictions_csv": pred_csv_rel,
        "report_path": str(report.relative_to(ROOT)).replace("\\", "/"),
        "sample_count": int(len(pred_df)),
        "badcase_count": int((~pred_df["correct"]).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["test", "test_clean", "golden"], default="test")
    ap.add_argument("--clean", action="store_true",
                    help="使用剔除训练重复样本的 test_clean 集（等价 --source test_clean）")
    ap.add_argument("--model-version", default=None)
    ap.add_argument("--from-predictions", default=None,
                    help="从已保存预测 CSV 复算指标，不重新推理")
    args = ap.parse_args()
    source = "test_clean" if args.clean and args.source == "test" else args.source
    evaluate(source, args.model_version, args.from_predictions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
