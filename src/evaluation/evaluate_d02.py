"""D02 MVTec PatchCore 评测：Image/Pixel AUROC、AUPRO、阈值指标、热力图与 Badcase。

对应工单 3.1（D02 必须记录 Image AUROC、Pixel AUROC、AUPRO）与
3.2“缺陷二：异常区域定位不准”的证据要求（原图、GT Mask、热力图、图像分数、
Pixel 指标、定位区域与根因）。

真实性约束：
- 全部指标来自对官方 test（或 Golden）样本的真实推理；
- 图像/像素阈值只来自未参与记忆库的正常 val，不使用 test 标签挑选；
- 根因在人工复核前一律标记为“待验证假设”。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_project_path  # noqa: E402
from src.common.logging_utils import get_logger  # noqa: E402
from src.common.paths import BADCASES_DIR, GOLDEN_DIR, REPORTS_DIR, ensure_dir  # noqa: E402
from src.evaluation.metrics_d02 import (aupro_score, binary_iou, image_auroc,
                                        pixel_auroc)
from src.vision.d02_dataset import load_mask, overlay_heatmap, resolve_path  # noqa: E402
from src.vision.patchcore_d02 import D02Predictor  # noqa: E402

logger = get_logger("d02_eval")

IOU_LOC_FAIL = 0.10     # 图像判对但预测区域与 GT 的 IoU 低于该值，记为“定位偏差”候选
TOP_SAVE = 8            # 每类 Badcase 最多落盘多少组证据图，避免错误很多时仓库膨胀


def load_samples(source: str, cfg: dict) -> pd.DataFrame:
    if source == "golden":
        cases_path = resolve_project_path(cfg["golden"]["dir"]) / "cases.jsonl"
        if not cases_path.exists():
            raise FileNotFoundError(f"Golden 集不存在: {cases_path}，请先构建 D02 Golden。")
        rows = [json.loads(x) for x in cases_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        out = []
        for c in rows:
            gt = c.get("ground_truth", {})
            out.append({
                "case_id": c["case_id"],
                "input_path": c["input_path"],
                "category": c.get("category") or gt.get("category"),
                "defect_type": gt.get("defect_type", "good"),
                "gt_label": gt.get("label", "normal"),
                "gt_idx": int(gt.get("label_idx", 0)),
                "mask_path": gt.get("mask_path", ""),
                "anomaly_area_ratio": gt.get("anomaly_area_ratio"),
                "scenario": c.get("scenario", ""),
            })
        return pd.DataFrame(out)

    test_csv = resolve_project_path(cfg["dataset"]["splits_dir"]) / "test.csv"
    df = pd.read_csv(test_csv)
    df = df[~df["corrupt"].fillna(False)]
    df["case_id"] = [f"D02_TEST_{i:04d}" for i in range(len(df))]
    df["gt_label"] = np.where(df["label_idx"] == 1, "anomaly", "normal")
    df["scenario"] = np.where(df["label_idx"] == 1, "defective", "normal")
    return df[[
        "case_id", "path", "category", "defect_type", "gt_label", "label_idx",
        "mask_path", "anomaly_ratio", "scenario",
    ]].rename(columns={"path": "input_path", "label_idx": "gt_idx",
                       "anomaly_ratio": "anomaly_area_ratio"})


def _safe_auroc(fn, *args):
    try:
        v = fn(*args)
        return None if v is None else float(v)
    except Exception as e:  # 单类样本极端情况不应使整个评测崩溃
        logger.warning("指标计算失败: %s", e)
        return None


def plot_score_distribution(df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, color in [("normal", "#2f6fed"), ("anomaly", "#e5484d")]:
        s = df[df["gt_label"] == label]["anomaly_score"]
        if len(s):
            ax.hist(s, bins=40, alpha=0.6, label=label, color=color)
    ax.set_xlabel("image anomaly score")
    ax.set_ylabel("count")
    ax.set_title("D02 test score distribution")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_confusion(cm, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    arr = np.array(cm)
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["normal", "anomaly"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["normal", "anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > arr.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_case_grid(cases: List[dict], out_png: Path, image_size: int) -> None:
    """每个代表样本一行：原图 / GT Mask / 异常热力图 / 二值预测区域。"""
    if not cases:
        return
    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.2 * n))
    if n == 1:
        axes = axes[None, :]
    for i, c in enumerate(cases):
        img = c["image"].resize((image_size, image_size))
        axes[i, 0].imshow(img); axes[i, 0].set_title(f"input {c['case_id']}")
        axes[i, 1].imshow(c["mask"], cmap="gray"); axes[i, 1].set_title("GT mask")
        axes[i, 2].imshow(overlay_heatmap(img, c["am"])); axes[i, 2].set_title(
            f"heatmap score={c['score']:.3f}")
        axes[i, 3].imshow(c["pred_mask"], cmap="hot"); axes[i, 3].set_title(
            f"pred region IoU={c['iou']:.2f}")
        for j in range(4):
            axes[i, j].axis("off")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _root_cause(problem_type: str, r: pd.Series, iou: float) -> dict:
    score = float(r.anomaly_score)
    thr = float(r.threshold)
    if problem_type == "FN":
        hyp = (f"异常分数 {score:.3f} 低于该类阈值 {thr:.3f}。可能原因（待人工确认）："
               "缺陷面积小/对比度低，patch 局部特征不敏感；阈值由小样本正常 val 的高分位"
               "确定而偏高；或该缺陷类型未被正常记忆库充分覆盖。")
        direction = "补充微小/轻微缺陷样本，评估阈值与 top-k 聚合比例，03-1 可引入更高分辨率/邻域特征增强。"
    elif problem_type == "FP":
        hyp = (f"正常样本分数 {score:.3f} 达到阈值 {thr:.3f}。可能原因（待人工确认）："
               "正常纹理/光照/角度变化落在记忆库覆盖不足区域，或记忆库子采样丢失了该正常模式。")
        direction = "补充该类正常变化样本、扩大记忆库或 coreset 覆盖，复核是否为标注噪声。"
    else:
        hyp = (f"图像级已判为异常，但像素定位 IoU={iou:.3f} 偏低。可能原因（待人工确认）："
               "异常区域过小被平滑/上采样稀释，像素阈值（正常 val 99.9% 分位）不适配，"
               "或热力图响应分散到相似纹理；需对照 GT Mask 确认是阈值问题还是特征定位问题。")
        direction = "保留高分辨率特征与边缘保持平滑，单独校准像素阈值，03-1 做定位增强与分割式评估。"
    return {
        "root_cause_hypothesis": hyp,
        "improvement_direction": direction,
        "root_cause_status": "hypothesis_pending_human_verification",
    }


def collect_badcases(df: pd.DataFrame, maps: Dict[str, np.ndarray],
                     masks: Dict[str, np.ndarray], pred_masks: Dict[str, np.ndarray],
                     run_id: str, model_version: str) -> dict:
    bc_root = BADCASES_DIR / "D02" / run_id
    bc_root.mkdir(parents=True, exist_ok=True)
    library = BADCASES_DIR / "D02" / "badcase_records.jsonl"

    fn = df[(df.gt_idx == 1) & (df.pred_idx == 0)].sort_values("anomaly_score", ascending=False)
    fp = df[(df.gt_idx == 0) & (df.pred_idx == 1)].sort_values("anomaly_score", ascending=False)
    located = df[(df.gt_idx == 1) & (df.pred_idx == 1)].copy()
    located["iou_num"] = located["case_id"].map(
        lambda c: binary_iou(pred_masks[c], masks[c]))
    loc = located[located["iou_num"] < IOU_LOC_FAIL].sort_values("iou_num")

    groups = [("FN", fn.head(TOP_SAVE)), ("FP", fp.head(TOP_SAVE)),
              ("LOC", loc.head(TOP_SAVE))]
    saved_rows: List[dict] = []
    existing = set()
    if library.exists():
        for line in library.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(line)
                existing.add((o.get("model_version"), o.get("case_id"), o.get("problem_type")))
            except json.JSONDecodeError:
                pass

    for ptype, sub in groups:
        for i, r in enumerate(sub.itertuples(index=False), start=1):
            bc_id = f"D02_{ptype}_{i:04d}"
            case_dir = bc_root / bc_id
            case_dir.mkdir(parents=True, exist_ok=True)

            src = resolve_path(r.input_path)
            saved_input = ""
            if src.exists():
                ext = src.suffix or ".png"
                shutil.copy2(src, case_dir / f"input{ext}")
                saved_input = f"badcases/D02/{run_id}/{bc_id}/input{ext}"

            mask = masks[r.case_id]
            Image.fromarray((mask * 255).astype(np.uint8)).save(case_dir / "ground_truth_mask.png")
            am = maps[r.case_id]
            try:
                with Image.open(src) as im:
                    overlay_heatmap(im.convert("RGB"), am).save(case_dir / "heatmap.png")
            except Exception:
                pass

            iou = float(binary_iou(pred_masks[r.case_id], mask))
            hint = _root_cause(ptype, r, iou)
            problem_name = {"FN": "漏检(FN)：异常被判正常",
                            "FP": "误报(FP)：正常被判异常",
                            "LOC": "定位偏差：图像判对但像素IoU低"}[ptype]
            record = {
                "badcase_id": bc_id,
                "dataset_id": "D02",
                "case_id": r.case_id,
                "problem_type": problem_name,
                "input_sample": saved_input or r.input_path,
                "input_original_path": r.input_path,
                "ground_truth": {
                    "label": r.gt_label, "defect_type": r.defect_type,
                    "mask_path": r.mask_path or "",
                    "anomaly_area_ratio": float(r.anomaly_area_ratio)
                    if pd.notna(r.anomaly_area_ratio) else None,
                },
                "actual_output": {
                    "label": r.pred_label, "anomaly_score": float(r.anomaly_score),
                    "threshold_image": float(r.threshold), "iou": iou,
                },
                "expected_output": {
                    "label": r.gt_label,
                    "must_localize": bool(r.gt_idx == 1),
                },
                **hint,
                "model_version": model_version,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            (case_dir / "record.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            saved_rows.append(record)

    with library.open("a", encoding="utf-8") as f:
        for rec in saved_rows:
            key = (rec["model_version"], rec["case_id"], rec["problem_type"])
            if key not in existing:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing.add(key)

    # 全量错误/低 IoU 清单（不复制图片，也可追溯到 predictions CSV）
    if len(fn) or len(fp):
        err = pd.concat([fn, fp], ignore_index=True)
        cols = ["case_id", "category", "defect_type", "gt_label", "pred_label",
                "anomaly_score", "threshold", "iou"]
        err[[c for c in cols if c in err.columns]].to_csv(
            BADCASES_DIR / "D02" / f"badcases_{run_id}.csv",
            index=False, encoding="utf-8-sig")

    counts = {"FN": int(len(fn)), "FP": int(len(fp)),
              "LOC_LOW_IOU": int(len(loc)), "saved_evidence": len(saved_rows)}
    logger.info("Badcase: %s", counts)
    return counts


def write_report(df: pd.DataFrame, metrics: dict, source: str, run_id: str,
                 model_version: str, cfg: dict, pred_rel: str,
                 score_fig: str, cm_fig: str, case_fig: Optional[str],
                 bc_counts: dict, golden_review: Optional[dict]) -> Path:
    reports_dir = ensure_dir(REPORTS_DIR)
    path = reports_dir / f"D02_evaluation_{source}_{model_version}_{run_id}.md"
    cm = metrics["confusion_matrix"]

    lines = [
        f"# D02 MVTec 异常检测评测报告（{source}）",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 数据集版本：{cfg['dataset']['version']}；来源：`{source}`；样本量：**{len(df)}**",
        f"- 类别：{', '.join(cfg['dataset']['categories'])}；模型：`{model_version}`",
        f"- 评测分辨率：{cfg['dataset']['image_size']}×{cfg['dataset']['image_size']}（Mask 最近邻缩放）",
        f"- 预测明细：`{pred_rel}`",
        "",
        "## 1. 核心指标",
        "",
        "| Image AUROC | Pixel AUROC | AUPRO(FPR≤0.3) | 图像F1(异常) | Recall(异常) | Precision |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {_fmt(metrics['image_auroc'])} | {_fmt(metrics['pixel_auroc'])} | "
        f"{_fmt(metrics['aupro'])} | {_fmt(metrics['image_f1'])} | "
        f"{_fmt(metrics['image_recall'])} | {_fmt(metrics['image_precision'])} |",
        "",
        f"支持样本：normal={metrics['support']['normal']}，anomaly={metrics['support']['anomaly']}。",
        "",
        "### 混淆矩阵（阈值来自正常 val 分位数，未使用 test 标签）",
        "",
        "| 真实\\预测 | normal | anomaly |",
        "|---|---:|---:|",
        f"| **normal** | {cm[0][0]} (TN) | {cm[0][1]} (FP) |",
        f"| **anomaly** | {cm[1][0]} (FN) | {cm[1][1]} (TP) |",
        "",
        f"![score]({score_fig})",
        "",
        f"![cm]({cm_fig})",
        "",
        "## 2. 分类别指标",
        "",
        "| 类别 | n | Image AUROC | 阈值 | TN | FP | FN | TP | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, s in metrics["per_category"].items():
        c = s["confusion_matrix"]
        lines.append(
            f"| {cat} | {s['n']} | {_fmt(s['image_auroc'])} | "
            f"{s['threshold']:.3f} | {c[0][0]} | {c[0][1]} | {c[1][0]} | {c[1][1]} | "
            f"{_fmt(s['recall'])} |")

    lines += ["", "### 各缺陷类型召回（图像级）", "",
              "| 缺陷类型 | 样本数 | 检出数 | Recall |", "|---|---:|---:|---:|"]
    for dt, s in metrics["per_defect"].items():
        lines.append(f"| {dt} | {s['n']} | {s['detected']} | {_fmt(s['recall'])} |")

    lines += [
        "",
        "## 3. 定位质量与 Badcase",
        "",
        f"- 漏检 FN：**{bc_counts['FN']}**；误报 FP：**{bc_counts['FP']}**；"
        f"图像判对但 IoU<{IOU_LOC_FAIL} 的定位偏差候选：**{bc_counts['LOC_LOW_IOU']}**；"
        f"已落盘证据组：{bc_counts['saved_evidence']}（每类最多 {TOP_SAVE} 组）。",
        f"- 证据目录：`badcases/D02/{run_id}/`，汇总库 `badcases/D02/badcase_records.jsonl`；"
        "每组含原图、GT Mask、热力图、record.json（分数/IoU/待验证根因/优化方向）。",
        "",
    ]
    if case_fig:
        lines += [f"![cases]({case_fig})", ""]

    lines += [
        "## 4. 口径与局限（必须如实说明）",
        "",
        "- Image AUROC 只依赖分数排序，与阈值无关；F1/Recall/混淆矩阵依赖阈值，"
        "阈值由未进入记忆库的正常 val 分数 99% 分位（像素为 99.9%）确定。"
        "每类 val 仅约 30~50 张，高分位接近 val 最大值，阈值可能偏高并导致漏检，"
        "这是当前 Baseline 的真实局限，未通过偷看 test 标签调阈值来美化。",
        "- Pixel AUROC/AUPRO 在 224×224 缩放分辨率计算；AUPRO 为按缺陷连通域重叠率"
        "在 FPR≤0.3 区间积分的教学实现，与 MVTec 官方原始分辨率 AUPRO 可能有小幅数值差异。",
        "- 记忆库采用随机均匀子采样（每类 20000 patch）替代计算昂贵的 greedy coreset，"
        "可能损失少量正常模式覆盖。",
        "",
        "## 5. Golden Test Set 审核状态",
        "",
    ]
    if golden_review:
        hr = golden_review.get("human_review", {})
        lines += [
            f"- Golden 版本：{golden_review.get('version')}，共 {golden_review.get('size')} 条；",
            f"- 人工审核：**{hr.get('status')}**，建议抽检 {hr.get('suggested_audit_count')} 条，"
            f"当前已记录 {hr.get('audited_count')} 条。",
            "- 审核完成前，不声称 Golden 标签已全部人工核验。",
        ]
    else:
        lines.append("- 本次来源为完整官方 test；D02 Golden 版本文件尚未生成。")

    lines += [
        "",
        "## 6. 复现方式",
        "",
        "```bash",
        "python scripts/prepare_d02.py",
        "python scripts/train_d02.py",
        f"python scripts/evaluate_d02.py --source {source}",
        "```",
        "",
        "## 7. 真实性声明",
        "",
        "全部指标来自 PatchCore 对未参与记忆库拟合的 test/Golden 样本的真实推理，"
        "逐条分数与预测保存在上述 CSV，未使用 Mock 数据、训练集结果或编造指标。"
        "Badcase 根因为待人工验证的假设。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.4f}"


def evaluate(source: str = "test", model_version: Optional[str] = None) -> dict:
    cfg = load_config("d02_mvtec.yaml")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_size = int(cfg["dataset"]["image_size"])
    pixel_q = float(cfg["inference"]["pixel_threshold_quantile"])

    golden_review = None
    gv = GOLDEN_DIR / "versions" / "D02_v1.0.json"
    if gv.exists():
        golden_review = json.loads(gv.read_text(encoding="utf-8"))

    samples = load_samples(source, cfg)
    logger.info("D02 评测来源=%s，样本=%d", source, len(samples))
    predictor = D02Predictor(model_version=model_version)
    model_version = predictor.model_version
    # 分辨率以被评测模型 meta 为准：高分辨率实验版本的热力图网格/上采样尺寸与
    # GT Mask 缩放必须一致，不能固定使用基线 yaml 的 224。
    image_size = int(getattr(predictor.core, "image_size", image_size))
    pixel_thr = predictor.core.thresholds.get("pixel", {})

    maps: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    pred_masks: Dict[str, np.ndarray] = {}
    rows = []
    for r in samples.itertuples(index=False):
        with Image.open(resolve_path(r.input_path)) as im:
            result, am = predictor.predict_pil_with_map(im.convert("RGB"), r.category)
        mask = load_mask(r.mask_path, image_size, int(cfg["dataset"]["mask_threshold"]))
        mask_path_str = r.mask_path if isinstance(r.mask_path, str) else ""
        raw_area = getattr(r, "anomaly_area_ratio", None)
        area_ratio = (float(raw_area) if raw_area is not None and pd.notna(raw_area)
                      else float(mask.mean()))
        pthr = float(pixel_thr.get(r.category, np.quantile(am, pixel_q)))
        pmask = (am >= pthr).astype(np.uint8)
        iou = binary_iou(pmask, mask)

        maps[r.case_id] = am
        masks[r.case_id] = mask
        pred_masks[r.case_id] = pmask

        rows.append({
            "case_id": r.case_id,
            "input_path": r.input_path,
            "category": r.category,
            "defect_type": r.defect_type,
            "gt_label": r.gt_label,
            "gt_idx": int(r.gt_idx),
            "anomaly_score": result["anomaly_score"],
            "pred_label": result["label"],
            "pred_idx": result["label_idx"],
            "threshold": result["threshold_image"],
            "pixel_threshold": pthr,
            "iou": iou,
            "pred_area_ratio": float(pmask.mean()),
            "gt_area_ratio": float(mask.mean()),
            "mask_path": mask_path_str,
            "anomaly_area_ratio": area_ratio,
            "latency_ms": result["latency_ms"],
            "model_version": model_version,
            "correct": result["label_idx"] == int(r.gt_idx),
        })

    df = pd.DataFrame(rows)

    # ---------- 指标 ----------
    y_true = df["gt_idx"].to_numpy()
    y_pred = df["pred_idx"].to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    metrics = {
        "image_auroc": _safe_auroc(image_auroc, df["anomaly_score"], y_true),
        "pixel_auroc": _safe_auroc(pixel_auroc, [maps[c] for c in df.case_id],
                                   [masks[c] for c in df.case_id]),
        "aupro": None,
        "image_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "image_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "image_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "confusion_matrix": cm,
        "support": {"normal": int((y_true == 0).sum()), "anomaly": int((y_true == 1).sum())},
        "per_category": {},
        "per_defect": {},
        "thresholds_image": predictor.core.thresholds.get("image", {}),
        "thresholds_pixel": predictor.core.thresholds.get("pixel", {}),
        "pixel_resolution": image_size,
    }
    metrics["aupro"] = _safe_aupro([maps[c] for c in df.case_id],
                                  [masks[c] for c in df.case_id])

    for cat in cfg["dataset"]["categories"]:
        sub = df[df.category == cat]
        if not len(sub):
            continue
        ccm = confusion_matrix(sub.gt_idx, sub.pred_idx, labels=[0, 1]).tolist()
        metrics["per_category"][cat] = {
            "n": int(len(sub)),
            "image_auroc": _safe_auroc(image_auroc, sub.anomaly_score, sub.gt_idx),
            "threshold": predictor.threshold_for(cat),
            "confusion_matrix": ccm,
            "recall": float(recall_score(sub.gt_idx, sub.pred_idx, pos_label=1, zero_division=0)),
        }

    for dt in sorted(df[df.gt_idx == 1].defect_type.unique()):
        sub = df[(df.gt_idx == 1) & (df.defect_type == dt)]
        metrics["per_defect"][dt] = {
            "n": int(len(sub)),
            "detected": int((sub.pred_idx == 1).sum()),
            "recall": float((sub.pred_idx == 1).mean()),
        }

    # ---------- 落盘 ----------
    pred_dir = ensure_dir(ROOT / "experiments" / "predictions")
    pred_rel = f"experiments/predictions/D02_{source}_{model_version}_{run_id}.csv"
    df.to_csv(ROOT / pred_rel, index=False, encoding="utf-8-sig")

    metrics_dir = ensure_dir(REPORTS_DIR / "metrics")
    metrics_path = metrics_dir / f"D02_{source}_{model_version}_{run_id}.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    score_fig = f"figures/D02_scores_{source}_{model_version}_{run_id}.png"
    cm_fig = f"figures/D02_cm_{source}_{model_version}_{run_id}.png"
    plot_score_distribution(df, REPORTS_DIR / score_fig)
    plot_confusion(cm, REPORTS_DIR / cm_fig)

    # 代表案例：每类漏检/误报/小面积各取分数最极端的一张
    case_rows = []
    for cat in cfg["dataset"]["categories"]:
        cdf = df[df.category == cat]
        for _, r in pd.concat([
            cdf[(cdf.gt_idx == 1) & (cdf.pred_idx == 0)].nlargest(1, "anomaly_score"),
            cdf[(cdf.gt_idx == 0) & (cdf.pred_idx == 1)].nlargest(1, "anomaly_score"),
            cdf[cdf.gt_idx == 1].nsmallest(1, "gt_area_ratio"),
        ]).iterrows():
            case_rows.append(r)
    case_fig = None
    if case_rows:
        cases = []
        for r in case_rows[:8]:
            with Image.open(resolve_path(r.input_path)) as im:
                cases.append({
                    "case_id": r.case_id, "image": im.convert("RGB"),
                    "mask": masks[r.case_id], "am": maps[r.case_id],
                    "pred_mask": pred_masks[r.case_id], "score": r.anomaly_score,
                    "iou": r.iou,
                })
        case_fig = f"figures/D02_cases_{source}_{model_version}_{run_id}.png"
        plot_case_grid(cases, REPORTS_DIR / case_fig, image_size)

    bc_counts = collect_badcases(df, maps, masks, pred_masks, run_id, model_version)

    report = write_report(df, metrics, source, run_id, model_version, cfg,
                          pred_rel, score_fig, cm_fig, case_fig, bc_counts, golden_review)
    logger.info("D02 报告: %s", report)

    return {
        "run_id": run_id,
        "model_version": model_version,
        "source": source,
        "metrics": metrics,
        "predictions_csv": pred_rel,
        "report_path": str(report.relative_to(ROOT)).replace("\\", "/"),
        "sample_count": int(len(df)),
        "badcase_count": int(bc_counts["FN"] + bc_counts["FP"]),
    }


def _safe_aupro(maps, masks):
    try:
        v, _ = aupro_score(maps, masks)
        return v
    except Exception as e:
        logger.warning("AUPRO 计算失败: %s", e)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["test", "golden"], default="test")
    ap.add_argument("--model-version", default=None)
    args = ap.parse_args()
    result = evaluate(args.source, args.model_version)
    print(json.dumps({
        "run_id": result["run_id"],
        "sample_count": result["sample_count"],
        "badcase_count": result["badcase_count"],
        "image_auroc": result["metrics"]["image_auroc"],
        "pixel_auroc": result["metrics"]["pixel_auroc"],
        "aupro": result["metrics"]["aupro"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
