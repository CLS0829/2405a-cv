"""D03 Grad-CAM 关注区域可视化（工单03-1 任务3 / V06）。

口径红线：D03 没有像素级缺陷 mask，本脚本输出的热力图只是“模型分类时关注哪里”
的可解释辅助，**不是真实缺陷分割结果**，不能用于计算分割 IoU 或宣称定位精度。

默认从最新一次 test_clean 预测 CSV 中抽取：
- 全部漏检 FN（NG->OK）；
- 少量高置信 TP / TN 作为对照；
生成“原图 | CAM@预测类 [| CAM@真实类]”拼图到 reports/figures/d03_gradcam/。

用法：
  python scripts/run_d03_gradcam.py
  python scripts/run_d03_gradcam.py --predictions-csv experiments/predictions/xxx.csv
  python scripts/run_d03_gradcam.py --model-version ablation_wide50
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.paths import REPORTS_DIR, ensure_dir  # noqa: E402
from src.vision.predict_d03 import D03Predictor  # noqa: E402
from src.vision.gradcam import cam_for_pil  # noqa: E402

LABEL = {0: "OK", 1: "NG"}


def find_latest_csv(version: str) -> Path | None:
    pred_dir = ROOT / "experiments" / "predictions"
    candidates = sorted(pred_dir.glob(f"D03_test_clean_{version}_*.csv"))
    return candidates[-1] if candidates else None


def select_cases(df: pd.DataFrame, each: int) -> list[dict]:
    """选出 FN 全部 + 高置信 TP/TN；FP 若有也全部保留。"""
    cases = []

    def add(sub: pd.DataFrame, kind: str, n: int | None = None,
            sort_col: str = "confidence", ascending: bool = False):
        if n is not None:
            sub = sub.sort_values(sort_col, ascending=ascending).head(n)
        for r in sub.itertuples(index=False):
            cases.append({"kind": kind, "row": r._asdict()})

    has_idx = "gt_idx" in df.columns and "pred_idx" in df.columns
    if has_idx:
        fn = df[(df.gt_idx == 1) & (df.pred_idx == 0)]
        fp = df[(df.gt_idx == 0) & (df.pred_idx == 1)]
        tp = df[(df.gt_idx == 1) & (df.pred_idx == 1)]
        tn = df[(df.gt_idx == 0) & (df.pred_idx == 0)]
    else:  # 兼容只有字符串标签的 CSV
        fn = df[(df.gt_label == "NG") & (df.pred_label == "OK")]
        fp = df[(df.gt_label == "OK") & (df.pred_label == "NG")]
        tp = df[(df.gt_label == "NG") & (df.pred_label == "NG")]
        tn = df[(df.gt_label == "OK") & (df.pred_label == "OK")]

    add(fn, "FN", None)          # 漏检通常很少，全部出图
    add(fp, "FP", None)         # 误报若有也全部出图
    add(tp, "TP", each)
    add(tn, "TN", each)
    return cases


def render_case(predictor: D03Predictor, row: dict, kind: str,
                out_path: Path) -> dict:
    img_path = ROOT / row["input_path"]
    with Image.open(img_path) as im:
        pil = im.convert("RGB")

    gt_idx = int(row.get("gt_idx", 1 if row.get("gt_label") == "NG" else 0))
    pred_idx = int(row.get("pred_idx", 1 if row.get("pred_label") == "NG" else 0))
    ng_prob = float(row.get("ng_prob", float("nan")))

    # FN/FP 同时给“模型预测类”和“真实类”的 CAM，便于对比模型为何判错；
    # 正确样本只展示预测类 CAM。
    targets = [pred_idx]
    if kind in ("FN", "FP") and gt_idx != pred_idx:
        targets.append(gt_idx)

    panels = [("input", pil)]
    cam_meta = []
    for t in targets:
        result = cam_for_pil(predictor.model, pil, predictor.transform,
                             predictor.device, target_class=t)
        title = f"CAM@{LABEL[t]}" + ("(pred)" if t == pred_idx else "(true)")
        panels.append((title, result["overlay"]))
        cam_meta.append({"target_class": LABEL[t],
                         "probs": [float(x) for x in result["probs"]]})

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(
        f"{kind}  GT={LABEL[gt_idx]} PRED={LABEL[pred_idx]} "
        f"P(NG)={ng_prob:.3f}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "kind": kind,
        "case_id": row.get("case_id", ""),
        "input_path": row["input_path"],
        "gt": LABEL[gt_idx], "pred": LABEL[pred_idx],
        "ng_prob": ng_prob,
        "figure": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "cam_targets": cam_meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-version", default=None,
                    help="默认 latest 指针（工单02 v0.1.0）；消融权重传 ablation_xxx")
    ap.add_argument("--predictions-csv", default=None)
    ap.add_argument("--each", type=int, default=2, help="TP/TN 各取几张")
    args = ap.parse_args()

    predictor = D03Predictor(model_version=args.model_version)
    version = predictor.model_version

    if args.predictions_csv:
        csv_path = Path(args.predictions_csv)
        if not csv_path.is_absolute():
            csv_path = ROOT / csv_path
    else:
        csv_path = find_latest_csv(version)
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError(
            f"未找到 {version} 的 test_clean 预测 CSV，请先运行评测/消融脚本，"
            "或用 --predictions-csv 指定。")

    df = pd.read_csv(csv_path)
    cases = select_cases(df, args.each)
    if not cases:
        print("没有可出图的样本。")
        return 0

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ensure_dir(REPORTS_DIR / "figures" / "d03_gradcam" / f"{version}_{ts}")
    records = []
    counts = {"FN": 0, "FP": 0, "TP": 0, "TN": 0}
    for i, c in enumerate(cases, start=1):
        kind, row = c["kind"], c["row"]
        counts[kind] = counts.get(kind, 0) + 1
        cid = str(row.get("case_id", f"{i:04d}"))
        out_png = out_dir / f"{kind}_{cid}.png"
        meta = render_case(predictor, row, kind, out_png)
        records.append(meta)
        print(f"[{i}/{len(cases)}] {kind} {cid} -> {out_png.name}")

    payload = {
        "model_version": version,
        "predictions_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "counts": counts,
        "disclaimer": ("Grad-CAM 仅为模型分类关注区域的可视化解释；D03 无像素级"
                       "缺陷标注，热力图不是真实缺陷分割掩码，不能用于分割指标。"),
        "cases": records,
    }
    meta_path = REPORTS_DIR / "metrics" / f"D03_gradcam_cases_{version}_{ts}.json"
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n图片目录: {out_dir}")
    print(f"元数据: {meta_path}")
    print("注意：热力图是关注区域解释，不是缺陷分割 mask。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
