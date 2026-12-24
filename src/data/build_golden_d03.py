"""构建 D03 Golden Test Set（黄金测试集）。

严格遵循工单第二章：
- 样本只来自官方 test，绝不参与训练；
- 每条样本唯一 case_id、数据集版本、相对路径、真实标签、场景、预期输出、审核状态；
- 标签来源是数据集官方类别目录（gt_source=official_folder_label）。
  在人工抽检/核验完成前，review_status 一律为 pending_human_review，
  不会谎称“已人工核验”；human_review.csv 用于留下真实人工审核记录；
- 数据集没有缺陷程度标注，因此 difficulty 不臆造为 hard，统一 unknown，
  轻微/易混淆样本需在评测后按低置信度候选 + 人工复核回填。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..common.config import load_config, resolve_project_path
from ..common.paths import GOLDEN_DIR, ensure_dir

AUDIT_RATIO = 0.20  # 工单 4.2：至少 20% AI 生成用例经人工抽检


def build_golden(config_name: str = "d03_casting.yaml") -> dict:
    cfg = load_config(config_name)
    version = cfg["dataset"]["version"]
    golden_dir = resolve_project_path(cfg["golden"]["dir"])
    splits_dir = resolve_project_path(cfg["dataset"]["splits_dir"])
    ensure_dir(golden_dir)
    ensure_dir(GOLDEN_DIR / "review")
    ensure_dir(GOLDEN_DIR / "versions")

    test_csv = splits_dir / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(
            f"未找到 {test_csv}，请先运行 python scripts/prepare_d03.py 生成划分。"
        )

    df = pd.read_csv(test_csv)
    df = df[(~df["corrupt"].fillna(False)) & (df["label"].isin(["OK", "NG"]))]

    # 排除与开发集（train∪val，val 参与早停）内容完全重复的泄漏样本
    excluded_leak = 0
    dev_md5 = set()
    for name in ("train.csv", "val.csv"):
        p = splits_dir / name
        if p.exists():
            dev_md5 |= set(pd.read_csv(p)["md5"].dropna())
    if dev_md5 and "md5" in df.columns:
        before = len(df)
        df = df[~df["md5"].isin(dev_md5)]
        excluded_leak = before - len(df)

    target = int(cfg["golden"]["target_size"])
    seed = int(cfg["golden"]["seed"])
    total_available = len(df)
    n_select = min(target, total_available)
    if total_available < target:
        print(f"[Golden][D03] 警告: 可用测试样本 {total_available} 少于建议 {target}，"
              f"按实际数量构建，不复制样本凑数。")

    # 按真实类别比例分层抽样
    selected_parts = []
    for label, group in df.groupby("label"):
        ratio = len(group) / total_available
        n = round(n_select * ratio)
        selected_parts.append(group.sample(n=min(n, len(group)), random_state=seed))
    selected = pd.concat(selected_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 固定 20% 抽检建议名单（实际核验仍需人工在 CSV 中签字）
    audit_ids = set(
        selected.sample(n=max(1, round(len(selected) * AUDIT_RATIO)),
                        random_state=seed)["path"].tolist()
    )

    cases = []
    review_rows = []
    for i, r in enumerate(selected.itertuples(index=False), start=1):
        case_id = f"D03_GT_{i:04d}"
        label = r.label
        case = {
            "case_id": case_id,
            "dataset_id": "D03",
            "dataset_version": version,
            "task_type": "image_classification",
            "input_path": r.path,
            "ground_truth": {
                "class": label,                 # OK / NG
                "label_idx": int(r.label_idx),  # OK=0, NG=1
                "gt_source": "official_folder_label",
            },
            "scenario": "normal" if label == "OK" else "obvious_defect",
            # 数据集无轻微缺陷/边界样本标注，不臆造难度
            "difficulty": "unknown",
            "expected_output": {
                "expected_class": label,
                "decision": label,
                "must_match_gt": True,
            },
            "group_id": getattr(r, "group_id", None),
            "source_split": "test",
            "review_status": "pending_human_review",
            "review_note": "标签来自官方目录；需人工抽检图片与标签一致性，"
                           "轻微/易混淆样本待评测后按低置信度候选回填。",
        }
        cases.append(case)
        review_rows.append({
            "case_id": case_id,
            "input_path": r.path,
            "official_label": label,
            "suggest_20pct_audit": "yes" if r.path in audit_ids else "no",
            "human_label": "",          # 人工填写 OK/NG
            "reviewer": "",             # 人工填写姓名
            "review_date": "",          # YYYY-MM-DD
            "agreement": "",            # yes/no
            "note": "",
        })

    # 1) D03 独立 JSONL
    cases_path = golden_dir / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 2) 汇总 manifest.jsonl（保留其它数据集行，仅重建 D03）
    manifest_path = GOLDEN_DIR / "manifest.jsonl"
    kept = []
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if obj.get("dataset_id") != "D03":
                    kept.append(line)
            except json.JSONDecodeError:
                continue
    with manifest_path.open("w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 3) 人工审核 CSV
    review_df = pd.DataFrame(review_rows)
    review_csv = GOLDEN_DIR / "review" / "D03_human_review.csv"
    review_df.to_csv(review_csv, index=False, encoding="utf-8-sig")

    # 4) 版本文件
    label_dist = selected["label"].value_counts().to_dict()
    version_meta = {
        "golden_set": "D03_Casting",
        "version": "v1.0",
        "dataset_version": version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_split": "official test（不参与训练）",
        "size": len(cases),
        "label_distribution": label_dist,
        "sampling_seed": seed,
        "stratified": True,
        "gt_basis": "Kaggle 官方 ok_front/def_front 目录标签",
        "excluded_train_duplicate_md5": excluded_leak,
        "human_review": {
            "status": "pending",
            "required_min_audit_ratio": AUDIT_RATIO,
            "suggested_audit_count": len(audit_ids),
            "audited_count": 0,
            "review_csv": "golden_test_set/review/D03_human_review.csv",
        },
        "files": {
            "cases": f"golden_test_set/D03_Casting/cases.jsonl",
            "manifest": "golden_test_set/manifest.jsonl",
        },
    }
    (GOLDEN_DIR / "versions" / "D03_v1.0.json").write_text(
        json.dumps(version_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    changelog = golden_dir / "changelog.md"
    changelog.write_text(
        "# D03 Golden Test Set 变更记录\n\n"
        "## v1.0 (初始版本)\n"
        f"- 构建时间：{version_meta['created_at']}\n"
        f"- 样本量：{len(cases)}（OK={label_dist.get('OK', 0)}, "
        f"NG={label_dist.get('NG', 0)}），来自官方 test 分层抽样，种子 {seed}。\n"
        "- 标签来源：Kaggle 官方目录标签；review_status=pending_human_review。\n"
        f"- 泄漏控制：排除 {excluded_leak} 条与训练集 MD5 完全相同的样本。\n"
        f"- 待办：人工至少抽检 {len(audit_ids)} 条（20%）并在 "
        "`golden_test_set/review/D03_human_review.csv` 填写审核结论；"
        "审核完成前不得在报告中声称“Golden 标签已全部人工核验”。\n"
        "- 轻微/易混淆样本：原始数据无缺陷程度标注，待首轮评测后依据"
        " NG 概率接近 0.5 的低置信度样本生成候选并人工确认，进入 v1.1。\n",
        encoding="utf-8")

    print(f"[Golden][D03] 生成 {len(cases)} 条 -> {cases_path}")
    print(f"[Golden][D03] 人工审核表 -> {review_csv}")
    return version_meta


if __name__ == "__main__":
    build_golden()
