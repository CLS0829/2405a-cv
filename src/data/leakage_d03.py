"""D03 跨集合精确重复（数据泄漏）检测与清洗。

背景：
    官方 casting 数据集中存在内容完全相同（md5 一致）但分别位于 train/test 的图片。
    若不处理，测试指标会因模型“见过同图”而偏乐观。

原则：
    - 不删除、不覆盖官方原始 train/val/test.csv，保证与文献划分可对照；
    - 额外生成 *_clean.csv：剔除 val/test 中与 train 内容重复的样本；
    - 输出泄漏报告，评测时同时给出“官方全量”和“去泄漏”两组指标。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger

logger = get_logger("d03_leakage")


def clean_splits(config_name: str = "d03_casting.yaml") -> dict:
    cfg = load_config(config_name)
    splits_dir = resolve_project_path(cfg["dataset"]["splits_dir"])

    train = pd.read_csv(splits_dir / "train.csv")
    val = pd.read_csv(splits_dir / "val.csv")
    test = pd.read_csv(splits_dir / "test.csv")

    train_md5 = set(train["md5"].dropna())
    val_md5 = set(val["md5"].dropna())
    # val 参与早停/模型选择，因此 test 清洗以 train∪val（全部开发数据）为基准
    dev_md5 = train_md5 | val_md5

    val_leak_mask = val["md5"].notna() & val["md5"].isin(train_md5)
    val_clean = val[~val_leak_mask].copy()
    val_clean.to_csv(splits_dir / "val_clean.csv", index=False, encoding="utf-8-sig")

    test_in_train = test["md5"].notna() & test["md5"].isin(train_md5)
    test_in_val_only = (
        test["md5"].notna()
        & test["md5"].isin(val_md5)
        & ~test["md5"].isin(train_md5)
    )
    test_leak_mask = test_in_train | test_in_val_only
    test_clean = test[~test_leak_mask].copy()
    test_clean.to_csv(splits_dir / "test_clean.csv", index=False, encoding="utf-8-sig")

    val_leak = int(val_leak_mask.sum())
    test_leak = int(test_leak_mask.sum())
    test_leak_rows = test.loc[test_leak_mask]
    leak_md5 = set(test_leak_rows["md5"]).union(set(val.loc[val_leak_mask, "md5"]))
    stats = {
        "train_images": len(train),
        "val_images": len(val),
        "test_images": len(test),
        "val_duplicate_with_train": val_leak,
        "test_duplicate_with_train": int(test_in_train.sum()),
        "test_duplicate_with_val_only": int(test_in_val_only.sum()),
        "test_duplicate_with_dev_total": test_leak,
        "leak_md5_groups": len(leak_md5),
        "val_clean_images": len(val_clean),
        "test_clean_images": len(test_clean),
    }

    report = resolve_project_path(cfg["evaluation"]["reports_dir"]) / "D03_leakage_v1.0.md"
    lines = [
        "# D03 跨集合重复泄漏检测报告",
        "",
        "## 检测方法",
        "对全部图片计算 MD5，将 val/test 中与 train 内容完全一致的样本标记为跨集合重复。",
        "",
        "## 统计",
        "",
        "| 集合 | 原始数量 | 与 train 重复 | 与 val 重复(仅) | 去泄漏后数量 |",
        "|---|---:|---:|---:|---:|",
        f"| val | {len(val)} | {val_leak} | - | {len(val_clean)} |",
        f"| test | {len(test)} | {int(test_in_train.sum())} | {int(test_in_val_only.sum())} | {len(test_clean)} |",
        "",
        f"test 中与开发集（train∪val）重复共 **{test_leak}** 张，涉及不同内容（md5 组）约 **{len(leak_md5)}** 组。",
        "",
        "## 处理方式",
        "- 保留官方 `train.csv/val.csv/test.csv` 不修改，便于与公开基线对照；",
        "- 额外生成 `val_clean.csv`、`test_clean.csv`，评测建议以 clean 集为泛化参考；",
        "- Golden Test Set 抽样排除这些与训练重复的 md5；",
        "- 这是数据集本身的重复问题，非划分脚本产生；未对原始图片做任何删除。",
        "",
        "## 复现",
        "```bash",
        "python scripts/dedupe_leakage_d03.py",
        "```",
        "",
    ]
    if test_leak:
        lines += [
            "## test 中与 train 重复的样本（前 50 条）",
            "",
            "| case 路径 | 标签 | md5 |",
            "|---|---|---|",
        ]
        for r in test_leak_rows.head(50).itertuples(index=False):
            lines.append(f"| `{r.path}` | {r.label} | `{str(r.md5)[:12]}` |")
    report.write_text("\n".join(lines), encoding="utf-8")

    logger.info("泄漏清洗完成: %s", stats)
    logger.info("报告: %s", report)
    return stats


if __name__ == "__main__":
    clean_splits()
