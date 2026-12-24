"""D03 一键数据准备：解析 -> 质检 -> 分组划分 -> 清单 -> Golden Test Set。

用法（项目根目录、yolo 环境）：
    python scripts/prepare_d03.py
前置：数据已通过 download_d03.py --zip/--kaggle 放入 datasets/D03_Casting/raw。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.d03_casting import prepare  # noqa: E402
from src.data.build_golden_d03 import build_golden  # noqa: E402


def main() -> int:
    print("=" * 60)
    print("步骤 1/2：数据解析、质检、分组划分与清单")
    print("=" * 60)
    manifest = prepare()
    print("划分统计：", manifest["stats"]["split_image_counts"])

    print("=" * 60)
    print("步骤 2/2：构建 Golden Test Set 候选集")
    print("=" * 60)
    meta = build_golden()
    print("Golden：", meta["size"], "条；人工审核状态：pending")
    print("\n完成。下一步：")
    print("  1) 人工抽检 golden_test_set/review/D03_human_review.csv（≥20%）")
    print("  2) python scripts/train_d03.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
