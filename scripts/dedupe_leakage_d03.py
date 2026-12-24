"""D03 跨集合重复清洗入口：生成 val_clean/test_clean 与泄漏报告。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.leakage_d03 import clean_splits  # noqa: E402

if __name__ == "__main__":
    stats = clean_splits()
    print(stats)
