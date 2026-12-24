"""D03 评测入口薄包装：python scripts/evaluate_d03.py [--source golden|test]。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate_d03 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
