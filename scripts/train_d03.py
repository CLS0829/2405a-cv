"""D03 训练入口薄包装：python scripts/train_d03.py。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vision.train_d03 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
