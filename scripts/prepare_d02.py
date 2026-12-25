"""D02 MVTec AD 数据入库入口：扫描 -> 质检 -> 划分 -> 清单/版本/报告。

用法：
    python scripts/prepare_d02.py
    python scripts/prepare_d02.py --config d02_mvtec.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.d02_mvtec import prepare  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="d02_mvtec.yaml")
    args = ap.parse_args()
    manifest = prepare(args.config)
    print("D02 prepare done:", manifest["stats"]["split_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
