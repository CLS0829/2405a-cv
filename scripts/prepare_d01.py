"""D01 DeepPCB 数据入库入口。

用法（在仓库根目录、yolo 环境下）：
    $env:PYTHONPATH="."
    D:\\Miniconda3\\envs\\yolo\\python.exe scripts\\prepare_d01.py

只做解析/划分/YOLO 转换/清单与质检报告，不训练、不联网。
test 集只写清单，不参与划分参数选择。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.paths import CONFIGS_DIR
from src.data.d01_deeppcb import RAW_SUBDIR, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description="D01 DeepPCB 数据准备")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--no-yolo", action="store_true", help="不生成 YOLO 镜像目录")
    args = parser.parse_args()

    cfg_path = CONFIGS_DIR / "d01_deeppcb.yaml"
    cfg = {}
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    split_cfg = cfg.get("split", {})

    seed = args.seed if args.seed is not None else int(split_cfg.get("seed", 42))
    val_ratio = (args.val_ratio if args.val_ratio is not None
                 else float(split_cfg.get("val_ratio_from_trainval", 0.1)))
    raw_subdir = Path(cfg.get("raw_subdir", str(RAW_SUBDIR)))

    manifest = prepare(
        raw_subdir=raw_subdir,
        seed=seed,
        val_ratio=val_ratio,
        write_yolo=not args.no_yolo,
    )
    stats = manifest["stats"]
    print("=" * 60)
    print("D01 DeepPCB 准备完成")
    print(f"图片总数: {stats['total_images']}  框总数: {stats['total_boxes']}")
    print(f"划分: {stats['split_counts']}")
    print(f"各 split 框数: {stats['boxes_per_split']}")
    print(f"类别框分布: {stats['class_box_counts']}")
    print(f"尺寸分组: {stats['box_size_counts_640_coco']}")
    print(f"损坏图: {stats['corrupt_images']}  解析问题: {stats['issue_count']}")
    print(f"manifest: data_versions/D01_manifest_v1.0.json")
    print(f"质检报告: reports/data_quality_D01_v1.0.md")


if __name__ == "__main__":
    main()
