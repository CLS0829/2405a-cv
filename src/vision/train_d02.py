"""D02 PatchCore 训练（拟合正常记忆库）与阈值校准编排。

用法：
    python scripts/train_d02.py
    python scripts/train_d02.py --config d02_mvtec.yaml

注意：PatchCore 没有梯度训练过程，“训练”= 用 train 正常样本构建特征记忆库；
阈值由未进记忆库的 val 正常样本分数分位数确定，test 完全不参与。
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import MODELS_DIR, ensure_dir
from ..common.seed import set_seed
from .patchcore_d02 import PatchCore, register_model

logger = get_logger("d02_train")


def train(config_name: str = "d02_mvtec.yaml",
          model_version: str | None = None,
          image_size: int | None = None,
          do_register: bool = True,
          sample_seed: int | None = None) -> dict:
    cfg = load_config(config_name)
    if image_size is not None:
        # 工单03-1 分辨率对照实验：允许在不改基线 yaml 的情况下临时覆盖输入尺寸。
        cfg["dataset"]["image_size"] = int(image_size)
    # split_seed 只对应已固化的数据划分；记忆库子采样随机性单独由 sample_seed 控制，
    # 多种子稳健性实验不得改变 train/val/test 划分。
    split_seed = int(cfg.get("split", {}).get("seed", 42))
    if sample_seed is None:
        sample_seed = split_seed
    set_seed(split_seed)

    splits = resolve_project_path(cfg["dataset"]["splits_dir"])
    train_df = pd.read_csv(splits / "train.csv")
    val_df = pd.read_csv(splits / "val.csv")
    logger.info("train=%d（仅正常）, val=%d（仅正常，用于阈值）", len(train_df), len(val_df))

    mcfg = cfg["model"]
    icfg = cfg["inference"]
    core = PatchCore(
        max_patches_per_category=mcfg.get("max_patches_per_category", 20000),
        score_top_fraction=icfg.get("score_top_fraction", 0.01),
        image_size=int(cfg["dataset"]["image_size"]),
        mean=cfg["dataset"]["mean"],
        std=cfg["dataset"]["std"],
        image_quantile=icfg.get("image_threshold_quantile", 0.99),
        pixel_quantile=icfg.get("pixel_threshold_quantile", 0.999),
    )

    fit_stats = {}
    for cat in cfg["dataset"]["categories"]:
        paths = train_df[train_df["category"] == cat]["path"].tolist()
        if not paths:
            raise RuntimeError(f"train.csv 中没有类别 {cat} 的样本")
        n_raw, n_keep = core.fit_category(
            cat, paths, seed=sample_seed)
        fit_stats[cat] = {"raw_patches": n_raw, "memory_patches": n_keep}

    logger.info("用 %d 张 val 正常图校准阈值……", len(val_df))
    threshold_summary = core.calibrate_thresholds(val_df)
    for cat, s in threshold_summary.items():
        logger.info("阈值[%s] image=%.4f pixel=%.4f (val n=%d, max=%.4f)",
                    cat, s["image_threshold"], s["pixel_threshold"],
                    s["val_count"], s["image_score_max"])

    version = model_version or mcfg["version"]
    model_root = resolve_project_path(mcfg["weights_dir"])
    version_dir = ensure_dir(model_root / version)
    extra_meta = {
        "dataset_version": cfg["dataset"]["version"],
        "fit_stats": fit_stats,
        "train_csv": cfg["dataset"]["splits_dir"] + "/train.csv",
        "val_csv": cfg["dataset"]["splits_dir"] + "/val.csv",
        "image_size": int(cfg["dataset"]["image_size"]),
        "experimental": bool(model_version),
        "split_seed": split_seed,
        "sample_seed": int(sample_seed),
    }
    core.save(version_dir, extra_meta=extra_meta)
    meta = json.loads((version_dir / "meta.json").read_text(encoding="utf-8"))
    if do_register:
        # 实验版本默认仍可注册；批量对照时可用 --no-register 避免改动 latest 默认模型。
        register_model(model_root, version, version_dir, meta)
    else:
        logger.info("do_register=False：仅写版本目录，不更新 latest/registry 默认指向。")

    if do_register:
        logger.info("D02 模型注册完成并更新 latest: %s", version_dir)
    else:
        logger.info("D02 版本目录已保存（--no-register，未更新 latest/registry）: %s", version_dir)
    return {
        "model_version": version,
        "version_dir": str(version_dir),
        "fit_stats": fit_stats,
        "thresholds": core.thresholds,
        "val_summary": threshold_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="d02_mvtec.yaml")
    ap.add_argument("--version", default=None,
                    help="覆盖模型版本目录名（实验版本，避免覆盖基线权重）")
    ap.add_argument("--image-size", type=int, default=None,
                    help="覆盖输入分辨率（工单03-1 微小缺陷分辨率对照）")
    ap.add_argument("--no-register", action="store_true",
                    help="只写版本目录，不更新 latest.json/registry")
    ap.add_argument("--sample-seed", type=int, default=None,
                    help="记忆库子采样随机种子（默认同 split seed=42）；不改变数据划分")
    args = ap.parse_args()
    result = train(
        args.config,
        model_version=args.version,
        image_size=args.image_size,
        do_register=not args.no_register,
        sample_seed=args.sample_seed,
    )
    print(json.dumps({
        "model_version": result["model_version"],
        "fit_stats": result["fit_stats"],
        "thresholds": result["thresholds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
