"""YAML 配置加载与相对路径解析。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from .paths import CONFIGS_DIR, PROJECT_ROOT, ensure_dir


def load_config(config_name: str) -> Dict[str, Any]:
    """按文件名加载 configs/ 下的 yaml。

    例: load_config("d03_casting.yaml")
    """
    path = Path(config_name)
    if not path.is_absolute():
        path = CONFIGS_DIR / config_name
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """把配置里的相对路径解析为相对项目根的绝对路径；绝对路径原样返回。"""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dataset_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """根据配置创建该数据集需要的目录，返回常用路径字典。"""
    ds = cfg["dataset"]
    paths = {
        "raw": resolve_project_path(ds["raw_dir"]),
        "processed": resolve_project_path(ds["processed_dir"]),
        "splits": resolve_project_path(ds["splits_dir"]),
        "golden": resolve_project_path(cfg["golden"]["dir"]),
        "weights": resolve_project_path(cfg["model"]["weights_dir"]),
        "reports": resolve_project_path(cfg["evaluation"]["reports_dir"]),
        "predictions": resolve_project_path(cfg["evaluation"]["predictions_dir"]),
    }
    for p in paths.values():
        ensure_dir(p)
    return paths
