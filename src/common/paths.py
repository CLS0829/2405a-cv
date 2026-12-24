"""统一的项目路径解析。

为什么需要它：
    工单 Code Review 明确要求“不能存在硬编码的本地绝对路径”。
    所有模块都从本文件获取项目根目录，再拼接相对路径，
    这样整个 industrial-qc-mvp 文件夹拷到别的电脑/盘符也能直接运行。
"""
from __future__ import annotations

from pathlib import Path

# 本文件位于 <根>/src/common/paths.py，向上两级就是项目根目录
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# 工单 1.2 建议的标准目录
DATASETS_DIR = PROJECT_ROOT / "datasets"
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
TESTS_DIR = PROJECT_ROOT / "tests"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
BADCASES_DIR = PROJECT_ROOT / "badcases"
REPORTS_DIR = PROJECT_ROOT / "reports"
GOLDEN_DIR = PROJECT_ROOT / "golden_test_set"
LOGS_DIR = PROJECT_ROOT / "logs"
DATA_VERSIONS_DIR = PROJECT_ROOT / "data_versions"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# 各数据集固定编号 -> 目录名（与工单 D01~D05 对齐）
DATASET_DIRNAMES = {
    "D01": "D01_DeepPCB",
    "D02": "D02_MVTecAD",
    "D03": "D03_Casting",
    "D04": "D04_MIMII_Pump",
    "D05": "D05_MIMII_DUE",
}


def dataset_dir(dataset_id: str) -> Path:
    """返回某个数据集的根目录，例如 D03 -> datasets/D03_Casting。"""
    if dataset_id not in DATASET_DIRNAMES:
        raise KeyError(f"未知数据集编号: {dataset_id}，应为 D01~D05")
    return DATASETS_DIR / DATASET_DIRNAMES[dataset_id]


def ensure_dir(path: Path | str) -> Path:
    """确保目录存在并返回该 Path（幂等，可反复调用）。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
