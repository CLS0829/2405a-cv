"""统一日志：同时输出到控制台和 logs/ 下的运行日志文件。

工单 2.4 / TC26 要求：每次测试运行、每次推理异常都要有可追溯日志。
"""
from __future__ import annotations

import logging
from datetime import datetime

from .paths import LOGS_DIR, ensure_dir


def get_logger(name: str = "qc_mvp", log_file: str | None = None) -> logging.Logger:
    """获取带文件 handler 的 logger（重复调用不会重复加 handler）。"""
    logger = logging.getLogger(name)
    if logger.handlers:  # 已初始化过，直接返回，避免日志重复打印
        return logger

    ensure_dir(LOGS_DIR)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is None:
        log_file = f"{name}_{datetime.now():%Y%m%d}.log"
    fh = logging.FileHandler(LOGS_DIR / log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger
