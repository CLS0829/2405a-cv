"""SQLite 实验追溯库（工单 F11 / 2.4 / TC22）。

一张库把“数据集版本—模型版本—参数—任务—预测—评测—Badcase”关联起来，
从任意一条预测都能反查到原始输入、数据版本、模型版本、参数和评测记录。

数据库文件默认 experiments/qc_mvp.db（不入库大文件，但 db 体积小，可按需提交）。
测试时可用环境变量 QC_MVP_DB 指向临时库。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .paths import EXPERIMENTS_DIR, ensure_dir

DB_PATH = Path(os.environ.get("QC_MVP_DB", EXPERIMENTS_DIR / "qc_mvp.db"))
_lock = threading.RLock()
_conn: Optional[sqlite3.Connection] = None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        ensure_dir(DB_PATH.parent)
        _conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA foreign_keys=ON")
    return _conn


def init_db() -> None:
    with _lock:
        c = get_conn()
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                version TEXT,
                name TEXT,
                status TEXT,
                stats_json TEXT,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS models (
                model_version TEXT PRIMARY KEY,
                dataset_id TEXT,
                model_name TEXT,
                weights TEXT,
                params_json TEXT,
                metrics_json TEXT,
                git_commit TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT,
                dataset_id TEXT,
                model_version TEXT,
                status TEXT,
                params_json TEXT,
                result_json TEXT,
                error TEXT,
                created_at TEXT,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                case_id TEXT,
                dataset_id TEXT,
                input_path TEXT,
                ground_truth_json TEXT,
                output_json TEXT,
                model_version TEXT,
                latency_ms REAL,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                eval_id TEXT PRIMARY KEY,
                dataset_id TEXT,
                model_version TEXT,
                source TEXT,
                metrics_json TEXT,
                predictions_csv TEXT,
                report_path TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS badcases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                badcase_id TEXT,
                dataset_id TEXT,
                case_id TEXT,
                problem_type TEXT,
                model_version TEXT,
                record_json TEXT,
                created_at TEXT,
                UNIQUE(model_version, case_id, badcase_id)
            );
            """
        )
        c.commit()


def upsert(table: str, key_field: str, key_value: Any, data: Dict[str, Any]) -> None:
    """按主键插入或更新（值为 dict/list 的字段自动 JSON 序列化）。"""
    with _lock:
        c = get_conn()
        cols = [key_field] + list(data.keys())
        placeholders = ",".join("?" for _ in cols)
        update = ",".join(f"{k}=excluded.{k}" for k in data.keys())
        values = [key_value]
        for v in data.values():
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            values.append(v)
        c.execute(
            f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT({key_field}) DO UPDATE SET {update}",
            values,
        )
        c.commit()


def insert(table: str, data: Dict[str, Any]) -> int:
    with _lock:
        c = get_conn()
        fields = list(data.keys())
        values = []
        for v in data.values():
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            values.append(v)
        cur = c.execute(
            f"INSERT INTO {table} ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
            values,
        )
        c.commit()
        return int(cur.lastrowid)


def update_task(task_id: str, status: str, result: Any = None, error: str = "") -> None:
    upsert("tasks", "task_id", task_id, {
        "status": status,
        "result_json": result if result is not None else {},
        "error": error,
        "updated_at": now(),
    })


def query(sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    with _lock:
        c = get_conn()
        rows = c.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k, v in list(d.items()):
                if isinstance(v, str) and v[:1] in "{[":
                    try:
                        d[k] = json.loads(v)
                    except (json.JSONDecodeError, TypeError):
                        pass
            out.append(d)
        return out
