"""把当前 SQLite 业务库表结构导出为 database/sqlite_schema.sql（工单04 数据库初始化脚本）。

只导出结构（CREATE TABLE/INDEX），不导出业务数据；新环境容器首次启动时
后端 init_db() 也会自动建表，本 SQL 供 DBA 审阅/手动初始化/迁移对照。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from src.common import db
from src.common.paths import PROJECT_ROOT

OUT = PROJECT_ROOT / "database" / "sqlite_schema.sql"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db.DB_PATH))
    try:
        rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type DESC, name"
        ).fetchall()
    finally:
        conn.close()

    header = (
        "-- 工业质检系统 SQLite 结构（工单04 导出，不含业务数据）\n"
        f"-- 来源库: {db.DB_PATH}\n"
        "-- 说明: 应用启动时 src/common/db.py::init_db 会幂等建表；本文件供审阅与手动初始化。\n\n"
    )
    body = ";\n\n".join(sql for _, _, sql in rows) + ";\n"
    OUT.write_text(header + body, encoding="utf-8")
    print(f"exported {len(rows)} objects -> {OUT}")


if __name__ == "__main__":
    main()
