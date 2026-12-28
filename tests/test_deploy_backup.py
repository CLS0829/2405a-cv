"""工单04 DEP-07：SQLite 备份/恢复与重启后数据不丢的自动化验证。"""
from __future__ import annotations

import sqlite3

from src.ops.backup import backup_database, restore_database


def _connect(db_path):
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS qc_record "
        "(id INTEGER PRIMARY KEY, product_id TEXT, verdict TEXT)"
    )
    return conn


def test_backup_restore_roundtrip(tmp_path):
    db_path = tmp_path / "qc.db"
    conn = _connect(db_path)
    conn.execute("INSERT INTO qc_record(product_id, verdict) VALUES (?,?)",
                 ("PUMP-001", "OK"))
    conn.commit()
    conn.close()

    meta = backup_database(db_path, tmp_path / "backups")
    backup_file = tmp_path / "backups" / meta["backup_file"]
    assert backup_file.exists()
    assert meta["integrity"] == "ok"

    # 备份后又产生新数据（模拟备份点之后的业务写入）。
    conn = _connect(db_path)
    conn.execute("INSERT INTO qc_record(product_id, verdict) VALUES (?,?)",
                 ("PUMP-002", "NG"))
    conn.commit()
    conn.close()
    assert len(sqlite3.connect(str(db_path)).execute(
        "SELECT * FROM qc_record").fetchall()) == 2

    # 恢复到备份点：PUMP-002 应被回滚掉，且恢复前库被另存。
    result = restore_database(backup_file, db_path)
    rows = sqlite3.connect(str(db_path)).execute(
        "SELECT product_id FROM qc_record ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["PUMP-001"]
    assert result["pre_restore_snapshot"]


def test_backup_missing_db_raises(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        backup_database(tmp_path / "nope.db", tmp_path / "b")
