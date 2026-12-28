"""SQLite 业务库在线备份与恢复（工单04 DEP-07 数据持久化/异常恢复）。

- 备份使用 sqlite3 官方 backup API，即使服务正在写入也能得到一致性快照，
  不需要直接复制可能处于 WAL 状态的 db 文件。
- 每次备份额外写一份 .meta.json，记录时间、Git 版本、库大小，便于回滚追溯。
- 恢复前自动把“当前库”另存为 pre_restore 快照，避免误操作不可挽回。

注意：图片/音频/热力图/报告等大文件在文件存储目录（badcases/reports/uploads），
不在数据库内；本模块默认只备份体积小的业务库。媒体目录请按部署手册用
robocopy/rsync/对象存储做定期备份（--with-media 仅做清单记录，不复制大目录）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

from ..common import settings
from ..common.paths import EXPERIMENTS_DIR, PROJECT_ROOT, ensure_dir


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def backup_database(db_path: Path | str | None = None,
                    out_dir: Path | str | None = None) -> dict:
    db_path = Path(db_path or (EXPERIMENTS_DIR / "qc_mvp.db"))
    out_dir = ensure_dir(Path(out_dir or settings.BACKUP_DIR))
    if not db_path.exists():
        raise FileNotFoundError(f"数据库不存在，无法备份: {db_path}")

    stamp = _ts()
    backup_file = out_dir / f"qc_mvp_{stamp}.db"
    src = sqlite3.connect(str(db_path))
    try:
        dst = sqlite3.connect(str(backup_file))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()

    # 完整性校验，确保备份可打开。
    check = sqlite3.connect(str(backup_file))
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check.close()
    if integrity != "ok":
        raise RuntimeError(f"备份完整性校验失败: {integrity}")

    meta = {
        "backup_file": backup_file.name,
        "source_db": str(db_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "size_bytes": backup_file.stat().st_size,
        "git_commit": settings.GIT_COMMIT,
        "app_version": settings.APP_VERSION,
        "integrity": integrity,
    }
    meta_file = backup_file.with_suffix(".meta.json")
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def restore_database(backup_file: Path | str,
                     db_path: Path | str | None = None) -> dict:
    backup_file = Path(backup_file)
    db_path = Path(db_path or (EXPERIMENTS_DIR / "qc_mvp.db"))
    if not backup_file.exists():
        raise FileNotFoundError(f"备份文件不存在: {backup_file}")

    # 先校验备份完整性。
    check = sqlite3.connect(str(backup_file))
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check.close()
    if integrity != "ok":
        raise RuntimeError(f"备份文件损坏，拒绝恢复: {integrity}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    pre_restore = None
    if db_path.exists():
        pre_restore = db_path.with_name(f"{db_path.stem}.pre_restore_{_ts()}.db")
        shutil.copy2(db_path, pre_restore)

    shutil.copy2(backup_file, db_path)
    return {
        "restored_from": str(backup_file),
        "target_db": str(db_path),
        "pre_restore_snapshot": str(pre_restore) if pre_restore else None,
        "restored_at": datetime.now().isoformat(timespec="seconds"),
    }


def list_backups(out_dir: Path | str | None = None) -> list[dict]:
    out_dir = Path(out_dir or settings.BACKUP_DIR)
    if not out_dir.exists():
        return []
    rows = []
    for f in sorted(out_dir.glob("qc_mvp_*.db"), reverse=True):
        meta_f = f.with_suffix(".meta.json")
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}
        rows.append({"file": str(f), "size_bytes": f.stat().st_size, **meta})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="质检系统 SQLite 备份/恢复")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("backup", help="一致性备份业务库")
    p_b.add_argument("--db", default=None)
    p_b.add_argument("--out", default=None)
    p_r = sub.add_parser("restore", help="从备份恢复（恢复前自动另存当前库）")
    p_r.add_argument("backup_file")
    p_r.add_argument("--db", default=None)
    p_l = sub.add_parser("list", help="列出备份")
    p_l.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.cmd == "backup":
        print(json.dumps(backup_database(args.db, args.out), ensure_ascii=False, indent=2))
    elif args.cmd == "restore":
        print(json.dumps(restore_database(args.backup_file, args.db),
                         ensure_ascii=False, indent=2))
    else:
        print(json.dumps(list_backups(args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
