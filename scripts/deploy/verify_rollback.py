"""工单04 DEP-10 版本回滚能力验证（只读，不切换当前工作分支）。

验证内容：
1. 当前版本与候选稳定 Tag/提交可被 Git 解析；
2. 目标版本包含服务启动入口 src/api/main.py 与前端入口；
3. 可用 `git archive` 把目标版本完整导出到临时目录（证明可恢复为旧版代码包）。

生产真实回滚步骤见 docs/工单04/07_故障恢复与回滚手册.md：
停服 -> 备份当前库 -> git checkout <稳定tag>（或解压旧部署包）->
按需恢复匹配的数据库备份 -> 用旧版本依赖启动 -> /api/ready 验证。

注意：本脚本只证明“代码可恢复到指定版本并可导出”，不实际启动旧版本服务，
避免与当前运行实例争用端口/模型；旧版本与新数据库迁移的兼容性需在预发环境演练。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "deploy"

ENTRY_FILES = ["src/api/main.py", "frontend/index.html", "requirements.txt"]


def find_git() -> str:
    git = os.environ.get("QC_GIT") or shutil.which("git")
    if git:
        return git
    for cand in (r"D:\Git\cmd\git.exe", r"C:\Program Files\Git\cmd\git.exe"):
        if Path(cand).exists():
            return cand
    return "git"


GIT = find_git()


def git(*args: str) -> tuple[int, str]:
    p = subprocess.run([GIT, *args], cwd=str(ROOT), capture_output=True,
                       text=True, timeout=60)
    return p.returncode, (p.stdout or p.stderr).strip()


def verify(ref: str) -> dict:
    result = {"target_ref": ref, "checked_at": datetime.now().isoformat(timespec="seconds")}

    rc, head = git("rev-parse", "--short", "HEAD")
    result["current_head"] = head if rc == 0 else f"error: {head}"

    rc, sha = git("rev-parse", ref)
    if rc != 0:
        result["resolvable"] = False
        result["error"] = sha
        return result
    result["resolvable"] = True
    result["target_commit"] = sha[:12]

    files = {}
    for f in ENTRY_FILES:
        rc, _ = git("cat-file", "-e", f"{ref}:{f}")
        files[f] = (rc == 0)
    result["entry_files_present"] = files

    # 导出目标版本到临时目录，验证可打包恢复。
    tmp = Path(tempfile.mkdtemp(prefix=f"rollback_{ref.replace('/', '_')}_"))
    try:
        archive = tmp / "restore.tar"
        with archive.open("wb") as out:
            p = subprocess.run([GIT, "archive", "--format=tar", ref],
                               cwd=str(ROOT), stdout=out, stderr=subprocess.PIPE, timeout=120)
        result["archive_ok"] = (p.returncode == 0 and archive.stat().st_size > 0)
        result["archive_size_kb"] = round(archive.stat().st_size / 1024, 1) if archive.exists() else 0
        if result["archive_ok"]:
            shutil.unpack_archive(str(archive), str(tmp / "src"), "tar")
            extracted = all((tmp / "src" / f).exists() for f in ENTRY_FILES)
            result["extracted_entries_ok"] = extracted
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    result["rollback_verified"] = bool(
        result["resolvable"] and all(files.values()) and
        result.get("archive_ok") and result.get("extracted_entries_ok")
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="wo03-1-v0.1-baseline",
                    help="回滚目标稳定 tag/commit（默认工单03基线）")
    args = ap.parse_args()

    rep = verify(args.ref)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"rollback_verify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"saved: {out}")
    raise SystemExit(0 if rep.get("rollback_verified") else 1)


if __name__ == "__main__":
    main()
