"""工单04 部署运行配置（12-Factor 风格：环境变量覆盖，本地零配置可跑）。

所有开关都有安全默认值：
- 默认监听 127.0.0.1（仅本机），服务器部署时用 QC_HOST=0.0.0.0 暴露到内网；
- 默认不开启接口鉴权（QC_AUTH_ENABLED=0），便于实训演示与自动化测试；
  真实上线必须在 deploy/.env 中置 1 并配置 QC_API_TOKENS；
- 数据库仍由 QC_MVP_DB 控制（见 common/db.py），默认 experiments/qc_mvp.db。
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from .paths import PROJECT_ROOT

APP_NAME = "industrial-quality-inspection"
APP_VERSION = os.environ.get("QC_APP_VERSION", "1.0.0")
START_TIME = time.time()


def _git_commit_from_dotgit() -> str | None:
    """不依赖 git 可执行文件，直接解析 .git/HEAD（容器内未装 git 时兜底）。"""
    head = PROJECT_ROOT / ".git" / "HEAD"
    if not head.exists():
        return None
    try:
        text = head.read_text(encoding="utf-8").strip()
        if text.startswith("ref:"):
            ref = text.split(" ", 1)[1].strip()
            ref_file = PROJECT_ROOT / ".git" / ref
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()[:7]
        elif len(text) >= 7:
            return text[:7]
    except OSError:
        return None
    return None


def _try_git_commit() -> str:
    env = os.environ.get("QC_GIT_COMMIT")
    if env:
        return env
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return _git_commit_from_dotgit() or "unknown"


GIT_COMMIT = _try_git_commit()

# 服务监听
HOST = os.environ.get("QC_HOST", "127.0.0.1")
PORT = int(os.environ.get("QC_PORT", "8000"))

# 上传体积上限（音频 10s wav 约 3.2MB、图片更小；默认 50MB 与 Nginx 对齐）
MAX_UPLOAD_MB = int(os.environ.get("QC_MAX_UPLOAD_MB", "50"))

# 鉴权
AUTH_ENABLED = os.environ.get("QC_AUTH_ENABLED", "0") == "1"
# 形如 "token1:admin,token2:inspector,token3:reviewer"
API_TOKENS_RAW = os.environ.get("QC_API_TOKENS", "")
# 兼容单一管理员 token
ADMIN_TOKEN = os.environ.get("QC_ADMIN_TOKEN", "")

# 模型推理设备：auto / cuda / cpu（auto 由各预测器自行判断）
MODEL_DEVICE = os.environ.get("QC_MODEL_DEVICE", "auto")

# 备份目录
BACKUP_DIR = Path(os.environ.get("QC_BACKUP_DIR", PROJECT_ROOT / "backups"))


def token_roles() -> dict[str, str]:
    """解析 token -> 角色 映射；每次调用读取最新环境，便于测试与容器注入。"""
    admin_token = os.environ.get("QC_ADMIN_TOKEN", ADMIN_TOKEN)
    tokens_raw = os.environ.get("QC_API_TOKENS", API_TOKENS_RAW)
    mapping: dict[str, str] = {}
    if admin_token:
        mapping[admin_token] = "admin"
    for item in tokens_raw.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        token, role = item.split(":", 1)
        token, role = token.strip(), role.strip().lower()
        if token and role:
            mapping[token] = role
    return mapping
