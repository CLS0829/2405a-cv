#!/usr/bin/env bash
# 工单04 Linux 前台启动脚本（容器 ENTRYPOINT 与裸机 systemd 均可调用）。
# 单 worker 运行：模型在进程内缓存、SQLite 为单文件库，多 worker 会重复占显存并增加写锁竞争；
# 并发由异步接口与排队承担，横向扩展应按“模型服务独立多副本”拆分（见部署手册）。
set -euo pipefail

cd "$(dirname "$0")/.."

# 若存在 deploy/.env 则导入（不覆盖已存在的环境变量）。
if [ -f deploy/.env ]; then
  set -a
  # shellcheck disable=SC1091
  . deploy/.env
  set +a
fi

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

HOST="${QC_HOST:-0.0.0.0}"
PORT="${QC_PORT:-8000}"

echo "[start] 工业质检系统启动于 ${HOST}:${PORT} (auth=${QC_AUTH_ENABLED:-0})"
exec python -m uvicorn src.api.main:app \
  --host "${HOST}" --port "${PORT}" \
  --workers 1 --no-access-log
