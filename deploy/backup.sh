#!/usr/bin/env bash
# 工单04 在部署容器内执行 SQLite 一致性备份（DEP-07）。
# 备份落在命名卷 qc-data 的 /data/backups，对应 docker volume qc-data。
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose -f deploy/docker-compose.yml exec -T qc-app \
  python -m src.ops.backup backup
