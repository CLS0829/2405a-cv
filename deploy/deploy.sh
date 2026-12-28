#!/usr/bin/env bash
# ============================================================
# 工单04 目标服务器（Ubuntu 22.04/24.04 + NVIDIA GPU）一键部署脚本。
# 在项目根目录执行：bash deploy/deploy.sh
# 本机为 Windows 且无 Docker，未实际构建；本脚本在目标内网 GPU 服务器运行。
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE="docker compose -f deploy/docker-compose.yml"

echo "[1/6] 检查 Docker / Compose"
command -v docker >/dev/null || { echo "未安装 Docker，请先安装 Docker Engine"; exit 1; }
docker compose version >/dev/null || { echo "缺少 docker compose v2 插件"; exit 1; }

echo "[2/6] 检查 NVIDIA 驱动与容器工具包"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "警告：未找到 nvidia-smi，容器将无法使用 GPU（CPU 模式仅能跑轻量验证）。"
fi
if ! docker info 2>/dev/null | grep -qi nvidia; then
  echo "提示：未检测到 NVIDIA Container Toolkit 运行时。"
  echo "      Ubuntu 安装参考："
  echo "      https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
fi

echo "[3/6] 准备 deploy/.env"
if [ ! -f deploy/.env ]; then
  cp deploy/.env.example deploy/.env
  echo "已从模板生成 deploy/.env；生产请修改 QC_API_TOKENS 后重新运行本脚本。"
fi

echo "[4/6] 构建并启动（首次需要拉取 CUDA 基础镜像，耗时取决于网络）"
$COMPOSE up -d --build

echo "[5/6] 等待就绪探针 /api/ready"
for i in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8000/api/ready >/dev/null 2>&1; then
    echo "服务已就绪。"; break
  fi
  echo "  等待中... ($i/40)"; sleep 3
  [ "$i" = "40" ] && { echo "服务未在限定时间内就绪，请用 docker logs qc-app 排查。"; exit 1; }
done

echo "[6/6] 完成"
echo "  本机 Nginx 入口： http://<服务器IP>:${QC_HTTP_PORT:-8080}/"
echo "  移动质检页：      http://<服务器IP>:${QC_HTTP_PORT:-8080}/m.html"
echo "  接口文档：        http://<服务器IP>:${QC_HTTP_PORT:-8080}/docs"
echo "  查看日志：        $COMPOSE logs -f qc-app"
echo "  备份数据库：      bash deploy/backup.sh"
