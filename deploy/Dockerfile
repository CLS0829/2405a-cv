# ============================================================
# 工单04 工业质检系统 应用镜像（视觉+音频+融合+诊断 单体后端 + 静态前端）
# 目标：Ubuntu Server + NVIDIA GPU + Docker / NVIDIA Container Toolkit
# 构建上下文为项目根目录：docker build -f deploy/Dockerfile -t qc-inspection:04 .
# 模型权重/数据集/报告不打进镜像，由 docker-compose 卷挂载。
# ============================================================
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    QC_HOST=0.0.0.0 \
    QC_PORT=8000 \
    QC_MVP_DB=/data/qc_mvp.db \
    QC_BACKUP_DIR=/data/backups

# OpenCV(libgl1/libglib)、soundfile(libsndfile1)、curl(健康检查) 运行库
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先装依赖（利用层缓存）。torch/torchvision/torchaudio 已由基础镜像提供，
# requirements 不固定 torch 源，避免构建时重复拉取 CUDA 大包。
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 复制源码与前端（数据/模型/.git 由 .dockerignore 排除）
COPY src ./src
COPY frontend ./frontend
COPY configs ./configs
COPY scripts ./scripts
COPY deploy ./deploy

# Windows 检出可能带 CRLF，统一去掉启动脚本回车并赋可执行权限
RUN sed -i 's/\r$//' deploy/start.sh deploy/deploy.sh deploy/backup.sh 2>/dev/null || true \
    && chmod +x deploy/*.sh \
    && mkdir -p /data/backups /app/reports /app/badcases /app/logs

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/ready || exit 1

ENTRYPOINT ["bash", "deploy/start.sh"]
