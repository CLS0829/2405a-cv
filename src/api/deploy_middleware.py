"""工单04 部署中间件：轻量 RBAC 鉴权 + Prometheus 风格请求指标。

设计原则：
- 不引第三方依赖（不装 prometheus-client / 不连 Redis），用进程内计数器满足
  单机部署的 /metrics 验收；多副本时由 Nginx/日志或工单05 的监控体系聚合。
- 鉴权默认关闭（QC_AUTH_ENABLED!=1），不影响本地演示与既有测试；
  开启后对 /api/* 按“角色层级 + 路径语义”做粗粒度授权，无需逐个改动业务端点。
- 这是教学型单机 RBAC，不是企业级 IAM；真实生产应替换为统一身份服务/JWT。
"""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..common import settings

# 角色层级：数字越大权限越高。
ROLE_LEVEL = {"viewer": 1, "inspector": 2, "reviewer": 3, "admin": 4}

# 无需登录即可访问的路径（健康检查、接口文档、前端静态资源）。
PUBLIC_PATHS = {
    "/api/health", "/api/ready", "/api/version", "/metrics",
    "/docs", "/openapi.json", "/redoc", "/favicon.ico",
}
PUBLIC_PREFIXES = (
    "/assets/", "/art/", "/static/", "/docs/oauth2-redirect",
)

# 写操作所需角色的路径规则（按顺序匹配，命中即定）。
#   reviewer：人工复核结论、审核/批准类；
#   admin   ：模型切换/注册/删除、用户与系统管理、回滚类；
#   inspector：其余业务写操作（上传、预测、融合、诊断、建任务）。
REVIEW_PATTERNS = [
    re.compile(r"/fp-review", re.I),
    re.compile(r"/review", re.I),
    re.compile(r"/approve|/audit|/sign", re.I),
]
ADMIN_PATTERNS = [
    re.compile(r"/api/admin", re.I),
    re.compile(r"/models?/(activate|switch|register|rollback)", re.I),
    re.compile(r"/rollback|/backup|/restore", re.I),
]

# 路径中的数字/UUID/长 hash 归一化，避免指标产生高基数标签。
_DYNAMIC_SEG = re.compile(
    r"/(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9]+|[0-9a-f]{16,})",
    re.I,
)


def normalize_path(path: str) -> str:
    p = _DYNAMIC_SEG.sub("/{id}", path)
    return p.rstrip("/") or "/"


def required_role(method: str, path: str) -> str:
    """返回某请求所需最低角色。GET/HEAD/OPTIONS 仅需 viewer；写操作按路径判定。"""
    if method in ("GET", "HEAD", "OPTIONS"):
        return "viewer"
    if any(rx.search(path) for rx in ADMIN_PATTERNS):
        return "admin"
    if any(rx.search(path) for rx in REVIEW_PATTERNS):
        return "reviewer"
    return "inspector"


def _is_public(path: str) -> bool:
    if path in PUBLIC_PATHS:
        return True
    if path == "/" or path.endswith(".html") or path.endswith(".js") \
            or path.endswith(".css") or path.endswith(".png") \
            or path.endswith(".jpg") or path.endswith(".svg") \
            or path.endswith(".ico") or path.endswith(".woff2"):
        return True
    return any(path.startswith(pref) for pref in PUBLIC_PREFIXES)


class MetricsRegistry:
    """线程安全的进程内请求指标。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple, int] = defaultdict(int)
        self.latency_sum_ms: dict[tuple, float] = defaultdict(float)
        self.latency_count: dict[tuple, int] = defaultdict(int)
        self.in_flight = 0

    def observe(self, method: str, path: str, status: int, ms: float) -> None:
        key = (method, normalize_path(path), str(status))
        with self._lock:
            self.requests[key] += 1
            self.latency_sum_ms[key] += ms
            self.latency_count[key] += 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP qc_http_requests_total HTTP 请求总数",
            "# TYPE qc_http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), n in sorted(self.requests.items()):
                lines.append(
                    f'qc_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {n}'
                )
            lines.append("# HELP qc_http_request_duration_ms_sum 累计响应耗时(ms)")
            lines.append("# TYPE qc_http_request_duration_ms_sum counter")
            for (method, path, status), total in sorted(self.latency_sum_ms.items()):
                lines.append(
                    f'qc_http_request_duration_ms_sum{{method="{method}",path="{path}",status="{status}"}} {total:.2f}'
                )
            lines.append("# HELP qc_http_request_duration_ms_count 已统计耗时请求数")
            lines.append("# TYPE qc_http_request_duration_ms_count counter")
            for (method, path, status), n in sorted(self.latency_count.items()):
                lines.append(
                    f'qc_http_request_duration_ms_count{{method="{method}",path="{path}",status="{status}"}} {n}'
                )
            lines.append("# HELP qc_http_in_flight 当前处理中请求数")
            lines.append("# TYPE qc_http_in_flight gauge")
            lines.append(f"qc_http_in_flight {self.in_flight}")
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()


def _extract_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


class DeployMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        method = request.method

        # CORS 预检与公开资源直接放行（鉴权关闭时所有请求放行）。
        if method == "OPTIONS" or _is_public(path) or not settings.AUTH_ENABLED:
            return await self._timed(request, call_next, method, path)

        # 仅保护业务 API；其余未匹配静态路径也放行。
        if path.startswith("/api/"):
            token = _extract_token(request)
            role = settings.token_roles().get(token) if token else None
            if role is None:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "缺少或无效的访问令牌", "code": "UNAUTHORIZED"},
                    headers={"WWW-Authenticate": "Bearer",
                             "Access-Control-Allow-Origin": "*"},
                )
            need = required_role(method, path)
            if ROLE_LEVEL.get(role, 0) < ROLE_LEVEL[need]:
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": f"角色 {role} 无权执行该操作，需要 {need} 及以上",
                        "code": "FORBIDDEN", "required_role": need, "your_role": role,
                    },
                    headers={"Access-Control-Allow-Origin": "*"},
                )

        return await self._timed(request, call_next, method, path)

    async def _timed(self, request, call_next, method: str, path: str) -> Response:
        start = time.perf_counter()
        METRICS.in_flight += 1
        try:
            response = await call_next(request)
        finally:
            METRICS.in_flight -= 1
        ms = (time.perf_counter() - start) * 1000.0
        METRICS.observe(method, path, response.status_code, ms)
        response.headers["X-Response-Time-ms"] = f"{ms:.1f}"
        return response
