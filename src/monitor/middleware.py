"""工单05-01 监控中间件：接口调用记录、异常记录、推理记录自动提取。

- 只记录 /api 业务请求，跳过健康探针/静态资源，避免轮询刷库；
- 不读取请求体（避免影响文件上传），仅对 JSON 推理响应做一次安全解析；
- 监控落库任何异常都被吞掉并打印，绝不影响主业务响应。
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from . import storage

# 高频探针/文档不进调用明细表（指标中间件仍在 /metrics 聚合全量）。
SKIP_PREFIXES = ("/api/health", "/api/ready", "/metrics", "/docs",
                 "/openapi.json", "/favicon")

# 需要提取“模型推理记录”的路径关键字。
INFER_HINTS = {
    "vision": ("/api/v1/vision/", "/api/d01/detect", "/api/predict"),
    "audio": ("/api/v1/audio/",),
    "fusion": ("/api/v1/fusion/",),
    "diagnosis": ("/api/v1/diagnosis/",),
}


def infer_domain(path: str) -> str:
    for domain, prefixes in INFER_HINTS.items():
        if any(p in path for p in prefixes):
            return domain
    return ""


def _dig(d: Dict[str, Any], *keys: str) -> Any:
    """在嵌套 dict 里按候选键找第一个非空值。"""
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def extract_inference_info(path: str, payload: Any) -> Optional[Dict[str, Any]]:
    """从推理 JSON 响应中提取模型名/版本/耗时/状态。纯函数，便于单测。"""
    domain = infer_domain(path)
    if not domain or not isinstance(payload, dict):
        return None

    # 统一视觉响应把业务字段放在 result 里；其余端点多在顶层。
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    src = {**payload, **result}

    model_version = _dig(src, "model_version", "modelVersion") or ""
    latency = _dig(src, "latency_ms", "latency", "inference_ms", "elapsed_ms") or 0.0
    status = _dig(src, "status", "decision", "label") or "ok"

    model_name = {
        "vision": "vision-unified",
        "audio": "audio-ae/cnn",
        "fusion": "fusion-rules",
        "diagnosis": "diagnosis-engine",
    }.get(domain, domain)

    # 数据集/缺陷摘要放进 detail，便于看板展开。
    detail: Dict[str, Any] = {"path": path}
    for k in ("dataset_id", "case_id", "decision", "final_status", "label",
              "anomaly_score", "threshold_used"):
        v = src.get(k)
        if v is not None:
            detail[k] = v
    if "defects" in src and isinstance(src["defects"], list):
        detail["defect_count"] = len(src["defects"])

    return {
        "domain": domain,
        "model_name": model_name,
        "model_version": str(model_version),
        "latency_ms": float(latency or 0.0),
        "status": str(status),
        "detail": detail,
    }


class MonitorMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api") or any(path.startswith(p) for p in SKIP_PREFIXES):
            return await call_next(request)

        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        status_code = 500
        response = None
        exc: Optional[Exception] = None
        body_bytes = b""

        try:
            response = await call_next(request)
            status_code = response.status_code

            # 仅对推理类 JSON 响应读取 body 以提取模型信息，读完立即回放。
            if (request.method.upper() == "POST"
                    and infer_domain(path)
                    and "application/json" in response.headers.get("content-type", "")):
                async for chunk in response.body_iterator:
                    body_bytes += chunk
                info = None
                try:
                    info = extract_inference_info(path, json.loads(body_bytes.decode("utf-8")))
                except Exception:
                    info = None

                async def _replay():
                    yield body_bytes

                response.body_iterator = _replay()
                if info:
                    try:
                        storage.log_inference(request_id=request_id, **info)
                    except Exception:
                        pass
            return response
        except Exception as e:  # noqa: BLE001 - 记录后继续抛出，交由上层异常处理
            exc = e
            try:
                storage.log_error(
                    request_id=request_id, source="middleware",
                    level="ERROR", message=f"{type(e).__name__}: {e}", path=path)
            except Exception:
                pass
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            route_pattern = ""
            try:
                route = request.scope.get("route")
                route_pattern = getattr(route, "path", "") or ""
            except Exception:
                route_pattern = ""
            try:
                storage.log_api_call(
                    request_id=request_id,
                    method=request.method,
                    path=path,
                    route_pattern=route_pattern,
                    status_code=status_code if not exc else 500,
                    duration_ms=duration_ms,
                    client_ip=(request.client.host if request.client else ""),
                )
                if not exc and status_code >= 500:
                    storage.log_error(
                        request_id=request_id, source="api",
                        level="ERROR", message=f"HTTP {status_code}", path=path)
            except Exception:
                pass
            if response is not None:
                try:
                    response.headers["X-Request-ID"] = request_id
                except Exception:
                    pass
