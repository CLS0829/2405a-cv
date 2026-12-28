"""运行监控存储：接口调用、模型推理、异常三类记录落 SQLite。

复用 src.common.db 的连接与锁；监控写入失败不得影响主业务，
因此中间件调用处会捕获并吞掉监控自身异常（仅打印）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..common import db

_INITED_CONN = None


def init_monitor_tables() -> None:
    global _INITED_CONN
    c = db.get_conn()
    # 连接变化（如测试切换临时库）时在新库重新建表；同一生产连接只建一次。
    if _INITED_CONN == id(c):
        return
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS api_call_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            method TEXT,
            path TEXT,
            route_pattern TEXT,
            status_code INTEGER,
            duration_ms REAL,
            task_id TEXT,
            client_ip TEXT,
            created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_call_created ON api_call_logs(created_at);
        CREATE INDEX IF NOT EXISTS idx_call_path ON api_call_logs(path);

        CREATE TABLE IF NOT EXISTS inference_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            domain TEXT,
            model_name TEXT,
            model_version TEXT,
            latency_ms REAL,
            status TEXT,
            detail_json TEXT,
            created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_inf_created ON inference_logs(created_at);
        CREATE INDEX IF NOT EXISTS idx_inf_domain ON inference_logs(domain);

        CREATE TABLE IF NOT EXISTS error_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            source TEXT,
            level TEXT,
            message TEXT,
            path TEXT,
            created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_err_created ON error_logs(created_at);
        """
    )
    c.commit()
    _INITED_CONN = id(c)


def log_api_call(*, request_id: str, method: str, path: str,
                 route_pattern: str = "", status_code: int, duration_ms: float,
                 task_id: str = "", client_ip: str = "") -> int:
    init_monitor_tables()
    return db.insert("api_call_logs", {
        "request_id": request_id, "method": method, "path": path,
        "route_pattern": route_pattern, "status_code": int(status_code),
        "duration_ms": round(float(duration_ms), 2), "task_id": task_id or "",
        "client_ip": client_ip or "", "created_at": db.now(),
    })


def log_inference(*, request_id: str = "", domain: str = "",
                  model_name: str = "", model_version: str = "",
                  latency_ms: float = 0.0, status: str = "ok",
                  detail: Optional[Dict[str, Any]] = None) -> int:
    init_monitor_tables()
    return db.insert("inference_logs", {
        "request_id": request_id, "domain": domain,
        "model_name": model_name, "model_version": model_version,
        "latency_ms": round(float(latency_ms or 0.0), 2),
        "status": status, "detail_json": detail or {},
        "created_at": db.now(),
    })


def log_error(*, request_id: str = "", source: str = "api",
              level: str = "ERROR", message: str = "", path: str = "") -> int:
    init_monitor_tables()
    return db.insert("error_logs", {
        "request_id": request_id, "source": source, "level": level,
        "message": (message or "")[:2000], "path": path,
        "created_at": db.now(),
    })


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((q / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


def overview(limit_recent: int = 20) -> Dict[str, Any]:
    """聚合监控看板所需指标（教学单机规模，直接取最近记录在内存统计）。"""
    init_monitor_tables()
    calls = db.query(
        "SELECT * FROM api_call_logs ORDER BY id DESC LIMIT 5000")
    infs = db.query(
        "SELECT * FROM inference_logs ORDER BY id DESC LIMIT 5000")
    errs = db.query(
        "SELECT * FROM error_logs ORDER BY id DESC LIMIT 500")

    total = len(calls)
    status_5xx = sum(1 for r in calls if int(r.get("status_code") or 0) >= 500)
    status_4xx = sum(1 for r in calls
                     if 400 <= int(r.get("status_code") or 0) < 500)
    durations = [float(r["duration_ms"]) for r in calls if r.get("duration_ms") is not None]

    by_domain: Dict[str, Dict[str, Any]] = {}
    for r in infs:
        d = r.get("domain") or "unknown"
        bucket = by_domain.setdefault(d, {"count": 0, "error": 0, "latencies": []})
        bucket["count"] += 1
        if r.get("status") not in ("ok", "success", "200"):
            bucket["error"] += 1
        if r.get("latency_ms") is not None:
            bucket["latencies"].append(float(r["latency_ms"]))
    domain_stats = {}
    for d, b in by_domain.items():
        lats = b["latencies"]
        domain_stats[d] = {
            "count": b["count"], "error": b["error"],
            "latency_mean_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
            "latency_p95_ms": _percentile(lats, 95),
        }

    return {
        "generated_at": db.now(),
        "window": "recent up to 5000 calls / 5000 inferences",
        "calls": {
            "total": total,
            "error_5xx": status_5xx,
            "client_4xx": status_4xx,
            "error_rate": round(status_5xx / total, 4) if total else 0.0,
            "latency_mean_ms": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "latency_p95_ms": _percentile(durations, 95),
        },
        "inferences": {"total": len(infs), "by_domain": domain_stats},
        "errors": {"total_recent": len(errs)},
        "recent_calls": list(reversed(calls[:limit_recent])),
        "recent_inferences": list(reversed(infs[:limit_recent])),
        "recent_errors": list(reversed(errs[:limit_recent])),
    }


def recent(table: str, limit: int = 50) -> List[Dict[str, Any]]:
    if table not in {"api_call_logs", "inference_logs", "error_logs"}:
        raise ValueError("bad table")
    init_monitor_tables()
    return db.query(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (int(limit),))
