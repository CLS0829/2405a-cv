"""工单05 API：运行监控、Badcase 复核闭环、模型迭代结果。

通过 main.py 的 app.include_router 挂载，路径统一 /api/v1。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..common.paths import PROJECT_ROOT, REPORTS_DIR
from ..monitor import storage as monitor
from ..quality import badcase_store as bc

router = APIRouter(prefix="/api/v1", tags=["wo05"])

EVAL_JSON = REPORTS_DIR / "eval" / "wo05_optimization.json"
FIXED_MANIFEST = PROJECT_ROOT / "datasets" / "fixed_eval" / "D03_test_clean_v1.json"


# ---------------- 监控 ----------------

@router.get("/monitor/overview")
def monitor_overview():
    return monitor.overview()


@router.get("/monitor/calls")
def monitor_calls(limit: int = 50):
    return {"items": monitor.recent("api_call_logs", min(int(limit), 200))}


@router.get("/monitor/inferences")
def monitor_inferences(limit: int = 50):
    return {"items": monitor.recent("inference_logs", min(int(limit), 200))}


@router.get("/monitor/errors")
def monitor_errors(limit: int = 50):
    return {"items": monitor.recent("error_logs", min(int(limit), 200))}


@router.get("/monitor/services")
def monitor_services():
    """核心依赖实时状态：数据库 + 各模型权重是否就位（不实际加载大模型）。"""
    from ..common import db
    services = []
    try:
        db.get_conn().execute("SELECT 1").fetchone()
        services.append({"name": "SQLite/业务库", "status": "up"})
    except Exception as e:  # noqa: BLE001
        services.append({"name": "SQLite/业务库", "status": "down", "detail": str(e)})

    # 各域真实权重位置，口径与对应推理封装一致；只判断文件是否存在，不加载大模型。
    # D01 训练产物在 experiments/runs（不入库），D04 音频权重在 models/audio（目录名不含 D04）。
    weight_patterns = {
        "D01 YOLO": ["experiments/runs/d01/*/weights/best.pt"],
        "D02 PatchCore": ["models/D02_MVTec/*/memory_bank.pt"],
        "D03 分类": ["models/D03_Casting/resnet18-d03-*.pt"],
        "D04 音频": ["models/audio/*.pt"],
    }
    for label, patterns in weight_patterns.items():
        hits = []
        for pat in patterns:
            hits.extend(p for p in PROJECT_ROOT.glob(pat) if p.is_file())
        hits = sorted(set(hits), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            latest = hits[0]
            services.append({
                "name": label, "status": "weight_present",
                "path": str(latest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "weights": len(hits),
            })
        else:
            services.append({"name": label, "status": "weight_missing", "path": ""})
    return {"services": services}


# ---------------- Badcase ----------------

class TicketIn(BaseModel):
    dataset_id: str = ""
    case_id: str
    input_path: str = ""
    problem_category: str = "视觉检测"
    problem_type: str = ""
    model_version: str = ""
    prediction: dict = Field(default_factory=dict)
    dataset_label: str = ""
    root_cause: str = ""
    improvement: str = ""
    status: str = "pending"
    reviewer: str = ""
    review_note: str = ""


class ReviewIn(BaseModel):
    human_label: str = ""
    human_decision: str = ""
    root_cause: str = ""
    improvement: str = ""
    status: str = "confirmed"
    reviewer: str = "曹力升"
    review_note: str = ""


class ImportD03In(BaseModel):
    csv_path: Optional[str] = None
    model_version: str = "resnet18-d03-v0.1.0"
    limit: int = 50


@router.get("/badcase-tickets/stats")
def ticket_stats():
    return bc.stats()


@router.post("/badcase-tickets/import-d03")
def import_d03(body: ImportD03In):
    csv_path = body.csv_path or str(
        REPORTS_DIR / "eval" / "wo05_badcases_after.csv")
    try:
        return bc.import_d03_error_csv(csv_path, body.model_version, body.limit)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/badcase-tickets")
def list_tickets(category: str = "", status: str = "", dataset_id: str = "",
                 limit: int = 200):
    return {"items": bc.list_tickets(
        category=category, status=status, dataset_id=dataset_id, limit=limit)}


@router.post("/badcase-tickets")
def create_ticket(body: TicketIn):
    if body.problem_category not in bc.CATEGORIES:
        raise HTTPException(status_code=422,
                            detail=f"问题类别须为 {bc.CATEGORIES}")
    return bc.create_ticket(body.model_dump())


@router.get("/badcase-tickets/{ticket_id}")
def get_ticket(ticket_id: str):
    t = bc.get_ticket(ticket_id)
    if not t:
        raise HTTPException(status_code=404, detail="ticket not found")
    return t


@router.put("/badcase-tickets/{ticket_id}/review")
def review_ticket(ticket_id: str, body: ReviewIn):
    try:
        t = bc.review_ticket(ticket_id, **body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not t:
        raise HTTPException(status_code=404, detail="ticket not found")
    return t


@router.get("/badcase-tickets/{ticket_id}/media")
def ticket_media(ticket_id: str):
    t = bc.get_ticket(ticket_id)
    if not t or not t.get("input_path"):
        raise HTTPException(status_code=404, detail="no media")
    rel = t["input_path"]
    p = (PROJECT_ROOT / rel).resolve()
    root = PROJECT_ROOT.resolve()
    if root not in p.parents and p != root:
        raise HTTPException(status_code=403, detail="path outside project")
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail=f"file missing: {rel}")
    return FileResponse(str(p))


# ---------------- 模型迭代 ----------------

@router.get("/iteration/d03")
def iteration_d03():
    if not EVAL_JSON.exists():
        raise HTTPException(status_code=404,
                            detail="迭代结果尚未生成，请先运行 scripts/eval/run_d03_iteration.py")
    return json.loads(EVAL_JSON.read_text(encoding="utf-8"))


@router.get("/iteration/fixed-set")
def fixed_set():
    if not FIXED_MANIFEST.exists():
        raise HTTPException(status_code=404, detail="固定测试集清单尚未生成")
    data = json.loads(FIXED_MANIFEST.read_text(encoding="utf-8"))
    # 不把 651 条全量塞进响应，只回 meta；明细走 CSV 文件。
    return data.get("meta", {})
