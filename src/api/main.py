"""工业质检 MVP 统一后端（FastAPI）。

职责：
- 数据集/模型/Golden/Badcase/评测记录查询；
- 单样本（上传图片或服务器路径）与批量评测任务；
- SQLite 实验追溯：预测记录关联数据版本、模型版本、参数与任务；
- 统一错误结构：模型不存在 404、参数错误 422、推理异常落库并返回 failed（TC18~TC26）。

启动（项目根、yolo 环境）：
    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
然后浏览器打开 http://127.0.0.1:8000 （前端静态页）或 /docs 看接口。
"""
from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from ..common import db
from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import (DATA_VERSIONS_DIR, FRONTEND_DIR, GOLDEN_DIR,
                            PROJECT_ROOT, dataset_dir)
from ..vision.predict_d03 import D03Predictor, ModelNotFoundError
from .schemas import BatchTaskRequest, PathPredictRequest

logger = get_logger("api")

app = FastAPI(title="工业产品智能质检 MVP API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=False,
)

# 模型实例缓存，避免每次请求重新加载权重
_predictors: dict[str, D03Predictor] = {}
_predictor_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# 启动：建库 + 扫描已有数据清单/模型注册到 SQLite
# --------------------------------------------------------------------------- #
@app.on_event("startup")
def on_startup() -> None:
    db.init_db()
    _sync_datasets()
    _sync_models()
    logger.info("API 启动完成，数据库: %s", db.DB_PATH)


def _sync_datasets() -> None:
    names = {"D01": "DeepPCB", "D02": "MVTec AD", "D03": "Casting 铸件分类",
             "D04": "MIMII Pump 音频", "D05": "MIMII DUE 跨工况(选做)"}
    for did, name in names.items():
        manifest = None
        version = "v1.0"
        stats = {}
        for mf in sorted(DATA_VERSIONS_DIR.glob(f"{did}_manifest_*.json")):
            manifest = json.loads(mf.read_text(encoding="utf-8"))
            version = manifest.get("version", version)
            stats = manifest.get("stats", {})
        raw = dataset_dir(did) / "raw"
        has_raw = raw.exists() and any(raw.rglob("*"))
        status = "ready" if manifest else ("raw_present" if has_raw else "no_data")
        db.upsert("datasets", "dataset_id", did, {
            "version": version, "name": name, "status": status,
            "stats_json": stats, "updated_at": db.now(),
        })


def _sync_models() -> None:
    for reg in PROJECT_ROOT.glob("models/*/registry.jsonl"):
        dataset_id = reg.parent.name.split("_")[0]
        for line in reg.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            mv = rec.get("model_version")
            meta = {}
            # 尝试从对应实验目录补全参数
            db.upsert("models", "model_version", mv, {
                "dataset_id": dataset_id,
                "model_name": mv.split("-")[0],
                "weights": rec.get("weights", ""),
                "params_json": meta,
                "metrics_json": {"best_val_f1": rec.get("best_val_f1")},
                "git_commit": rec.get("git_commit", ""),
                "created_at": rec.get("created_at", db.now()),
            })


def _get_predictor(model_version: Optional[str]) -> D03Predictor:
    key = model_version or "__latest__"
    with _predictor_lock:
        if key not in _predictors:
            _predictors[key] = D03Predictor(model_version=model_version)
        return _predictors[key]


# --------------------------------------------------------------------------- #
# 基础查询
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    return {"status": "ok", "time": db.now()}


@app.get("/api/datasets")
def list_datasets():
    return db.query("SELECT * FROM datasets ORDER BY dataset_id")


@app.get("/api/models")
def list_models(dataset_id: Optional[str] = None):
    if dataset_id:
        return db.query("SELECT * FROM models WHERE dataset_id=? ORDER BY created_at DESC",
                        (dataset_id,))
    return db.query("SELECT * FROM models ORDER BY created_at DESC")


@app.get("/api/golden/{dataset_id}")
def golden_summary(dataset_id: str):
    vf = GOLDEN_DIR / "versions" / f"{dataset_id}_v1.0.json"
    if not vf.exists():
        raise HTTPException(404, f"{dataset_id} Golden Set 尚未构建")
    meta = json.loads(vf.read_text(encoding="utf-8"))
    cases_file = GOLDEN_DIR / f"{dataset_id}_Casting" / "cases.jsonl"
    cases = []
    if cases_file.exists():
        cases = [json.loads(x) for x in cases_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {"meta": meta, "cases": cases[:200], "total": len(cases)}


@app.get("/api/badcases")
def list_badcases(dataset_id: Optional[str] = None, limit: int = 100):
    if dataset_id:
        return db.query(
            "SELECT * FROM badcases WHERE dataset_id=? ORDER BY id DESC LIMIT ?",
            (dataset_id, limit))
    return db.query("SELECT * FROM badcases ORDER BY id DESC LIMIT ?", (limit,))


@app.get("/api/evaluations")
def list_evaluations(dataset_id: Optional[str] = None):
    if dataset_id:
        return db.query("SELECT * FROM evaluations WHERE dataset_id=? ORDER BY created_at DESC",
                        (dataset_id,))
    return db.query("SELECT * FROM evaluations ORDER BY created_at DESC")


@app.get("/api/predictions")
def trace_predictions(case_id: Optional[str] = None, model_version: Optional[str] = None,
                      limit: int = 100):
    """结果追溯（TC22）：预测记录 + 模型参数/git + 任务状态关联返回。"""
    sql = """
        SELECT p.*, m.params_json AS model_params, m.git_commit,
               t.status AS task_status, t.params_json AS task_params
        FROM predictions p
        LEFT JOIN models m ON m.model_version = p.model_version
        LEFT JOIN tasks t ON t.task_id = p.task_id
        WHERE 1=1
    """
    args: list = []
    if case_id:
        sql += " AND p.case_id=?"; args.append(case_id)
    if model_version:
        sql += " AND p.model_version=?"; args.append(model_version)
    sql += " ORDER BY p.id DESC LIMIT ?"; args.append(limit)
    return db.query(sql, tuple(args))


# --------------------------------------------------------------------------- #
# 单样本推理：上传文件 或 JSON 路径
# --------------------------------------------------------------------------- #
def _record_prediction(dataset_id: str, case_id: Optional[str], input_path: str,
                       output: dict, task_id: Optional[str] = None,
                       ground_truth=None) -> None:
    db.insert("predictions", {
        "task_id": task_id, "case_id": case_id, "dataset_id": dataset_id,
        "input_path": input_path,
        "ground_truth_json": ground_truth or {},
        "output_json": output,
        "model_version": output.get("model_version"),
        "latency_ms": output.get("latency_ms"),
        "created_at": db.now(),
    })


@app.post("/api/predict")
async def predict_upload(dataset_id: str = "D03",
                         file: UploadFile = File(...),
                         case_id: Optional[str] = None):
    if dataset_id != "D03":
        raise HTTPException(501, f"{dataset_id} 基线尚未接入本接口（当前样板仅 D03）")
    try:
        img = Image.open(file.file)
        predictor = _get_predictor(None)
        output = predictor.predict_pil(img)
        output["input_path"] = file.filename
        _record_prediction("D03", case_id, file.filename, output)
        return output
    except ModelNotFoundError as e:
        logger.warning("模型不存在: %s", e)
        raise HTTPException(404, str(e))
    except Exception as e:  # 推理异常不使服务崩溃，记录并返回 500（TC26）
        logger.exception("上传推理失败")
        raise HTTPException(500, f"推理失败: {repr(e)[:200]}")


@app.post("/api/predict/path")
def predict_by_path(req: PathPredictRequest):
    if req.dataset_id != "D03":
        raise HTTPException(501, f"{req.dataset_id} 基线尚未接入本接口")
    try:
        predictor = _get_predictor(None)
        output = predictor.predict_path(req.input_path)
        gt = _lookup_ground_truth(req.case_id, req.input_path)
        _record_prediction("D03", req.case_id, req.input_path, output, ground_truth=gt)
        return output
    except ModelNotFoundError as e:
        raise HTTPException(404, str(e))
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("路径推理失败")
        raise HTTPException(500, f"推理失败: {repr(e)[:200]}")


def _lookup_ground_truth(case_id: Optional[str], input_path: str):
    try:
        cases_file = GOLDEN_DIR / "D03_Casting" / "cases.jsonl"
        if cases_file.exists():
            for line in cases_file.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                if (case_id and c["case_id"] == case_id) or c["input_path"] == input_path:
                    return c.get("ground_truth", {})
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- #
# 批量评测任务（后台线程）
# --------------------------------------------------------------------------- #
@app.post("/api/tasks", response_model=dict)
def create_task(req: BatchTaskRequest):
    task_id = uuid.uuid4().hex[:12]
    db.upsert("tasks", "task_id", task_id, {
        "task_type": "batch_evaluate", "dataset_id": req.dataset_id,
        "model_version": req.model_version or "", "status": "pending",
        "params_json": {"source": req.source, **req.params},
        "result_json": {}, "error": "",
        "created_at": db.now(), "updated_at": db.now(),
    })
    thread = threading.Thread(target=_run_batch, args=(task_id, req.dataset_id,
                                                        req.model_version, req.source),
                              daemon=True)
    thread.start()
    return {"task_id": task_id, "status": "pending", "message": "批量评测任务已创建"}


def _run_batch(task_id: str, dataset_id: str, model_version: Optional[str], source: str):
    db.update_task(task_id, "running")
    try:
        if dataset_id != "D03":
            raise NotImplementedError(f"{dataset_id} 批量评测将在对应基线接入后开放")
        from src.evaluation.evaluate_d03 import evaluate
        result = evaluate(source=source, model_version=model_version)
        db.upsert("evaluations", "eval_id", result["run_id"], {
            "dataset_id": "D03", "model_version": result["model_version"],
            "source": source, "metrics_json": result["metrics"],
            "predictions_csv": result["predictions_csv"],
            "report_path": result["report_path"], "created_at": db.now(),
        })
        # Badcase 入库
        bc_file = PROJECT_ROOT / "badcases" / "D03" / "badcase_records.jsonl"
        if bc_file.exists():
            for line in bc_file.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    if r.get("model_version") == result["model_version"]:
                        db.upsert("badcases", "badcase_id", r["badcase_id"], {
                            "dataset_id": "D03", "case_id": r["case_id"],
                            "problem_type": r["problem_type"],
                            "model_version": r["model_version"],
                            "record_json": r, "created_at": r["created_at"],
                        })
                except json.JSONDecodeError:
                    continue
        db.update_task(task_id, "success", result=result)
    except ModelNotFoundError as e:
        logger.warning("任务 %s 模型缺失: %s", task_id, e)
        db.update_task(task_id, "failed", error=f"MODEL_NOT_FOUND: {e}")
    except Exception as e:
        logger.exception("批量任务 %s 失败", task_id)
        db.update_task(task_id, "failed", error=repr(e)[:500])


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str):
    rows = db.query("SELECT * FROM tasks WHERE task_id=?", (task_id,))
    if not rows:
        raise HTTPException(404, f"任务不存在: {task_id}")
    return rows[0]


# --------------------------------------------------------------------------- #
# 前端静态页（最后挂载，避免覆盖 /api）
# --------------------------------------------------------------------------- #
if FRONTEND_DIR.exists() and any(FRONTEND_DIR.iterdir()):
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
