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

import csv
import io
import json
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ..common import db, settings
from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import (BADCASES_DIR, DATASETS_DIR, DATA_VERSIONS_DIR,
                            EXPERIMENTS_DIR, FRONTEND_DIR, GOLDEN_DIR,
                            REPORTS_DIR, MODELS_DIR, PROJECT_ROOT, dataset_dir, ensure_dir)
from ..evaluation.d01_fp_review import (
    VERDICTS as D01_FP_VERDICTS,
    ReviewStore as D01FPReviewStore,
    ReviewValidationError as D01ReviewValidationError,
    aggregate_images as aggregate_d01_fp_images,
    boxes_of_image as boxes_of_d01_image,
    load_boxes as load_d01_template_boxes,
    valid_image_id as valid_d01_image_id,
)
from ..vision.d02_dataset import overlay_heatmap, resolve_path as d02_resolve_path
from ..vision.patchcore_d02 import D02Predictor, ModelNotFoundError as D02ModelNotFound
from ..vision.predict_d03 import D03Predictor, ModelNotFoundError
from ..vision.predict_d01 import (D01Detector, D01ModelNotFound,
                                  MODEL_VERSION as D01_MODEL_VERSION)
from ..schemas.visual_contract import (
    VisualInspectionResponse,
    visual_from_d01,
    visual_from_d02,
    visual_from_d03,
)
from ..fusion import (
    RULE_VERSION as FUSION_RULE_VERSION,
    MODALITIES as FUSION_MODALITIES,
    QUALITY_STATUSES as FUSION_QUALITY_STATUSES,
    FusionRequest as FusionDecisionRequest,
    FusionResponse as FusionDecisionResponse,
    fuse as fuse_modalities,
    FusionError,
    ProductMismatchError,
    InvalidPairingError,
)
from ..fusion.schema import DEFAULT_LOW_CONF_THRESHOLD
from ..diagnosis import build_report, GATE_VERSION as DIAG_GATE_VERSION
from ..diagnosis.report_html import render_html as render_diagnosis_html
from ..diagnosis.gating import AUTO_THRESHOLD as DIAG_AUTO_THRESHOLD, REVIEW_THRESHOLD as DIAG_REVIEW_THRESHOLD
from ..audio.inference import AudioPredictor, get_predictor
from ..audio.features import AudioLoadError, load_waveform, fix_length
from ..audio.dataset import load_manifest
from ..audio import visualization as audio_viz
from .schemas import BatchTaskRequest, PathPredictRequest
from .deploy_middleware import DeployMiddleware, METRICS
from ..monitor.middleware import MonitorMiddleware
from ..monitor import storage as monitor_storage
from ..quality import badcase_store
from .wo05_router import router as wo05_router

logger = get_logger("api")

app = FastAPI(title="工业产品智能质检 MVP API", version=settings.APP_VERSION)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=False,
)
# 工单04：可选 RBAC + 请求指标（鉴权由 QC_AUTH_ENABLED 控制，默认关闭）。
app.add_middleware(DeployMiddleware)
# 工单05：接口调用/推理/异常落库记录。
app.add_middleware(MonitorMiddleware)
app.include_router(wo05_router)

# 模型实例缓存，避免每次请求重新加载权重（D03/D02 分别惰性加载）
_predictors: dict[str, Any] = {}
_predictor_lock = threading.Lock()

# Golden 数据集编号 -> 目录名（与 versions/*.json 的 golden_set 互为兜底）
GOLDEN_SUBDIRS = {"D03": "D03_Casting", "D02": "D02_MVTecAD"}
_D02_CFG = load_config("d02_mvtec.yaml")
D02_CATEGORIES = list(_D02_CFG["dataset"]["categories"])


# --------------------------------------------------------------------------- #
# 启动：建库 + 扫描已有数据清单/模型注册到 SQLite
# --------------------------------------------------------------------------- #
@app.on_event("startup")
def on_startup() -> None:
    db.init_db()
    monitor_storage.init_monitor_tables()
    badcase_store.init_table()
    _sync_datasets()
    _sync_models()
    _sync_evaluations()
    _sync_badcases()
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
        # 仅当存在 .gitkeep 之外的真实文件时才算“有原始数据”
        has_raw = raw.exists() and any(
            p.is_file() and p.name != ".gitkeep" for p in raw.rglob("*"))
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


_RUN_RE = re.compile(r"^(D0[1-9])_(test_clean|test|golden)_(.+?)_(\d{8}_\d{6})$")
METRICS_DIR = REPORTS_DIR / "metrics"
PRED_DIR = EXPERIMENTS_DIR / "predictions"


def _parse_run_stem(stem: str):
    """从 {D0x}_{source}_{model_version}_{YYYYMMDD_HHMMSS} 文件名解析四段。"""
    m = _RUN_RE.match(stem)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), m.group(4)


def _sync_evaluations() -> None:
    """把 CLI/批量评测落盘的 metrics JSON 幂等同步到 evaluations 表（D02/D03 通用）。"""
    if not METRICS_DIR.exists():
        return
    for mf in sorted(METRICS_DIR.glob("D0*_*.json")):
        parsed = _parse_run_stem(mf.stem)
        if not parsed:
            continue
        dataset_id, source, model_version, run_id = parsed
        try:
            metrics = json.loads(mf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        report_rel = f"reports/{dataset_id}_evaluation_{source}_{model_version}_{run_id}.md"
        pred_rel = (f"experiments/predictions/"
                    f"{dataset_id}_{source}_{model_version}_{run_id}.csv")
        if not (PROJECT_ROOT / report_rel).exists():
            report_rel = ""
        if not (PROJECT_ROOT / pred_rel).exists():
            pred_rel = ""
        created = datetime.fromtimestamp(mf.stat().st_mtime).isoformat(timespec="seconds")
        db.upsert("evaluations", "eval_id", run_id, {
            "dataset_id": dataset_id, "model_version": model_version, "source": source,
            "metrics_json": metrics, "predictions_csv": pred_rel,
            "report_path": report_rel, "created_at": created,
        })


def _upsert_badcase(rec: dict) -> None:
    """按 (model_version, case_id, badcase_id) 复合业务键幂等写入 Badcase。"""
    mv = rec.get("model_version", "")
    cid = rec.get("case_id", "")
    bid = rec.get("badcase_id", "")
    created = rec.get("created_at", db.now())
    problem_type = rec.get("problem_type", "")
    existing = db.query(
        "SELECT id FROM badcases WHERE model_version=? AND case_id=? AND badcase_id=?",
        (mv, cid, bid))
    conn = db.get_conn()
    if existing:
        conn.execute(
            "UPDATE badcases SET problem_type=?, record_json=?, created_at=? WHERE id=?",
            (problem_type, json.dumps(rec, ensure_ascii=False), created,
             existing[0]["id"]))
    else:
        conn.execute(
            "INSERT INTO badcases (badcase_id,dataset_id,case_id,problem_type,"
            "model_version,record_json,created_at) VALUES (?,?,?,?,?,?,?)",
            (bid, rec.get("dataset_id", "D03"), cid, problem_type, mv,
             json.dumps(rec, ensure_ascii=False), created))
    conn.commit()


def _sync_badcases() -> None:
    """扫描 badcases/D0x/badcase_records.jsonl，按数据集幂等入库。"""
    for lib in sorted(BADCASES_DIR.glob("D0*/badcase_records.jsonl")):
        fallback_did = lib.parent.name  # D02 / D03
        for line in lib.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rec.setdefault("dataset_id", fallback_did)
                _upsert_badcase(rec)
            except json.JSONDecodeError:
                continue


def _get_predictor(model_version: Optional[str]) -> D03Predictor:
    key = "d03:" + (model_version or "__latest__")
    with _predictor_lock:
        if key not in _predictors:
            _predictors[key] = D03Predictor(model_version=model_version)
        return _predictors[key]


def _get_d02_predictor(model_version: Optional[str]) -> D02Predictor:
    key = "d02:" + (model_version or "__latest__")
    with _predictor_lock:
        if key not in _predictors:
            _predictors[key] = D02Predictor(model_version=model_version)
        return _predictors[key]


def _save_d02_heatmap(image: Image.Image, anomaly_map: np.ndarray) -> tuple[str, str]:
    """把热力叠加图存到 badcases/D02/api_runs（已挂 /art 只读静态目录）。

    返回 (项目相对路径, 可访问 URL)。
    """
    out_dir = ensure_dir(BADCASES_DIR / "D02" / "api_runs")
    name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    overlay_heatmap(image.convert("RGB"), anomaly_map).save(out_dir / name)
    rel = f"badcases/D02/api_runs/{name}"
    return rel, f"/art/{rel}"


def _validate_d02_category(category: Optional[str]) -> str:
    cat = category or (D02_CATEGORIES[0] if D02_CATEGORIES else "bottle")
    if cat not in D02_CATEGORIES:
        raise HTTPException(422, f"D02 类别非法：{cat}，可选 {D02_CATEGORIES}")
    return cat


# --------------------------------------------------------------------------- #
# 基础查询
# --------------------------------------------------------------------------- #
@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    """存活探针：进程能响应即可（不强制依赖库，避免探针因 DB 抖动被编排系统杀容器）。"""
    return {
        "status": "ok",
        "time": db.now(),
        "version": settings.APP_VERSION,
        "git_commit": settings.GIT_COMMIT,
        "uptime_seconds": round(time.time() - settings.START_TIME, 1),
    }


@app.get("/api/ready")
def ready():
    """就绪探针：数据库可查询、启动同步完成后才返回 200，供 Docker/Nginx 健康检查。"""
    try:
        db.query("SELECT 1")
        db_ok = True
        err = None
    except Exception as exc:  # noqa: BLE001 - 就绪检查需把任何 DB 异常转成 503
        db_ok = False
        err = str(exc)
    code = 200 if db_ok else 503
    return JSONResponse(
        status_code=code,
        content={
            "ready": db_ok,
            "time": db.now(),
            "checks": {"database": "ok" if db_ok else f"error: {err}"},
            "version": settings.APP_VERSION,
            "git_commit": settings.GIT_COMMIT,
        },
    )


@app.get("/api/version")
def version():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "git_commit": settings.GIT_COMMIT,
        "model_device": settings.MODEL_DEVICE,
        "auth_enabled": settings.AUTH_ENABLED,
        "time": db.now(),
    }


@app.get("/metrics")
def prometheus_metrics():
    """轻量 Prometheus 文本指标（工单04 运维监控；工单05 再接完整 Prometheus/Grafana）。"""
    return Response(content=METRICS.render_prometheus(),
                    media_type="text/plain; version=0.0.4; charset=utf-8")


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
    subdir = meta.get("golden_set") or GOLDEN_SUBDIRS.get(dataset_id)
    cases_file = GOLDEN_DIR / subdir / "cases.jsonl" if subdir else None
    cases = []
    if cases_file and cases_file.exists():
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
# 批量预测明细（评测落盘 CSV，可复算）—— 结果分析页
# --------------------------------------------------------------------------- #
@app.get("/api/prediction-files")
def list_prediction_files():
    if not PRED_DIR.exists():
        return []
    out = []
    for f in sorted(PRED_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        item = {
            "file": f.name,
            "size_kb": round(f.stat().st_size / 1024, 1),
            "mtime": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
        }
        parsed = _parse_run_stem(f.stem)
        if parsed:
            did, source, model_version, run_id = parsed
            item["dataset_id"] = did
            item["source"], item["model_version"], item["run_id"] = (
                source, model_version, run_id)
        out.append(item)
    return out


@app.get("/api/prediction-rows")
def prediction_rows(file: str, incorrect_only: bool = False, limit: int = 2000):
    # 只允许读取预测目录下的单层 CSV，杜绝路径穿越
    safe_name = Path(file).name
    if safe_name != file or not safe_name.lower().endswith(".csv"):
        raise HTTPException(400, "非法文件名")
    fp = PRED_DIR / safe_name
    if not fp.exists():
        raise HTTPException(404, f"预测文件不存在: {safe_name}")
    try:
        df = pd.read_csv(fp)
    except Exception as e:
        raise HTTPException(500, f"读取预测 CSV 失败: {e}")

    total = len(df)
    incorrect = 0
    if "correct" in df.columns:
        correct_str = df["correct"].astype(str).str.lower()
        incorrect = int((correct_str == "false").sum())
        if incorrect_only:
            df = df[correct_str == "false"]
    df = df.head(max(1, min(int(limit), 10000)))
    rows = json.loads(df.to_json(orient="records", force_ascii=False))
    return {"file": safe_name, "total": total, "incorrect": incorrect,
            "returned": len(rows), "rows": rows}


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
                         category: Optional[str] = None,
                         file: UploadFile = File(...),
                         case_id: Optional[str] = None):
    if dataset_id not in ("D03", "D02"):
        raise HTTPException(501, f"{dataset_id} 基线尚未接入本接口（当前支持 D03/D02）")
    try:
        img = Image.open(file.file)
        if dataset_id == "D03":
            output = _get_predictor(None).predict_pil(img)
        else:
            cat = _validate_d02_category(category)
            output, anomaly_map = _get_d02_predictor(None).predict_pil_with_map(img, cat)
            heat_rel, heat_url = _save_d02_heatmap(img, anomaly_map)
            output["heatmap_path"] = heat_rel
            output["heatmap_url"] = heat_url
        output["input_path"] = file.filename
        gt = _lookup_ground_truth(dataset_id, case_id, file.filename)
        _record_prediction(dataset_id, case_id, file.filename, output, ground_truth=gt)
        return output
    except HTTPException:
        raise
    except (ModelNotFoundError, D02ModelNotFound) as e:
        logger.warning("模型不存在: %s", e)
        raise HTTPException(404, str(e))
    except Exception as e:  # 推理异常不使服务崩溃，记录并返回 500（TC26）
        logger.exception("上传推理失败")
        raise HTTPException(500, f"推理失败: {repr(e)[:200]}")


@app.post("/api/predict/path")
def predict_by_path(req: PathPredictRequest):
    if req.dataset_id not in ("D03", "D02"):
        raise HTTPException(501, f"{req.dataset_id} 基线尚未接入本接口（当前支持 D03/D02）")
    try:
        if req.dataset_id == "D03":
            output = _get_predictor(None).predict_path(req.input_path)
        else:
            cat = _validate_d02_category(req.category)
            image_path = d02_resolve_path(req.input_path)
            if not image_path.exists():
                raise FileNotFoundError(f"输入图片不存在: {image_path}")
            with Image.open(image_path) as im:
                rgb = im.convert("RGB")
                output, anomaly_map = _get_d02_predictor(None).predict_pil_with_map(rgb, cat)
                heat_rel, heat_url = _save_d02_heatmap(rgb, anomaly_map)
            output["heatmap_path"] = heat_rel
            output["heatmap_url"] = heat_url
            output["input_path"] = req.input_path
        gt = _lookup_ground_truth(req.dataset_id, req.case_id, req.input_path)
        _record_prediction(req.dataset_id, req.case_id, req.input_path, output, ground_truth=gt)
        return output
    except HTTPException:
        raise
    except (ModelNotFoundError, D02ModelNotFound) as e:
        raise HTTPException(404, str(e))
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("路径推理失败")
        raise HTTPException(500, f"推理失败: {repr(e)[:200]}")


# --------------------------------------------------------------------------- #
# 工单03-1 D01 DeepPCB 检测：版本指标 / test 样例 / 上传或选样例真实推理
# --------------------------------------------------------------------------- #
_D01_TEST_CSV = dataset_dir("D01") / "splits" / "test.csv"
_d01_detector: Optional[D01Detector] = None


def _get_d01_detector() -> D01Detector:
    global _d01_detector
    if _d01_detector is None:
        with _predictor_lock:
            if _d01_detector is None:
                _d01_detector = D01Detector()
    return _d01_detector


def _d01_art_url(rel_path: str) -> str:
    """CSV 中 datasets/... 相对路径 -> /art/datasets 静态挂载 URL。"""
    p = str(rel_path).replace("\\", "/").lstrip("./")
    if p.startswith("datasets/"):
        p = p[len("datasets/"):]
    return "/art/datasets/" + p


def _read_d01_test_rows() -> list[dict]:
    if not _D01_TEST_CSV.exists():
        return []
    with _D01_TEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@app.get("/api/d01/metrics")
def d01_metrics():
    """D01 锁定 test 基线指标（训练后一次性评估落盘的 JSON）。"""
    f = REPORTS_DIR / "metrics" / "D01_yolov8n_latest.json"
    if not f.exists():
        return {"available": False}
    d = json.loads(f.read_text(encoding="utf-8"))
    return {
        "available": True,
        "created_at": d.get("created_at"),
        "model_version": d.get("version"),
        "split": d.get("split"),
        "test_metrics": d.get("test_metrics"),
    }


@app.get("/api/d01/experiments/e4")
def d01_e4_experiment():
    """E4 分辨率增强（640→960）离线对照指标。

    仅用于页面展示实验结论；在线检测仍使用 D01_yolov8n_latest.json 指向的
    640 基线权重，本接口不切换默认模型。
    """
    f = REPORTS_DIR / "metrics" / "D01_yolov8n_e4_960_latest.json"
    if not f.exists():
        return {"available": False}
    d = json.loads(f.read_text(encoding="utf-8"))
    return {
        "available": True,
        "version": d.get("version"),
        "created_at": d.get("created_at"),
        "evaluated_at": d.get("evaluated_at"),
        "eval_only": d.get("eval_only", False),
        "train_args": d.get("train_args"),
        "note": d.get("note"),
        "test_metrics": d.get("test_metrics"),
    }


@app.get("/api/d01/samples")
def d01_samples(limit: int = 12):
    """从锁定 test 集等距抽样若干张，供页面直接点选演示（不使用 train 图）。"""
    limit = max(1, min(int(limit), 60))
    rows = _read_d01_test_rows()
    step = max(1, len(rows) // limit)
    picked = rows[::step][:limit]
    return {
        "total": len(rows),
        "samples": [
            {
                "image_id": r["image_id"],
                "url": _d01_art_url(r["path"]),
                "width": int(r.get("width") or 640),
                "height": int(r.get("height") or 640),
                "n_boxes": int(r.get("n_boxes") or 0),
                "class_names": r.get("class_names", ""),
            }
            for r in picked
        ],
    }


def _validate_d01_conf(conf: float) -> None:
    if not (0.05 <= conf <= 0.95):
        raise HTTPException(400, "conf 需在 0.05~0.95 之间")


def _d01_detect_pil(img: Image.Image, conf: float) -> dict:
    _validate_d01_conf(conf)
    detector = _get_d01_detector()
    with _predictor_lock:
        return detector.predict_pil(img, conf=conf)


@app.post("/api/d01/detect")
async def d01_detect_upload(conf: float = Form(0.25),
                            file: UploadFile = File(...)):
    _validate_d01_conf(conf)
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        rgb = img.convert("RGB")
    except Exception:
        raise HTTPException(400, "上传内容无法解析为有效图片（损坏或格式不支持）。")
    try:
        return _d01_detect_pil(rgb, conf)
    except D01ModelNotFound as e:
        raise HTTPException(404, str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("D01 上传推理失败")
        raise HTTPException(500, f"D01 推理失败: {repr(e)[:200]}")


@app.post("/api/d01/detect/sample")
def d01_detect_sample(image_id: str = Form(...), conf: float = Form(0.25)):
    """按 image_id 对锁定 test 集中的图片推理；路径只由服务端 CSV 解析。"""
    _validate_d01_conf(conf)
    rows = _read_d01_test_rows()
    row = next((r for r in rows if r["image_id"] == image_id), None)
    if row is None:
        raise HTTPException(404, f"test 集中找不到 image_id={image_id}")

    img_path = (PROJECT_ROOT / row["path"]).resolve()
    ds_root = dataset_dir("D01").resolve()
    if ds_root not in img_path.parents or not img_path.exists():
        raise HTTPException(400, "样例图片路径非法或文件缺失。")
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        return _d01_detect_pil(rgb, conf)
    except D01ModelNotFound as e:
        raise HTTPException(404, str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("D01 样例推理失败")
        raise HTTPException(500, f"D01 推理失败: {repr(e)[:200]}")


# --------------------------------------------------------------------------- #
# 工单03-1 D01 误检模板差分：人工复核网页 API
# 只读取模板差分产物并持久化“真人”判定；启发式分数不自动改标签/不触发重训。
# --------------------------------------------------------------------------- #
_D01_FP_ANALYSIS = REPORTS_DIR / "analysis" / "d01_template_diff_latest.json"
_D01_FP_REVIEWS = REPORTS_DIR / "analysis" / "d01_fp_reviews.json"
_D01_FP_FIG_DIR = REPORTS_DIR / "figures" / "d01_template_diff"
_D01_TEMPLATE_PRED_DIR = EXPERIMENTS_DIR / "predictions" / "d01"


class D01FPReviewIn(BaseModel):
    verdict: str
    note: str = ""
    reviewer: str = "人工复核"


def _d01_fp_resolve_csv(analysis: dict) -> Optional[Path]:
    """优先用汇总 JSON 记录的 CSV；失效时回退到预测目录下最新批次。"""
    raw = analysis.get("csv")
    if raw and Path(raw).exists():
        return Path(raw)
    files = sorted(_D01_TEMPLATE_PRED_DIR.glob("template_diff_*.csv"))
    return files[-1] if files else None


def _d01_fp_fig_url(image_id: str) -> Optional[str]:
    fig = _D01_FP_FIG_DIR / f"{image_id}_diff.jpg"
    if not fig.exists():
        return None
    return f"/art/reports/figures/d01_template_diff/{image_id}_diff.jpg"


def _d01_fp_load_batch() -> tuple[dict, Path, list[dict]]:
    if not _D01_FP_ANALYSIS.exists():
        raise FileNotFoundError("尚未生成模板差分汇总 JSON")
    analysis = json.loads(_D01_FP_ANALYSIS.read_text(encoding="utf-8"))
    csv_path = _d01_fp_resolve_csv(analysis)
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError("模板差分逐框 CSV 缺失")
    boxes = load_d01_template_boxes(csv_path)
    return analysis, csv_path, boxes


def _d01_fp_overview_dict() -> dict:
    try:
        analysis, csv_path, boxes = _d01_fp_load_batch()
    except FileNotFoundError as e:
        return {"available": False, "message": str(e)}

    images_map = aggregate_d01_fp_images(boxes)
    reviews = D01FPReviewStore(_D01_FP_REVIEWS).load()["reviews"]
    items: list[dict] = []
    for image_id, summary in images_map.items():
        summary["image_id"] = image_id
        summary["fig_url"] = _d01_fp_fig_url(image_id)
        summary["review"] = reviews.get(image_id)
        items.append(summary)
    # FP 框多的图优先复核
    items.sort(key=lambda x: (-x["counts"]["fp"], x["image_id"]))

    return {
        "available": True,
        "verdicts": D01_FP_VERDICTS,
        "batch": {
            "created_at": analysis.get("created_at"),
            "conf": analysis.get("conf"),
            "iou": analysis.get("iou"),
            "n_images": analysis.get("n_images"),
            "note": analysis.get("note"),
            "groups": analysis.get("groups"),
            "csv_name": csv_path.name,
        },
        "images": items,
        "progress": D01FPReviewStore(_D01_FP_REVIEWS).progress(list(images_map)),
    }


@app.get("/api/d01/fp-review")
def d01_fp_review_overview():
    """复核批次总览：逐图计数/中位数/Top FP/已有结论 + 进度。"""
    return _d01_fp_overview_dict()


@app.get("/api/d01/fp-review/{image_id}")
def d01_fp_review_detail(image_id: str):
    if not valid_d01_image_id(image_id):
        raise HTTPException(400, "非法 image_id")
    try:
        _, _, boxes = _d01_fp_load_batch()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    rows = boxes_of_d01_image(boxes, image_id)
    if not rows:
        raise HTTPException(404, f"当前差分批次中没有该图: {image_id}")
    summary = aggregate_d01_fp_images(rows).get(image_id)
    return {
        "image_id": image_id,
        "fig_url": _d01_fp_fig_url(image_id),
        "summary": summary,
        "boxes": rows,
        "review": D01FPReviewStore(_D01_FP_REVIEWS).get(image_id),
        "verdicts": D01_FP_VERDICTS,
    }


@app.put("/api/d01/fp-review/{image_id}")
def d01_fp_review_save(image_id: str, body: D01FPReviewIn):
    """保存真人复核结论（只写复核 JSON，不改标签、不触发训练）。"""
    if not valid_d01_image_id(image_id):
        raise HTTPException(400, "非法 image_id")
    overview = _d01_fp_overview_dict()
    if not overview.get("available"):
        raise HTTPException(409, overview.get("message", "差分批次不可用"))
    if image_id not in {x["image_id"] for x in overview["images"]}:
        raise HTTPException(404, f"当前差分批次中没有该图: {image_id}")
    try:
        record = D01FPReviewStore(_D01_FP_REVIEWS).upsert(
            image_id,
            body.verdict,
            body.note,
            body.reviewer,
            batch_created_at=overview["batch"].get("created_at"),
        )
    except D01ReviewValidationError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "image_id": image_id, "review": record}


def _lookup_ground_truth(dataset_id: str, case_id: Optional[str], input_path: str):
    """按 case_id 或输入路径在对应数据集 Golden 中查真值（查不到返回 None）。"""
    try:
        subdir = GOLDEN_SUBDIRS.get(dataset_id)
        version_file = GOLDEN_DIR / "versions" / f"{dataset_id}_v1.0.json"
        if version_file.exists():
            meta = json.loads(version_file.read_text(encoding="utf-8"))
            subdir = meta.get("golden_set") or subdir
        if not subdir:
            return None
        cases_file = GOLDEN_DIR / subdir / "cases.jsonl"
        if cases_file.exists():
            for line in cases_file.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                if (case_id and c["case_id"] == case_id) or c["input_path"] == input_path:
                    return c.get("ground_truth", {})
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- #
# 工单03-1 任务⑤：统一视觉结果 Schema 服务化（/api/v1/vision/inspect）
# D02/D03 走与旧端点相同的预测器与热力图逻辑，仅在出口统一封装；不伪造 bbox/尺寸。
# --------------------------------------------------------------------------- #
def _vision_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "error": {"code": code, "message": message}},
    )


@app.post("/api/v1/vision/inspect", response_model=VisualInspectionResponse)
async def unified_vision_inspect(
    dataset_id: str = "D03",
    category: Optional[str] = None,
    model_version: Optional[str] = None,
    sample_id: Optional[str] = None,
    conf: float = Form(0.25),
    file: UploadFile = File(...),
):
    """上传单张图片，返回工单03-1 统一视觉契约 JSON。"""
    if dataset_id not in ("D01", "D02", "D03"):
        # 未接入数据集：明确 501，绝不返回 Mock 结果。
        return _vision_error(
            501, "NOT_IMPLEMENTED",
            f"{dataset_id} 统一视觉接口当前支持 D01/D02/D03。")

    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        rgb = img.convert("RGB")
    except Exception:
        # V12：损坏图片/错误格式返回 400 结构化错误，服务进程不崩溃。
        return _vision_error(
            400, "INVALID_IMAGE", "上传内容无法解析为有效图片（损坏或格式不支持）。")

    try:
        if dataset_id == "D02":
            cat = _validate_d02_category(category)
            output, anomaly_map = _get_d02_predictor(model_version) \
                .predict_pil_with_map(rgb, cat)
            heat_rel, heat_url = _save_d02_heatmap(rgb, anomaly_map)
            output["heatmap_path"] = heat_rel
            output["heatmap_url"] = heat_url
            response = visual_from_d02(output, sample_id=sample_id or file.filename)
        elif dataset_id == "D01":
            _validate_d01_conf(conf)
            # 复用专用 D01 预测器（真实 YOLOv8n，懒加载单例）。
            output = _d01_detect_pil(rgb, conf)
            response = visual_from_d01(output, sample_id=sample_id or file.filename)
        else:
            output = _get_predictor(model_version).predict_pil(rgb)
            response = visual_from_d03(output, sample_id=sample_id or file.filename)

        # D01 的 base64 画框图仅用于即时响应，不写入预测追溯库（避免库快速膨胀）；
        # 统一契约 response 本身也不含该字段，先剥离再落库不影响返回。
        if dataset_id == "D01":
            output.pop("annotated_data_url", None)
        output["input_path"] = file.filename
        gt = _lookup_ground_truth(dataset_id, sample_id, file.filename)
        _record_prediction(dataset_id, sample_id, file.filename, output, ground_truth=gt)
        return response
    except HTTPException:
        raise
    except (ModelNotFoundError, D02ModelNotFound, D01ModelNotFound) as e:
        logger.warning("统一视觉接口模型缺失: %s", e)
        return _vision_error(404, "MODEL_NOT_FOUND", str(e))
    except Exception as e:
        logger.exception("统一视觉推理失败")
        return _vision_error(500, "INFERENCE_FAILED", repr(e)[:200])


@app.post("/api/v1/vision/inspect/path", response_model=VisualInspectionResponse)
def unified_vision_inspect_path(req: PathPredictRequest):
    """按服务器本地路径推理，返回统一契约（批量复现/演示用）。"""
    if req.dataset_id not in ("D01", "D02", "D03"):
        return _vision_error(
            501, "NOT_IMPLEMENTED",
            f"{req.dataset_id} 统一视觉接口当前支持 D01/D02/D03。")
    try:
        if req.dataset_id == "D02":
            cat = _validate_d02_category(req.category)
            image_path = d02_resolve_path(req.input_path)
            if not image_path.exists():
                raise FileNotFoundError(f"输入图片不存在: {image_path}")
            with Image.open(image_path) as im:
                rgb = im.convert("RGB")
                output, anomaly_map = _get_d02_predictor(None) \
                    .predict_pil_with_map(rgb, cat)
                heat_rel, heat_url = _save_d02_heatmap(rgb, anomaly_map)
            output["heatmap_path"] = heat_rel
            output["heatmap_url"] = heat_url
            output["input_path"] = req.input_path
            response = visual_from_d02(output, sample_id=req.case_id)
        elif req.dataset_id == "D01":
            image_path = Path(req.input_path)
            if not image_path.exists():
                raise FileNotFoundError(f"输入图片不存在: {image_path}")
            with Image.open(image_path) as im:
                rgb = im.convert("RGB")
            output = _get_d01_detector().predict_pil(rgb, conf=0.25)
            response = visual_from_d01(output, sample_id=req.case_id)
            output.pop("annotated_data_url", None)
        else:
            output = _get_predictor(None).predict_path(req.input_path)
            response = visual_from_d03(output, sample_id=req.case_id)

        gt = _lookup_ground_truth(req.dataset_id, req.case_id, req.input_path)
        _record_prediction(req.dataset_id, req.case_id, req.input_path, output,
                           ground_truth=gt)
        return response
    except HTTPException:
        raise
    except (ModelNotFoundError, D02ModelNotFound, D01ModelNotFound) as e:
        return _vision_error(404, "MODEL_NOT_FOUND", str(e))
    except FileNotFoundError as e:
        return _vision_error(400, "FILE_NOT_FOUND", str(e))
    except Exception as e:
        logger.exception("统一视觉路径推理失败")
        return _vision_error(500, "INFERENCE_FAILED", repr(e)[:200])


# --------------------------------------------------------------------------- #
# 工单03-1 任务4：精密测量服务
# 上传图 + 测量规格(JSON) + 像素当量/标定名 -> 毫米尺寸、误差、公差判定。
# 无像素当量、坏图或目标缺失时返回 UNKNOWN/4xx，绝不把像素距离冒充毫米。
# --------------------------------------------------------------------------- #
@app.post("/api/v1/measurement/measure")
async def measurement_measure(
    file: UploadFile = File(...),
    specs: str = Form(...),
    scale_mm_per_pixel: Optional[float] = Form(None),
    calibration_name: Optional[str] = Form(None),
    sample_id: Optional[str] = Form(None),
    data_source: str = Form("real"),
    polarity: str = Form("auto"),
):
    import cv2

    from ..common.paths import CONFIGS_DIR
    from ..vision.measurement import measure_image
    from ..vision.measurement.calibration import CalibrationResult

    raw = await file.read()
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("image decode returned None")
    except Exception:
        return _vision_error(
            400, "INVALID_IMAGE", "上传内容无法解析为有效图片（损坏或格式不支持）。")

    try:
        spec_list = json.loads(specs)
        if not isinstance(spec_list, list) or not spec_list:
            raise ValueError("specs 必须是非空 JSON 数组")
    except Exception as e:
        return _vision_error(
            400, "INVALID_SPECS", f"测量规格 specs 非法: {repr(e)[:160]}")

    calibration = None
    if calibration_name:
        # 只允许读取 configs/measurement 下的标定 JSON，杜绝路径穿越。
        safe_name = Path(calibration_name).name
        if not safe_name.endswith(".json"):
            safe_name += ".json"
        calib_path = CONFIGS_DIR / "measurement" / safe_name
        if not calib_path.exists():
            return _vision_error(
                404, "CALIBRATION_NOT_FOUND",
                f"标定文件不存在: configs/measurement/{safe_name}")
        try:
            calibration = CalibrationResult.load_json(calib_path)
        except Exception as e:
            return _vision_error(400, "INVALID_CALIBRATION",
                                 f"标定文件无法解析: {repr(e)[:160]}")

    try:
        report = measure_image(
            bgr,
            spec_list,
            scale_mm_per_pixel=scale_mm_per_pixel,
            calibration=calibration,
            sample_id=sample_id or file.filename,
            data_source=data_source,
            polarity=polarity,
        )
        return report
    except Exception as e:
        logger.exception("精密测量失败")
        return _vision_error(500, "MEASUREMENT_FAILED", repr(e)[:200])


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
        if dataset_id == "D03":
            from src.evaluation.evaluate_d03 import evaluate
            result = evaluate(source=source, model_version=model_version)
        elif dataset_id == "D02":
            if source not in ("test", "golden"):
                raise ValueError("D02 仅支持 test/golden 评测来源")
            from src.evaluation.evaluate_d02 import evaluate as evaluate_d02
            result = evaluate_d02(source=source, model_version=model_version)
        else:
            raise NotImplementedError(f"{dataset_id} 批量评测将在对应基线接入后开放")
        db.upsert("evaluations", "eval_id", result["run_id"], {
            "dataset_id": dataset_id, "model_version": result["model_version"],
            "source": source, "metrics_json": result["metrics"],
            "predictions_csv": result["predictions_csv"],
            "report_path": result["report_path"], "created_at": db.now(),
        })
        # Badcase 幂等入库（CLI 与 API 共用同一份 jsonl 总库）
        _sync_badcases()
        db.update_task(task_id, "success", result=result)
    except (ModelNotFoundError, D02ModelNotFound) as e:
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
# 工单03-3 多模态融合：统一关联 + 规则/决策融合 + 冲突/低置信/缺失门控
# 说明：当前无真实 D03×D04 配对数据，接口对 synthetic 输入强制标记，
# 不产生真实多模态效果指标；只做可追溯的确定性融合判定。
# --------------------------------------------------------------------------- #
@app.get("/api/v1/fusion/rules")
def fusion_rules_meta():
    return {
        "rule_version": FUSION_RULE_VERSION,
        "modalities": list(FUSION_MODALITIES),
        "quality_statuses": list(FUSION_QUALITY_STATUSES),
        "default_low_conf_threshold": DEFAULT_LOW_CONF_THRESHOLD,
        "pairing_types": ["real", "synthetic"],
    }


@app.post("/api/v1/fusion/inspect", response_model=FusionDecisionResponse)
def fusion_inspect(payload: FusionDecisionRequest):
    try:
        return fuse_modalities(payload)
    except ProductMismatchError as e:
        # M08：跨产品关联拒绝，调用方应转入异常队列，而不是得到融合结论。
        raise HTTPException(
            status_code=409,
            detail={"code": "PRODUCT_MISMATCH", "message": str(e)},
        )
    except InvalidPairingError as e:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_PAIRING", "message": str(e)},
        )
    except FusionError as e:
        raise HTTPException(
            status_code=400,
            detail={"code": "FUSION_ERROR", "message": str(e)},
        )


# --------------------------------------------------------------------------- #
# 工单03-4 智能诊断：融合结果 -> 证据化诊断报告（确定性门控，未接 LLM/RAG）
# --------------------------------------------------------------------------- #
@app.get("/api/v1/diagnosis/gate-rules")
def diagnosis_gate_rules():
    return {
        "gate_version": DIAG_GATE_VERSION,
        "auto_threshold": DIAG_AUTO_THRESHOLD,
        "review_threshold": DIAG_REVIEW_THRESHOLD,
        "thresholds_calibrated": False,
        "knowledge_enabled": False,
        "vlm_enabled": False,
        "note": "初始阈值需验证集校准；当前无真实RAG来源，不生成虚构工艺根因/标准条款。",
    }


def _diagnose_or_http_error(payload: FusionDecisionRequest):
    try:
        fusion_result = fuse_modalities(payload)
        # 当前未注入 KnowledgeRetriever：无真实知识库时只给检测证据与流程建议。
        return build_report(fusion_result)
    except ProductMismatchError as e:
        raise HTTPException(
            status_code=409,
            detail={"code": "PRODUCT_MISMATCH", "message": str(e)},
        )
    except InvalidPairingError as e:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_PAIRING", "message": str(e)},
        )
    except FusionError as e:
        raise HTTPException(
            status_code=400,
            detail={"code": "FUSION_ERROR", "message": str(e)},
        )


@app.post("/api/v1/diagnosis/report")
def diagnosis_report(payload: FusionDecisionRequest):
    return _diagnose_or_http_error(payload)


@app.post("/api/v1/diagnosis/report/html")
def diagnosis_report_html(payload: FusionDecisionRequest):
    report = _diagnose_or_http_error(payload)
    html_text = render_diagnosis_html(report)
    return Response(content=html_text, media_type="text/html; charset=utf-8")


# =========================================================================== #
# 工单03-2 音频异常检测（D04 MIMII Pump）
# =========================================================================== #
import tempfile
from fastapi import UploadFile, File, Body
from fastapi.responses import JSONResponse

_AUDIO_MANIFEST_CACHE = None


def _audio_manifest():
    global _AUDIO_MANIFEST_CACHE
    if _AUDIO_MANIFEST_CACHE is None:
        csv_path = DATASETS_DIR / "D04_MIMII_Pump" / "processed" / "manifest.csv"
        _AUDIO_MANIFEST_CACHE = load_manifest(csv_path) if csv_path.exists() else []
    return _AUDIO_MANIFEST_CACHE


def _audio_metrics_bundle():
    base = REPORTS_DIR / "audio"
    out = {"ae": None, "cnn_cv": None, "noise": None}
    for key, name in [("ae", "metrics_ae_v1.json"),
                      ("cnn_cv", "metrics_cnn_cv_v1.json"),
                      ("noise", "noise_robustness_v1.json")]:
        p = base / name
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
    return out


@app.get("/api/v1/audio/info")
def audio_info():
    """模型是否就绪、阈值/版本配置、已落盘的真实指标（不触发模型加载）。"""
    ckpt = MODELS_DIR / "audio" / "autoencoder_v1.pt"
    bundle = _audio_metrics_bundle()
    threshold = None
    model_version = None
    if ckpt.exists():
        try:
            import torch
            meta = torch.load(ckpt, map_location="cpu", weights_only=False)
            threshold = meta.get("threshold")
            model_version = meta.get("model_version")
        except Exception:
            pass
    return {
        "dataset_id": "D04",
        "model_ready": ckpt.exists(),
        "model_version": model_version,
        "threshold": threshold,
        "metrics": bundle,
        "note": "指标来自真实训练/评估；target为D04内部跨域，D05未到位不宣称跨数据集泛化",
    }


@app.get("/api/v1/audio/samples")
def audio_samples(group: str = "source_test", label: str | None = None,
                  section: str | None = None, limit: int = 24):
    """列出可在网页直接试听/推理的真实测试样本（默认 source_test）。"""
    rows = _audio_manifest()
    out = []
    for r in rows:
        if group == "source_test" and not (r["split"] == "test" and r["domain"] == "source"):
            continue
        if group == "target_test" and not (r["split"] == "test" and r["domain"] == "target"):
            continue
        if group == "train" and r["split"] != "train":
            continue
        if label and r["label"] != label:
            continue
        if section and r["section"] != section:
            continue
        out.append({
            "sample_id": r["sample_id"], "label": r["label"],
            "section": r["section"], "domain": r["domain"],
        })
        if len(out) >= limit:
            break
    return {"group": group, "count": len(out), "samples": out}


def _audio_error(exc, code: str, status: int = 422):
    logger.warning("audio inference failed: %s %s", code, exc)
    return JSONResponse(status_code=status,
                        content={"error_code": code, "detail": str(exc)})


@app.post("/api/v1/audio/predict/sample")
def audio_predict_sample(payload: dict = Body(...)):
    sample_id = (payload or {}).get("sample_id")
    if not sample_id:
        return JSONResponse(status_code=422,
                            content={"error_code": "MISSING_SAMPLE_ID", "detail": "缺少 sample_id"})
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        return _audio_error(e, "MODEL_NOT_READY", 503)
    try:
        return predictor.predict_sample_id(sample_id)
    except KeyError as e:
        return _audio_error(e, "SAMPLE_NOT_FOUND", 404)
    except AudioLoadError as e:
        return _audio_error(e, "AUDIO_UNREADABLE", 422)
    except Exception as e:  # 推理异常不应让服务崩溃（A09）
        return _audio_error(e, "AUDIO_INFERENCE_ERROR", 500)


@app.post("/api/v1/audio/predict")
async def audio_predict_upload(file: UploadFile = File(...)):
    """上传 wav 推理；空文件/损坏文件返回明确错误码（A08/A09）。"""
    suffix = Path(file.filename or "upload.wav").suffix or ".wav"
    tmp_path = None
    try:
        data = await file.read()
        if not data:
            return JSONResponse(status_code=422, content={
                "error_code": "AUDIO_EMPTY", "detail": "上传文件为空（A08）"})
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        predictor = get_predictor()
        return predictor.predict_file(tmp_path, sample_id=file.filename)
    except FileNotFoundError as e:
        return _audio_error(e, "MODEL_NOT_READY", 503)
    except AudioLoadError as e:
        return _audio_error(e, "AUDIO_UNREADABLE", 422)
    except Exception as e:
        return _audio_error(e, "AUDIO_INFERENCE_ERROR", 500)
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass


@app.get("/api/v1/audio/visualize")
def audio_visualize(sample_id: str):
    """返回某真实样本的 波形+Log-Mel PNG，供项目讲解演示。"""
    png_path = None
    try:
        predictor = get_predictor()
        path = predictor._resolve_sample(sample_id)
        wav = fix_length(load_waveform(path, predictor.cfg), predictor.cfg)
        mel = predictor.fe.log_mel(wav)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as png:
            png_path = Path(png.name)
        audio_viz.plot_waveform_mel(
            wav.squeeze(0).numpy(), mel.numpy(), png_path, title=sample_id)
        return Response(content=png_path.read_bytes(), media_type="image/png")
    except KeyError as e:
        return _audio_error(e, "SAMPLE_NOT_FOUND", 404)
    except FileNotFoundError as e:
        return _audio_error(e, "MODEL_NOT_READY", 503)
    except Exception as e:
        return _audio_error(e, "AUDIO_VISUALIZE_ERROR", 500)
    finally:
        if png_path is not None:
            try:
                png_path.unlink(missing_ok=True)
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# 评测产物只读静态资源（混淆矩阵、Badcase 证据图、预测 CSV、数据集原图）
# 仅绑定本机回环使用；StaticFiles 不开放目录列举，只能按精确相对路径访问。
# --------------------------------------------------------------------------- #
_ARTIFACT_MOUNTS = {
    "/art/reports": REPORTS_DIR,
    "/art/badcases": BADCASES_DIR,
    "/art/datasets": DATASETS_DIR,
    "/art/experiments": EXPERIMENTS_DIR,
    "/art/golden_test_set": GOLDEN_DIR,
}
for _url, _dir in _ARTIFACT_MOUNTS.items():
    if _dir.exists():
        app.mount(_url, StaticFiles(directory=str(_dir)), name=f"art{_url}")


# --------------------------------------------------------------------------- #
# 前端静态页（最后挂载，避免覆盖 /api 与 /art）
# --------------------------------------------------------------------------- #
if FRONTEND_DIR.exists() and any(FRONTEND_DIR.iterdir()):
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
