"""Badcase 工单存储（工单05）。

与工单02 的评测快照表 ``badcases`` 不同，本表是“可流转的人工复核工单”：
一条记录覆盖样本、模型预测、数据集参考标签、人工结论、根因、处理状态。

诚信边界：
- 自动导入只写入“数据集目录标签”作为参考真值和模型预测，状态为 pending；
- human_* 字段必须由复核接口/页面提交，系统不代替真人填写“已确认”。
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from ..common import db

_lock = threading.RLock()

CATEGORIES = [
    "视觉检测", "异常检测", "精密测量",
    "音频检测", "多模态融合", "Agent诊断",
]
STATUSES = ["pending", "reviewing", "confirmed", "closed"]
HUMAN_DECISIONS = ["confirm_model", "correct_label", "uncertain", "not_a_bug"]

_INITED_CONN = None


def init_table() -> None:
    global _INITED_CONN
    c = db.get_conn()
    if _INITED_CONN == id(c):
        return
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS badcase_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT UNIQUE,
            dataset_id TEXT,
            case_id TEXT,
            input_path TEXT,
            problem_category TEXT,
            problem_type TEXT,
            model_version TEXT,
            prediction_json TEXT,
            dataset_label TEXT,
            human_label TEXT,
            human_decision TEXT,
            root_cause TEXT,
            improvement TEXT,
            status TEXT DEFAULT 'pending',
            reviewer TEXT,
            review_note TEXT,
            created_at TEXT,
            updated_at TEXT,
            UNIQUE(model_version, case_id, problem_category)
        );
        CREATE INDEX IF NOT EXISTS idx_bct_status ON badcase_tickets(status);
        CREATE INDEX IF NOT EXISTS idx_bct_cat ON badcase_tickets(problem_category);
        """
    )
    c.commit()
    _INITED_CONN = id(c)


def _next_ticket_id(c) -> str:
    row = c.execute("SELECT COUNT(*) AS n FROM badcase_tickets").fetchone()
    return f"BC05-{int(row['n']) + 1:04d}"


def create_ticket(data: Dict[str, Any]) -> Dict[str, Any]:
    """创建（或按 模型+样本+类别 幂等返回已有）Badcase 工单。"""
    init_table()
    with _lock:
        c = db.get_conn()
        existing = c.execute(
            "SELECT ticket_id FROM badcase_tickets "
            "WHERE model_version=? AND case_id=? AND problem_category=?",
            (data.get("model_version", ""), data.get("case_id", ""),
             data.get("problem_category", "")),
        ).fetchone()
        if existing:
            row = get_ticket(existing["ticket_id"])
            if row is not None:
                row["_created"] = False
            return row

        ticket_id = data.get("ticket_id") or _next_ticket_id(c)
        now = db.now()
        row = {
            "ticket_id": ticket_id,
            "dataset_id": data.get("dataset_id", ""),
            "case_id": data.get("case_id", ""),
            "input_path": data.get("input_path", ""),
            "problem_category": data.get("problem_category", "视觉检测"),
            "problem_type": data.get("problem_type", ""),
            "model_version": data.get("model_version", ""),
            "prediction_json": data.get("prediction", {}),
            "dataset_label": data.get("dataset_label", ""),
            "human_label": data.get("human_label", ""),
            "human_decision": data.get("human_decision", ""),
            "root_cause": data.get("root_cause", ""),
            "improvement": data.get("improvement", ""),
            "status": data.get("status", "pending"),
            "reviewer": data.get("reviewer", ""),
            "review_note": data.get("review_note", ""),
            "created_at": now,
            "updated_at": now,
        }
        cols = list(row.keys())
        placeholders = ",".join("?" for _ in cols)
        values = []
        for k in cols:
            v = row[k]
            if isinstance(v, (dict, list)):
                import json
                v = json.dumps(v, ensure_ascii=False)
            values.append(v)
        c.execute(
            f"INSERT INTO badcase_tickets ({','.join(cols)}) VALUES ({placeholders})",
            values,
        )
        c.commit()
        row = get_ticket(ticket_id)
        if row is not None:
            row["_created"] = True
        return row


def get_ticket(ticket_id: str) -> Optional[Dict[str, Any]]:
    init_table()
    rows = db.query("SELECT * FROM badcase_tickets WHERE ticket_id=?", (ticket_id,))
    return rows[0] if rows else None


def list_tickets(*, category: str = "", status: str = "",
                 dataset_id: str = "", limit: int = 200) -> List[Dict[str, Any]]:
    init_table()
    sql = "SELECT * FROM badcase_tickets WHERE 1=1"
    params: List[Any] = []
    if category:
        sql += " AND problem_category=?"; params.append(category)
    if status:
        sql += " AND status=?"; params.append(status)
    if dataset_id:
        sql += " AND dataset_id=?"; params.append(dataset_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    return db.query(sql, tuple(params))


def review_ticket(ticket_id: str, *, human_label: str = "",
                  human_decision: str = "", root_cause: str = "",
                  improvement: str = "", status: str = "confirmed",
                  reviewer: str = "", review_note: str = "") -> Optional[Dict[str, Any]]:
    """保存人工复核结果。复核人/结论由调用方（页面登录用户或测试）传入。"""
    init_table()
    if status not in STATUSES:
        raise ValueError(f"非法状态: {status}")
    if human_decision and human_decision not in HUMAN_DECISIONS:
        raise ValueError(f"非法人工判定: {human_decision}")
    with _lock:
        c = db.get_conn()
        cur = c.execute(
            """UPDATE badcase_tickets SET
                human_label=?, human_decision=?, root_cause=?, improvement=?,
                status=?, reviewer=?, review_note=?, updated_at=?
               WHERE ticket_id=?""",
            (human_label, human_decision, root_cause, improvement,
             status, reviewer, review_note, db.now(), ticket_id),
        )
        c.commit()
        if cur.rowcount == 0:
            return None
    return get_ticket(ticket_id)


def stats() -> Dict[str, Any]:
    init_table()
    by_category = {k: 0 for k in CATEGORIES}
    by_status = {k: 0 for k in STATUSES}
    rows = db.query(
        "SELECT problem_category, status, COUNT(*) AS n FROM badcase_tickets GROUP BY 1,2")
    total = 0
    for r in rows:
        n = int(r["n"]); total += n
        cat = r.get("problem_category") or "其他"
        by_category[cat] = by_category.get(cat, 0) + n
        st = r.get("status") or "pending"
        by_status[st] = by_status.get(st, 0) + n
    reviewed = sum(n for s, n in by_status.items() if s in ("confirmed", "closed"))
    return {
        "total": total,
        "reviewed": reviewed,
        "pending": by_status.get("pending", 0),
        "by_category": by_category,
        "by_status": by_status,
    }


def import_d03_error_csv(csv_path: str, model_version: str,
                         limit: int = 50) -> Dict[str, Any]:
    """把 D03 迭代评测导出的错误样本 CSV 批量导入为 Badcase 工单。

    CSV 至少含 path/gt_label；预测概率列兼容 ng_tta/ng_prob/ng_base。
    重复样本幂等跳过。
    """
    import pandas as pd
    from pathlib import Path
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(p)
    prob_col = next((c for c in ("ng_tta", "ng_prob", "ng_base") if c in df.columns), None)
    created, skipped = 0, 0
    tickets: List[Dict[str, Any]] = []
    for _, r in df.head(limit).iterrows():
        gt = str(r.get("gt_label", ""))
        pred_idx = None
        if "pred_idx_D" in df.columns:
            pred_idx = int(r["pred_idx_D"])
        elif "pred_idx" in df.columns:
            pred_idx = int(r["pred_idx"])
        ng = float(r[prob_col]) if prob_col else None
        pred_label = "NG" if (pred_idx == 1 or (ng is not None and ng >= 0.5)) else "OK"
        if gt == "OK" and pred_label == "NG":
            ptype = "误报FP：OK被判为NG"
        elif gt == "NG" and pred_label == "OK":
            ptype = "漏检FN：NG被判为OK"
        else:
            ptype = "分类错误"
        ticket = create_ticket({
            "dataset_id": "D03",
            "case_id": str(r.get("case_id", p.stem)),
            "input_path": str(r.get("path", "")).replace("\\", "/"),
            "problem_category": "视觉检测",
            "problem_type": ptype,
            "model_version": model_version,
            "prediction": {
                "pred_label": pred_label,
                "ng_prob": ng,
                "source_csv": str(p).replace("\\", "/"),
            },
            "dataset_label": gt,
            "status": "pending",
        })
        if ticket and ticket.get("_created"):
            created += 1
        else:
            skipped += 1
        if ticket:
            ticket.pop("_created", None)
            tickets.append(ticket)
    return {"processed": int(min(len(df), limit)), "created": created,
            "skipped_existing": skipped, "model_version": model_version,
            "ticket_ids": [t["ticket_id"] for t in tickets]}
