"""工单04 DEP-07 数据持久化核查：统计各业务表行数与最近任务。

用法（重启服务/容器前后各执行一次，对比 counts 应一致、历史任务仍可查）：
    python scripts/deploy/persistence_check.py
结果写入 reports/deploy/persistence_<时间>.json。
"""
from __future__ import annotations

import json
from datetime import datetime

from src.common import db
from src.common.paths import REPORTS_DIR

TABLES = ["datasets", "models", "tasks", "predictions", "evaluations", "badcases"]


def main() -> None:
    db.init_db()
    counts = {}
    for t in TABLES:
        try:
            counts[t] = db.query(f"SELECT COUNT(*) AS c FROM {t}")[0]["c"]
        except Exception as e:  # noqa: BLE001
            counts[t] = f"error: {e}"

    recent_tasks = db.query(
        "SELECT task_id, task_type, status, dataset_id, created_at "
        "FROM tasks ORDER BY created_at DESC LIMIT 5"
    )
    recent_predictions = db.query(
        "SELECT id, dataset_id, model_version, latency_ms, created_at "
        "FROM predictions ORDER BY id DESC LIMIT 5"
    )
    rep = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db.DB_PATH),
        "counts": counts,
        "recent_tasks": recent_tasks,
        "recent_predictions": recent_predictions,
    }
    out_dir = REPORTS_DIR / "deploy"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"persistence_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
