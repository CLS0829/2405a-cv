"""工单05-02：把工单02/03 真实评测产生的 Badcase 导入工单05 复核工单表。

来源（全部为历史真实预测记录，不新造样本）：
- SQLite badcases 表：D02 漏检/定位偏差/误报、D03 漏检；
- reports/e2e/wo03_audio_e2e.json：音频边界样本与门控转人工记录。

导入后状态一律 pending，human_* 留空，等待人工在复核页面确认；
AI 根因假设只放进 prediction.ai_hypothesis，不冒充人工结论。
幂等：唯一键 (model_version, case_id, problem_category)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common import db  # noqa: E402
from src.quality import badcase_store as bc  # noqa: E402

CATEGORY_BY_DATASET = {
    "D01": "视觉检测",
    "D02": "异常检测",
    "D03": "视觉检测",
    "D04": "音频检测",
}


def _label(rec: dict) -> str:
    gt = rec.get("ground_truth") if isinstance(rec, dict) else None
    if isinstance(gt, dict):
        return str(gt.get("class") or gt.get("label") or "")
    return ""


def seed_from_db(per_group: int) -> list:
    created = []
    # 每个 数据集+问题类型 取若干条代表性记录。
    groups = db.query(
        "SELECT dataset_id, problem_type, COUNT(*) n FROM badcases "
        "GROUP BY dataset_id, problem_type ORDER BY dataset_id")
    for g in groups:
        ds, ptype = g["dataset_id"], g["problem_type"]
        if ds not in CATEGORY_BY_DATASET:
            continue
        rows = db.query(
            "SELECT * FROM badcases WHERE dataset_id=? AND problem_type=? "
            "ORDER BY id LIMIT ?", (ds, ptype, per_group))
        for r in rows:
            rec = r["record_json"]
            if not isinstance(rec, dict):
                try:
                    rec = json.loads(rec or "{}")
                except Exception:
                    rec = {}
            inp = rec.get("input_sample") or rec.get("input_original_path") or ""
            ticket = bc.create_ticket({
                "dataset_id": ds,
                "case_id": r["case_id"] or r["badcase_id"],
                "input_path": inp,
                "problem_category": CATEGORY_BY_DATASET[ds],
                "problem_type": ptype or "",
                "model_version": r["model_version"] or rec.get("model_version", ""),
                "prediction": {
                    "actual_output": rec.get("actual_output", {}),
                    "expected_output": rec.get("expected_output", {}),
                    "ai_hypothesis": rec.get("root_cause")
                                      or rec.get("root_cause_hypothesis", ""),
                    "root_cause_status": rec.get("root_cause_status",
                                                 "hypothesis_pending_human"),
                    "source": "wo02/03 evaluation badcases table",
                },
                "dataset_label": _label(rec),
                "status": "pending",
            })
            if ticket and ticket.get("_created"):
                created.append(ticket["ticket_id"])
    return created


def seed_audio_e2e() -> list:
    path = ROOT / "reports" / "e2e" / "wo03_audio_e2e.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    created = []
    # 尝试在 D04 数据目录定位同名音频，便于复核页播放。
    audio_root = ROOT / "datasets" / "D04_MIMII_Pump"
    for case in data.get("cases", []):
        if case.get("audio_status") == "normal" and case.get("anomaly_score", 0) \
                < data.get("threshold", 1):
            sample_id = case["sample_id"]
            media = ""
            hits = list(audio_root.rglob(f"*{sample_id}*.wav"))[:1] if audio_root.exists() else []
            if hits:
                media = str(hits[0].relative_to(ROOT)).replace("\\", "/")
            ticket = bc.create_ticket({
                "dataset_id": "D04",
                "case_id": sample_id,
                "input_path": media,
                "problem_category": "音频检测",
                "problem_type": "边界疑似漏检：异常分低于阈值被判正常，靠低置信门控转人工",
                "model_version": data.get("model_version", "audio_ae_v1.0"),
                "prediction": {
                    "audio_status": case.get("audio_status"),
                    "anomaly_score": case.get("anomaly_score"),
                    "threshold": data.get("threshold"),
                    "fusion_quality_status": case.get("fusion_quality_status"),
                    "review_reasons": case.get("fusion_review_reasons", []),
                    "source": "wo03 audio->fusion->diagnosis e2e",
                    "note": "真实音频模型预测；是否真为漏检需人工听辨确认。",
                },
                "dataset_label": "anomaly(source test)" if "anomaly" in sample_id else "normal(source test)",
                "status": "pending",
            })
            if ticket and ticket.get("_created"):
                created.append(ticket["ticket_id"])
    return created


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=3,
                    help="每个 数据集×问题类型 导入条数")
    args = ap.parse_args()
    db.init_db()
    bc.init_table()
    a = seed_from_db(args.per_group)
    b = seed_audio_e2e()
    st = bc.stats()
    print(f"新建工单: 评测库 {len(a)} 条, 音频e2e {len(b)} 条")
    print("当前统计:", json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
