"""D01 误检模板差分结果聚合 + 人工复核结论持久化（工单03-1）。

定位与诚信边界
--------------
- 模板差分的 xor / 灰度相关 / 边缘密度 / persistence 都只是**启发式排序线索**，
  不能自动给模型定罪，也不能自动修改 DeepPCB 标签。
- 本模块只做两件事：
  1. 把 ``scripts/analyze_d01_template_fp.py`` 产出的逐框 CSV 聚合成“按图复核”视图；
  2. 存取**真人**在复核网页上提交的判定（模型误报 / 标注口径问题 / 存疑）。
- 系统不会预填或伪造任何复核结论；结论 JSON 可随仓库提交作为人工复核证据，
  但其中每一条都必须来自真实人工操作（或测试临时目录），不得用脚本批量编造。

结论文件默认：``reports/analysis/d01_fp_reviews.json``。
"""
from __future__ import annotations

import csv
import json
import os
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

#: 允许的人工判定 code -> 中文含义（前端展示中文，落库只存 code）。
VERDICTS: dict[str, str] = {
    "model_false_positive": "模型误报（疑似规则孔/焊盘等正常结构被当成缺陷）",
    "label_or_gt_issue": "疑似标注口径/漏标，需按 DeepPCB 官方规则复核",
    "uncertain": "存疑，需讨论或二次确认",
}

#: image_id 仅允许文件名安全字符，避免把路径穿越串当 JSON 键/图片名。
_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

#: CSV 中需要转 float 的列（GT 行的 score/match_iou、个别 gray_corr 可能为空）。
_NUMERIC_FIELDS = (
    "score", "match_iou", "x1", "y1", "x2", "y2", "area_px",
    "xor_ratio", "gray_corr", "temp_edge_density", "persistence_score",
)

MAX_NOTE_LEN = 1000
MAX_REVIEWER_LEN = 64

REVIEW_SCHEMA = "d01_fp_reviews/v1"


class ReviewValidationError(ValueError):
    """人工复核入参不合法（image_id / verdict / 备注超长等）。"""


def valid_image_id(image_id: str) -> bool:
    """image_id 是否为安全的非路径标识。"""
    return bool(image_id) and bool(_IMAGE_ID_RE.fullmatch(str(image_id)))


def _to_float(value: Any) -> Optional[float]:
    """CSV 空串/None -> None，其余转 float。"""
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    return float(s)


def load_boxes(csv_path: str | Path) -> list[dict[str, Any]]:
    """读取逐框 CSV，数值列转 float、空值转 None。

    每行保留原始字符串字段 ``image_id/kind/class_name``，并附带数值化坐标与指标。
    """
    path = Path(csv_path)
    boxes: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            item: dict[str, Any] = {
                "image_id": (row.get("image_id") or "").strip(),
                "kind": (row.get("kind") or "").strip(),
                "class_name": (row.get("class_name") or "").strip(),
            }
            for col in _NUMERIC_FIELDS:
                item[col] = _to_float(row.get(col))
            boxes.append(item)
    return boxes


def _median(values: list[Optional[float]]) -> Optional[float]:
    xs = [v for v in values if v is not None]
    if not xs:
        return None
    return round(statistics.median(xs), 5)


def aggregate_images(
    boxes: list[dict[str, Any]], top_n: int = 10
) -> dict[str, dict[str, Any]]:
    """把逐框记录聚合成 ``image_id -> 摘要``。

    摘要包含：fp/tp/gt 框数、三类 persistence 中位数、FP 类别分布、
    persistence 最高的若干 FP 框（供列表快速预览）。完整框列表用
    :func:`boxes_of_image` 单独取，避免列表接口携带过多数据。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for b in boxes:
        grouped.setdefault(b["image_id"], []).append(b)

    result: dict[str, dict[str, Any]] = {}
    for image_id, rows in grouped.items():
        by_kind: dict[str, list[dict[str, Any]]] = {"fp": [], "tp": [], "gt": []}
        for r in rows:
            by_kind.setdefault(r["kind"], []).append(r)

        fp_rows = by_kind.get("fp", [])
        fp_by_class: dict[str, int] = {}
        for r in fp_rows:
            fp_by_class[r["class_name"]] = fp_by_class.get(r["class_name"], 0) + 1
        fp_by_class = dict(
            sorted(fp_by_class.items(), key=lambda kv: (-kv[1], kv[0]))
        )

        top_fp = sorted(
            fp_rows,
            key=lambda r: (r.get("persistence_score") is None,
                           -(r.get("persistence_score") or 0.0)),
        )[:top_n]

        result[image_id] = {
            "counts": {
                "fp": len(by_kind.get("fp", [])),
                "tp": len(by_kind.get("tp", [])),
                "gt": len(by_kind.get("gt", [])),
            },
            "persistence_median": {
                k: _median([r.get("persistence_score") for r in by_kind.get(k, [])])
                for k in ("fp", "tp", "gt")
            },
            "xor_median": {
                k: _median([r.get("xor_ratio") for r in by_kind.get(k, [])])
                for k in ("fp", "tp", "gt")
            },
            "fp_by_class": fp_by_class,
            "top_fp": top_fp,
        }
    return result


def boxes_of_image(boxes: list[dict[str, Any]], image_id: str) -> list[dict[str, Any]]:
    """取单张图的全部框（保持 CSV 原始顺序）。"""
    return [b for b in boxes if b["image_id"] == image_id]


class ReviewStore:
    """人工复核结论的 JSON 文件存储（单机、原子写、可重复更新）。

    文件结构::

        {
          "schema": "d01_fp_reviews/v1",
          "updated_at": "...",
          "reviews": {
            "<image_id>": {
              "verdict": "...", "note": "...", "reviewer": "...",
              "created_at": "...", "updated_at": "...",
              "batch_created_at": "..."
            }
          }
        }
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _empty(self) -> dict[str, Any]:
        return {"schema": REVIEW_SCHEMA, "updated_at": None, "reviews": {}}

    def load(self) -> dict[str, Any]:
        """读取结论；文件不存在返回空骨架。文件损坏时直接抛错，绝不静默覆盖。"""
        if not self.path.exists():
            return self._empty()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("reviews"), dict):
            raise ReviewValidationError(
                f"复核结论文件结构异常，已停止写入以免覆盖人工记录: {self.path}"
            )
        data.setdefault("schema", REVIEW_SCHEMA)
        data.setdefault("updated_at", None)
        return data

    def get(self, image_id: str) -> Optional[dict[str, Any]]:
        return self.load()["reviews"].get(image_id)

    def upsert(
        self,
        image_id: str,
        verdict: str,
        note: str = "",
        reviewer: str = "人工复核",
        batch_created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        """新增或更新一张图的复核结论；同一图重复提交保留首次 created_at。"""
        if not valid_image_id(image_id):
            raise ReviewValidationError(f"非法 image_id: {image_id!r}")
        if verdict not in VERDICTS:
            raise ReviewValidationError(
                f"非法 verdict: {verdict!r}，允许 {sorted(VERDICTS)}"
            )
        note = (note or "").strip()
        reviewer = (reviewer or "").strip() or "人工复核"
        if len(note) > MAX_NOTE_LEN:
            raise ReviewValidationError(f"备注最长 {MAX_NOTE_LEN} 字")
        if len(reviewer) > MAX_REVIEWER_LEN:
            raise ReviewValidationError(f"复核人最长 {MAX_REVIEWER_LEN} 字")

        data = self.load()
        now = datetime.now().isoformat(timespec="seconds")
        old = data["reviews"].get(image_id) or {}
        record = {
            "verdict": verdict,
            "note": note,
            "reviewer": reviewer,
            "created_at": old.get("created_at", now),
            "updated_at": now,
            "batch_created_at": batch_created_at or old.get("batch_created_at"),
        }
        data["reviews"][image_id] = record
        data["updated_at"] = now

        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, self.path)
        return record

    def progress(self, image_ids: list[str]) -> dict[str, Any]:
        """按给定批次 image_id 统计已复核数量与各 verdict 分布。"""
        reviews = self.load()["reviews"]
        by_verdict = {v: 0 for v in VERDICTS}
        reviewed = 0
        for sid in image_ids:
            rec = reviews.get(sid)
            if rec and rec.get("verdict") in VERDICTS:
                reviewed += 1
                by_verdict[rec["verdict"]] += 1
        return {
            "total": len(image_ids),
            "reviewed": reviewed,
            "by_verdict": by_verdict,
        }
