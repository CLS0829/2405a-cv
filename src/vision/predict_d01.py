"""D01 DeepPCB YOLOv8 在线推理封装（工作台 /api/d01/detect 使用）。

- 权重不入库，按 reports/metrics/D01_yolov8n_latest.json 的 best_pt 解析，
  找不到时回退到 experiments/runs/d01/*/weights/best.pt 最新一次训练。
- 仅做真实模型推理；不提供任何 Mock 框。
- 画框结果以 JPEG base64 data URL 返回，前端可直接 <img src>，不在服务器留临时图。
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from src.common.paths import EXPERIMENTS_DIR, REPORTS_DIR
from src.data.d01_deeppcb import CLASS_NAMES

MODEL_VERSION = "yolov8n-d01-v0.1.0"


class D01ModelNotFound(FileNotFoundError):
    """D01 权重或训练指标缺失。"""


def resolve_weights() -> Path:
    """定位可用的 best.pt；优先 latest 指标记录，其次扫描训练输出目录。"""
    latest = REPORTS_DIR / "metrics" / "D01_yolov8n_latest.json"
    if latest.exists():
        try:
            info = json.loads(latest.read_text(encoding="utf-8"))
            p = Path(info.get("best_pt", ""))
            if p.exists():
                return p
        except (json.JSONDecodeError, OSError):
            pass

    runs = EXPERIMENTS_DIR / "runs" / "d01"
    candidates = sorted(runs.glob("*/weights/best.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True) if runs.exists() else []
    if candidates:
        return candidates[0]

    raise D01ModelNotFound(
        "未找到 D01 best.pt。请先运行 scripts/train_d01_yolo.py 完成训练，"
        "权重默认在 experiments/runs/d01/<run>/weights/best.pt（不入库）。")


class D01Detector:
    def __init__(self, weights: Optional[Path] = None):
        self.weights = Path(weights) if weights else resolve_weights()
        if not self.weights.exists():
            raise D01ModelNotFound(f"权重文件不存在: {self.weights}")
        self._model = None  # 懒加载，避免 import 本模块就占用显存

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO  # 延迟导入 torch/ultralytics
            self._model = YOLO(str(self.weights))
        return self._model

    def predict_pil(self, img: Image.Image, conf: float = 0.25,
                    iou: float = 0.7) -> dict:
        rgb = img.convert("RGB")
        width, height = rgb.size
        model = self._ensure_model()

        t0 = time.perf_counter()
        results = model.predict(source=rgb, conf=conf, iou=iou,
                                verbose=False, save=False)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        res = results[0]

        detections = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                cid = int(cls[i])
                detections.append({
                    "class_id": cid,
                    "class_name": CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid),
                    "confidence": round(float(confs[i]), 4),
                    "bbox": {
                        "x1": round(x1, 1), "y1": round(y1, 1),
                        "x2": round(x2, 1), "y2": round(y2, 1),
                    },
                })

        # ultralytics 画好的 BGR ndarray -> JPEG base64
        annotated = getattr(res, "plot", lambda: None)()
        data_url = ""
        if annotated is not None:
            frame = Image.fromarray(annotated[..., ::-1])
            buf = io.BytesIO()
            frame.save(buf, format="JPEG", quality=88)
            data_url = "data:image/jpeg;base64," + base64.b64encode(
                buf.getvalue()).decode("ascii")

        return {
            "model_version": MODEL_VERSION,
            "weights": str(self.weights).replace("\\", "/"),
            "task_type": "object_detection",
            "dataset_id": "D01",
            "width": width,
            "height": height,
            "latency_ms": latency_ms,
            "conf_thr": conf,
            "count": len(detections),
            "detections": detections,
            "annotated_data_url": data_url,
        }
