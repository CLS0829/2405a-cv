"""API 请求/响应契约（工单 F05/F06、TC18/TC19）。"""
from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class BatchTaskRequest(BaseModel):
    """创建批量推理/评测任务。缺少 dataset_id 时 FastAPI 自动返回 422（TC19）。"""
    dataset_id: str = Field(..., description="D01~D05")
    model_version: Optional[str] = Field(None, description="不传则使用当前 latest")
    source: str = Field("test", description="test 或 golden")
    params: Dict[str, Any] = Field(default_factory=dict)


class PathPredictRequest(BaseModel):
    """按服务器本地相对路径推理（批量/复现实验时使用）。"""
    dataset_id: str = Field("D03")
    input_path: str = Field(..., min_length=1)
    case_id: Optional[str] = None
    # D02 MVTec 按类别建模（bottle/screw），路径推理时必须指定类别
    category: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str = ""
