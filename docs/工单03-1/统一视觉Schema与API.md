# 工单03-1 任务⑤：统一视觉结果 Schema 与服务化

- 分支：`feature/03-1-vision`
- 日期：2026-12-25
- 代码：`src/schemas/visual_contract.py`、`src/api/main.py`
- 测试：`tests/test_visual_contract.py`（新增 11 项），全量 `pytest -q` **41 passed**

## 1. 统一输出结构

严格对齐工单03-1 任务⑤给出的字段：

```json
{
  "sample_id": "D02_TEST_0000",
  "dataset_id": "D02",
  "task_type": "visual_inspection",
  "model_version": "patchcore-d02-v0.1.0",
  "inspection_result": { "status": "NG" },
  "defects": [],
  "anomaly_score": 3.778,
  "measurements": [],
  "classification": null,
  "category": "bottle",
  "threshold": 1.7923,
  "heatmap_url": "/art/badcases/D02/api_runs/xxxx.png",
  "latency_ms": 776.6
}
```

核心字段（工单要求）：`sample_id / dataset_id / task_type / model_version /
inspection_result.status / defects[] / anomaly_score / measurements[]`。
`classification/category/threshold/heatmap_url/latency_ms` 是不破坏契约的可选证据字段。

- `defects[]` 元素：`class_name`、`confidence`、`bbox=[x1,y1,x2,y2]`（像素坐标）。
- `measurements[]` 元素：`item / measured_mm / reference_mm /
  tolerance_min_mm / tolerance_max_mm / status`，单位统一 mm。
- 不适用字段一律 `null` 或 `[]`，**不伪造尺寸、检测框或分割掩码**。

## 2. D02 / D03 映射规则（关键纪律）

| 数据集 | status | anomaly_score | defects | measurements | 说明 |
|---|---|---|---|---|---|
| D02 异常检测 | 阈值判定 NG/OK | 图像异常分数（距离分） | `[]` | `[]` | PatchCore 只给图像分数+像素热力图，无检测框/缺陷类别实例，不用热力图连通域伪造 bbox |
| D03 铸件分类 | OK/NG | `null`（类别概率不与距离分混用） | NG 时 1 条 `bbox=null` 的图像级分类记录；OK 时 `[]` | `[]` | D03 无 bbox/像素 mask；完整 OK/NG 概率放 `classification`；Grad-CAM 仅解释关注区域，不是真实掩码 |
| 测量（#23） | 公差判定 | `null` | `[]` | 真实/合成测量项 | 无标定与标准件真实尺寸 GT 时 `measured_mm=null` 或 `[]`，不宣称真实精度 |

`measurement.status` 由公差自动判定：超出 `[min,max]` 为 `NG`，区间内为 `OK`；
缺实测值或任一边界时为 `UNKNOWN`；`NaN/Inf` 统一降级为 `null`，保证 JSON 合法且不编造。

## 3. HTTP 接口

服务启动（项目根、yolo 环境）：

```powershell
D:\Miniconda3\envs\yolo\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### 3.1 上传图片统一推理

```
POST /api/v1/vision/inspect?dataset_id=D02&category=bottle
Content-Type: multipart/form-data
file=<图片>
```

- `dataset_id`：当前支持 `D01`、`D02`、`D03`；`D04/D05`（音频，数据未到位）返回 `501` 结构化错误，不返回 Mock。
- D02 必须带 `category=bottle|screw`（非法类别返回 422）。
- D01 检测可选表单字段 `conf`（默认 0.25，越界返回 400）：每个检测框映射为带像素 `bbox` 的 `defects`，
  检出 ≥1 框判 `NG`；0 框按模型工作点记 `OK`，并在 `message` 明确“未检出≠绝对合格、存在漏检、需人工复核”。
  D01 没有单一图像异常距离分，`anomaly_score=null`，也不拿最高置信度冒充。
- 可选 `model_version`、`sample_id`。

curl 示例：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vision/inspect?dataset_id=D03" \
  -F "file=@cast.png"

# D01 目标检测（conf 为可选表单字段）
curl -X POST "http://127.0.0.1:8000/api/v1/vision/inspect?dataset_id=D01" \
  -F "conf=0.25" -F "file=@20085291_test.jpg"
```

D01 真实返回示例（2026-12-28，锁定 test 样例 20085291，与专用 `/api/d01/detect/sample` 同权重同结果）：

```json
{
  "sample_id": "20085291_test.jpg",
  "dataset_id": "D01",
  "task_type": "visual_inspection",
  "model_version": "yolov8n-d01-v0.1.0",
  "inspection_result": {"status": "NG"},
  "defects": [
    {"class_name": "short", "confidence": 0.8701,
     "bbox": [202.8, 267.2, 251.7, 293.3]}
  ],
  "anomaly_score": null,
  "measurements": [],
  "classification": null,
  "threshold": 0.25,
  "message": "模型检出 9 个缺陷框（conf=0.25），判为 NG；框坐标为原图像素坐标。"
}
```

> 追溯落库：统一端点会把结构化 `output` 写入 predictions 表；D01 的 base64 画框图
> （`annotated_data_url`，约百 KB/张）仅用于专用接口即时显示，在统一端点落库前剥离，
> 统一响应本身也不携带该字段，避免追溯库快速膨胀。

### 3.2 按服务器路径推理

```
POST /api/v1/vision/inspect/path
{"dataset_id": "D02", "category": "screw",
 "input_path": "datasets/.../000.png", "case_id": "D02_TEST_0000"}
```

### 3.3 统一错误结构

```json
{"ok": false, "error": {"code": "INVALID_IMAGE", "message": "..."}}
```

- 损坏图片/非图片字节：`400 INVALID_IMAGE`（V12，服务不崩溃，`/api/health` 仍 200）。
- 模型缺失：`404 MODEL_NOT_FOUND`；输入文件不存在：`400 FILE_NOT_FOUND`。
- 未接入数据集：`501 NOT_IMPLEMENTED`；其他推理异常：`500 INFERENCE_FAILED`。

旧接口 `/api/predict`、`/api/predict/path` 保持不变，前端四页面与既有测试不受影响。

## 4. 与工单测试用例 V04–V07、V12 的对应

| 用例 | 覆盖方式 |
|---|---|
| V04 D02 正常/异常判定 | `test_d02_anomaly_mapping_*`、`test_d02_normal_mapping_ok`、`test_api_d02_unified_inspect` |
| V05 D02 热力图输出 | 接口返回 `heatmap_url`，`test_api_d02_unified_inspect` 断言 `/art/` 路径；真实热力图由 `_save_d02_heatmap` 落盘 |
| V06 D03 OK/NG 分类 | `test_d03_ng/ok_*`、`test_api_d03_unified_inspect` |
| V07 NG 召回/F1 | 属批量评测指标，由 `evaluate_d03` 与 test_clean 报告保证（基线 Recall_NG=0.9934、F1_NG=0.9967），非单图接口测试 |
| V12 损坏输入不崩溃 | `test_v12_corrupt_image_returns_4xx_and_service_alive` |
| D01 检测框统一契约（NG/bbox/0框提示/conf 校验/路径） | `test_d01_detections_map_to_bbox_defects_and_ng`、`test_d01_zero_boxes_is_ok_with_miss_risk_message`、`test_api_d01_unified_inspect`、`test_api_d01_unified_rejects_bad_conf`、`test_api_d01_path_unified_inspect` |
| 未接入能力不造假（D04 音频 501） | `test_unconnected_dataset_still_returns_501_not_fake` |
| 路径服务化 | `test_api_d03_path_unified_inspect`、`test_api_d01_path_unified_inspect` |

> 说明：`measurements` 的公差判定只是数据契约逻辑；工单03-1 任务④要求的相机标定、
> 亚像素边缘、几何测量与真实/synthetic 精度验证在 #23 中实现，二者不能混为“已具备测量精度”。

## 5. 复现测试

```powershell
cd C:\Users\caolisheng\Desktop\工单\工单02
D:\Miniconda3\envs\yolo\python.exe -m pytest tests/test_visual_contract.py -q
# 全量回归
D:\Miniconda3\envs\yolo\python.exe -m pytest -q
```

2026-12-25 实测：新增文件 `11 passed`；全量 `41 passed`（含工单02 既有 30 项）。

2026-12-28 更新：D01 目标检测并入统一契约（`visual_from_d01` + 上传/路径两端点 +
`conf` 校验 + 模型缺失 404 + 落库前剥离 base64 图），新增/改写 6 条契约用例，
`tests/test_visual_contract.py` 共 16 条；全量 **115 passed**。真实 HTTP 冒烟
`POST /api/v1/vision/inspect?dataset_id=D01` 对 20085291 返回 NG/9 框，首框
`short 0.8701 [202.8,267.2,251.7,293.3]`，与专用 D01 接口一致。
