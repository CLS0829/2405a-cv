# 工单04 API 接口文档

- 在线交互式文档：服务启动后访问 `http://<host>:8000/docs`（Swagger UI，可直接填 token 调试）。
- 统一错误：业务错误返回结构化 JSON（如 `{"error_code":"MODEL_NOT_READY", ...}` 或 `{"ok":false,"error":{...}}`）；鉴权错误为 `401 {"code":"UNAUTHORIZED"}` / `403 {"code":"FORBIDDEN"}`。

## 1. 部署运维端点（工单04 新增）

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| GET | `/api/health` | 公开 | 存活探针，返回 status/version/git_commit/uptime |
| GET | `/api/ready` | 公开 | 就绪探针，检查数据库；异常返回 503 |
| GET | `/api/version` | 公开 | 应用名、版本、commit、设备、鉴权开关 |
| GET | `/metrics` | Nginx 限内网 | Prometheus 文本指标：请求量/耗时/在途数 |

## 2. 业务接口分组

| 模块 | 代表路径 | 说明 |
|---|---|---|
| 基础数据 | `GET /api/datasets`、`/api/models`、`/api/golden/{id}`、`/api/badcases` | 数据集/模型/Golden/坏例查询 |
| 统一视觉 | `POST /api/v1/vision/inspect`（multipart：`file,dataset_id,conf`） | D01/D02/D03 统一契约；返回 `result.status/defects/measurements/classification` |
| 视觉路径样本 | `POST /api/v1/vision/inspect/path` | 按服务器样本路径推理 |
| D01 PCB | `/api/d01/*`（样本、检测、E4 对照、模板差分、FP 复核） | 含 `/api/d01/fp-review/*` 人工复核保存（reviewer） |
| 测量 | `POST /api/v1/measurement/measure` | 尺寸/公差测量（未标定返回 UNKNOWN） |
| 音频 D04 | `GET /api/v1/audio/info`、`/samples`、`POST /predict/sample`、`POST /predict`、`GET /visualize` | 异常分/置信度/阈值/波形 Mel |
| 多模态融合 | `POST /api/v1/fusion/inspect` | 关联+规则融合+冲突/低置信门控 |
| 智能诊断 | `POST /api/v1/diagnosis/report` 等 | 证据化报告、门控、注入防护、HTML |
| 任务/记录 | `/api/tasks`、批量评测等 | 任务创建与历史 |

## 3. 鉴权与角色（`QC_AUTH_ENABLED=1` 时）

请求头二选一：

```
Authorization: Bearer <token>
X-API-Key: <token>
```

角色层级：`viewer < inspector < reviewer < admin`。

- GET/HEAD：任意已认证角色。
- 检测/上传/融合/诊断/建任务等写操作：`inspector` 及以上。
- FP 复核/审核/批准（路径含 `review/approve/audit/sign`）：`reviewer` 及以上。
- 管理/回滚/备份恢复（`/api/admin`、`rollback/backup/restore`）：`admin`。
- 健康检查、`/docs`、静态页面与前端资源公开。

> 说明：这是单机教学型 Token-RBAC，令牌通过环境变量配置；企业生产应替换为统一身份服务/JWT 与审计。

## 4. 调用示例

视觉检测（移动端 `m.html` 同款）：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/vision/inspect \
  -H "Authorization: Bearer $INSPECTOR_TOKEN" \
  -F "dataset_id=D01" -F "conf=0.25" \
  -F "file=@test.jpg"
```

音频上传：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/audio/predict \
  -H "Authorization: Bearer $INSPECTOR_TOKEN" \
  -F "file=@pump.wav"
```

就绪与指标：

```bash
curl http://127.0.0.1:8000/api/ready
curl http://127.0.0.1:8000/metrics
```

## 5. 版本与兼容

- 统一视觉 Schema：`VisualInspectionResponse`（可选扩展字段，向后兼容工单02 响应）。
- 融合规则版本 `fusion_rules.v1.0`、关联 Schema `inspection_pair.v1.0`；音频预处理 `audio_preprocess.v1.0`、模型 `audio_ae_v1.0`。
- 接口变更应升版本号并在 `docs/` 记录；数据库为幂等 `CREATE TABLE IF NOT EXISTS`，暂无破坏性迁移。
