# 工业产品智能质检系统 MVP 验收总报告（工单02）

- 项目根目录：`C:\Users\caolisheng\Desktop\工单\工单02`
- 报告日期：2026-12-25
- 当前版本：D02 `patchcore-d02-v0.1.0`、D03 `resnet18-d03-v0.1.0`
- 代码状态：`main` 分支，20 个 Conventional Commits 提交，工作区干净（本批文档提交后更新）

---

## 0. 一句话结论

**D02 视觉异常检测与 D03 铸件分类两条链路已真实打通并可复算、可追溯、可在 Web 工作台演示；但工单要求的 D01 DeepPCB 与 D04 MIMII Pump 尚未接入，Golden 人工审核尚未签字、Git 远程/Tag 与演示视频尚未完成。按工单 5.4，当前状态不能判定工单02整体验收通过。** 本报告不把缺失项记为完成，补齐清单见第 7 节。

---

## 1. 端到端链路（对应工单 3.1 指标一）

| 链路 | D02 MVTec AD | D03 Casting |
|---|---|---|
| 数据读取与校验 | 772 张，图像/Mask 关联，0 损坏 | 7348 张，0 损坏，MD5 去重 64 组 |
| 划分 | seed=42，train450/val79/test243 | 按产品组划分；test715，去泄漏 test_clean651 |
| 模型训练 | PatchCore（wide_resnet50_2，记忆库≤20000/类） | ResNet18 二分类 |
| 阈值/决策 | 仅用正常 val 分位数（image 0.99 / pixel 0.999） | argmax + 置信度 |
| 批量评测 | test 与 golden 均真实跑通 | test_clean 与 golden 均真实跑通 |
| 预测落盘 | `experiments/predictions/D02_*.csv` | `experiments/predictions/D03_*.csv` |
| 报告/图/Badcase | md+json+png+证据目录 | md+json+混淆图+证据目录 |
| 工作台展示 | 推理热力图、评测指标、Badcase 三联、Golden 抽样 | 分类结果、指标、Badcase、Golden |
| 指标可重算 | CSV 重算 Image AUROC=0.935777，一致 | `--from-predictions` 重算 Acc/P/R/F1，一致 |

统一实验追溯字段：`run_id`、数据集版本、模型名/版本、参数（配置文件）、起止时间、预测文件、指标 JSON、失败样本清单、日志，均可由 `reports/`、`experiments/`、`data_versions/`、`models/*/registry.jsonl` 与 API 反查。

---

## 2. Baseline 实测指标（对应工单 3.1 指标二）

> 全部来自真实测试集预测，未使用训练集结果冒充，未用测试标签反调阈值。

### 2.1 D02 MVTec AD（bottle + screw，无监督异常检测）

| 来源 | 样本数 | Image AUROC | Pixel AUROC | AUPRO | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| test（run `20261225_133811`） | 243 | **0.9358** | **0.9912** | **0.8948** | 1.0000 | 0.4780 | 0.6468 | 0.6091 |
| golden（run `20261225_134303`） | 100 | 0.9163 | 0.9928 | 0.8924 | — | — | — | — |

test 图像级混淆矩阵（行=真实，列=预测；顺序正常/异常）：`[[61, 0], [95, 87]]`。

分类别看：

- bottle（83 张）：Image AUROC 1.0，阈值下召回 1.0，混淆 `[[20,0],[0,63]]`。
- screw（160 张）：Image AUROC 0.8539，阈值下召回约 0.20，`manipulated_front/scratch_head/thread_side/thread_top` 等微小纹理缺陷存在较多漏检。

**已验证的保守阈值成因**：每类正常 val 仅 31/48 张，99% 分位接近 val 最大值；叠加 224 输入分辨率与随机 patch 子采样（替代 greedy coreset），导致图像级判定偏保守。该结论与 Badcase 证据一致；更细的标注/光照成因列为待验证假设。

### 2.2 D03 铸件 OK/NG 分类

| 来源 | 样本数 | Accuracy | Precision_NG | Recall_NG | F1_NG |
|---|---|---|---|---|---|
| test_clean（run `20261224_162838`） | 651 | **0.9954** | **1.0000** | **0.9934** | **0.9967** |
| golden（run `20261224_102347`） | 100 | 0.9900 | — | — | 0.9928 |

test_clean 混淆矩阵（顺序 OK/NG）：`[[198, 0], [3, 450]]`，即 3 个 NG 漏检、OK 零误报。

> 说明：原始 test 为 715 张，其中 64 张与训练集存在相同 MD5（数据泄漏），因此以去泄漏的 test_clean=651 作为主口径；全量结果仍保留在历史报告中。

### 2.3 D01 / D04 / D05

未接入，无指标。工单要求的 D01 `mAP@0.5/Precision/Recall/F1`、D04 `AUROC/AUPRC/F1/Recall`、D05 分工况指标**当前为空，不得填写估算或 Mock 数值**。

---

## 3. Golden Test Set 与 Badcase

### 3.1 Golden

| 数据集 | 数量 | 构成 | 标签依据 | 人工审核 |
|---|---|---|---|---|
| D02 | 100 | 正常25 / 微小41 / 局部24 / 大面积10（GT05–GT07） | 官方类别、缺陷类型、GT Mask 面积分层；seed=20261225；不使用模型分数 | **待本人抽检签字（pending）** |
| D03 | 100 | OK/NG 分层，含易错样本 | 官方目录标签 + 去泄漏分组 | **待本人抽检签字（pending）** |

每条含唯一 `case_id`、数据集/版本、输入路径、Ground Truth、场景、难度、预期输出、`review_status`；版本与变更见 `golden_test_set/versions/`、`changelog.md`，跨集索引 `manifest.jsonl`（200 行）。

### 3.2 Badcase

- D02 test：15 组（漏检 FN 8、定位失败 LOC 7、误报 FP 0），每组含原图、GT Mask、JET 热力图、预测区域、分数/阈值与 `record.json`；golden 另存 12 组。
- D03：3 个 NG 漏检样本与混淆矩阵。
- 汇总索引：`badcases/D02/badcase_records.jsonl`、`badcases/D02/badcases_*.csv`、`badcases/D03/`。

工单 3.2 要求三类核心 Badcase：**D01 视觉误检漏检（缺）、D02 定位不准（有）、D04 音频不稳定（缺）**。当前只覆盖其中一类半（D02 定位、D03 分类错误）。

---

## 4. 工程化与工作台

- 四个页面：数据集管理、算法基线配置、检测结果分析、评测与白盒追溯，中文界面，经 FastAPI 读取真实产物；D01/D04 未接入时接口明确返回 501，不使用 Mock 冒充。
- 统一接口：`/api/predict`、`/api/predict/path`、`/api/eval/tasks`、`/api/experiments`、`/api/prediction-files`、`/api/badcases`、`/api/golden/*`、`/api/datasets/*` 等。
- 自动化测试：`pytest -q` → **30 passed**（2026-12-25）。
- 启动：双击 `启动工作台.bat` 或 `uvicorn src.api.main:app --port 8000`，详见 [`部署运行文档.md`](./部署运行文档.md)。
- Git：本地 `main`/`develop`/`feature/*` 分支，20 个有效提交，提交信息遵循 Conventional Commits；`.gitignore` 忽略 `*.pt`、原始/处理数据、缓存与密钥。**尚无远程仓库与版本 Tag。**

---

## 5. 工单 5.3 交付物验收矩阵自查

| # | 交付物 | 状态 | 说明 / 缺口 |
|---|---|---|---|
| 1 | Git 项目仓库 | 🟡 部分 | 本地规范、分支与提交完整；**缺远程地址与 v0.1.0/v0.2.0/v0.3.0/v1.0.0 Tag** |
| 2 | 数据集接入代码 | 🟡 部分 | D02/D03 可运行；**D01/D04 未接入**，D05 选做 |
| 3 | 数据集质量报告 | 🟡 部分 | D02/D03 已有；D01/D04 待补 |
| 4 | Golden Test Set | 🟡 部分 | D02/D03 各 100 条且标签真实；**人工核验记录为空**；D01/D04 缺 |
| 5 | 视觉算法基线 | 🟡 部分 | D02/D03 已现场运行；D01 检测基线缺 |
| 6 | 音频算法基线 | ⛔ 缺 | D04 未下载、未实现 |
| 7 | D05 跨工况测试 | ⛔ 选做未做 | 依赖 D04 |
| 8 | 统一模型接口 | 🟡 部分 | 支持 D02/D03 多任务调用；D01/D04 返回未接入 |
| 9 | MVP 原型平台四页面 | ✅ 基本完成 | 四页面可操作、真实接口；待补演示截图/视频 |
| 10 | 自动评测模块 | 🟡 部分 | D02/D03 独立指标且可重算；D01/D04 缺 |
| 11 | Badcase 样本库 | 🟡 部分 | D02/D03 真实案例与归因；**缺 D01 检测类、D04 音频类** |
| 12 | 实验追溯 | ✅ 完成 | 样本/数据版本/模型/参数/预测/指标/日志可关联反查 |
| 13 | 测试用例集 | 🟡 部分 | 已形成 TC01–TC26 执行记录与 30 项自动化测试；D01/D04 相关 TC 标阻塞，待数据 |
| 14 | AI 工具应用记录 | 🟡 初稿完成 | 见 [`AI工具使用记录.md`](./AI工具使用记录.md)；需本人核对并补原始会话/截图 |
| 15 | 部署与运行文档 | ✅ 完成 | 见 [`部署运行文档.md`](./部署运行文档.md) |
| 16 | MVP 演示视频 | ⏳ 待录制 | 已提供 [`演示脚本与截图清单.md`](./演示脚本与截图清单.md)，需本人录屏 |

---

## 6. 工单 5.4 一票否决项自查

| # | 红线 | 当前是否触发 |
|---|---|---|
| 1 | D01–D04 任一必做数据集未实际接入 | **触发风险：D01、D04 未接入** |
| 2 | 只有算法代码、无可运行 MVP 流程 | 不触发（D02/D03 端到端可运行） |
| 3 | 用训练集结果冒充测试集 | 不触发（独立 test、D03 去泄漏、阈值仅来自 val） |
| 4 | Golden 无真实标签或人工核验记录 | **部分风险：标签真实，但人工核验尚未签字** |
| 5 | 指标无法由预测结果重新计算 | 不触发（已实测重算一致） |
| 6 | 模型结果与原始样本、模型版本无法关联 | 不触发（run_id/CSV/版本/参数齐备） |
| 7 | 伪造指标、测试结果或用 Mock 冒充推理 | 不触发（缺失项均如实标注，未造假） |
| 8 | 无 Git 仓库和有效开发过程 | **部分风险：本地有完整历史，但无远程仓库地址** |
| 9 | 未提交测试用例及实际执行记录 | 本次已补 TC 记录；但 D01/D04 用例因缺数据无法执行 |
| 10 | 无真实 Badcase 及归因证据 | **部分风险：D02/D03 有，缺 D01/D04 两类** |

---

## 7. 验收前补齐清单（按优先级）

1. **D01 DeepPCB（约 66MB，建议 WiFi）**：接入解析→YOLO 基线→mAP/P/R/F1→D01 Golden（≥120）→检测类 Badcase（原图/GT 框/预测框/置信度/IoU）。
2. **D04 MIMII Pump（建议 WiFi）**：音频读取与特征（可用 soundfile+scipy/torch 算 Mel，暂不引入 librosa）→异常基线 AUROC/AUPRC/F1/Recall→D04 Golden（≥100）→音频类 Badcase（波形/频谱/分数/工况）。
3. **Golden 人工核验**：本人抽检 D02/D03 各 ≥20%，填写 `review/*_human_review.csv` 并记录日期；D01/D04 接入后同样核验。
4. **Git 收尾**：创建远程仓库并推送；按节点补打 Tag（建议数据接入 v0.1.0、视觉/音频基线 v0.2.0、评测与 Golden v0.3.0、MVP 验收 v1.0.0；Tag 应在对应能力真正齐备后打，不提前空打）。
5. **演示材料**：按演示脚本录制四页面与三条链路，归档截图到 `docs/screenshots/`。
6. **TC25/TC26**：远程克隆复现一次；补一次推理异常故障注入与日志截图。

---

## 8. 复现命令

```powershell
Set-Location "C:\Users\caolisheng\Desktop\工单\工单02"
$py = "D:\Miniconda3\envs\yolo\python.exe"

& $py -m pytest -q
& $py scripts/evaluate_d02.py --source test
& $py scripts/evaluate_d02.py --source golden
& $py scripts/evaluate_d03.py --source test_clean
& $py scripts/evaluate_d03.py --from-predictions `
  "experiments/predictions/D03_test_clean_resnet18-d03-v0.1.0_20261224_162838.csv"
& $py -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

详细步骤、数据获取与端口排查见 [`部署运行文档.md`](./部署运行文档.md)；26 条用例状态见 [`测试执行记录_TC01-TC26.md`](./测试执行记录_TC01-TC26.md)；AI 协作与人工复核见 [`AI工具使用记录.md`](./AI工具使用记录.md)。
