# AI 工具使用记录（工单02 第四章）

- 使用人：曹力升
- AI 工具：豆包 AI 编程助手（对话式代码/文档辅助，工单所列 ChatGPT/Cursor/Copilot 同类工具）
- 主要使用时间：2026-12-24 至 2026-12-25
- 配套仓库：`C:\Users\caolisheng\Desktop\工单\工单02`，当前 `main` 分支，20 个 Conventional Commits 提交

> **记录口径（如实说明）**
> 1. 下表“输入 Prompt”为根据实际协作会话与 Git 提交整理的**代表性指令/任务摘要**，不是逐字全文；完整对话以豆包会话记录为准，建议本人导出或关键节点截图后与本文件一并归档。
> 2. 代码、脚本、文档初稿主要由 AI 生成；**曹力升负责提出目标与约束、在本机真实运行、反馈报错、做方案取舍（如先做 D02、不联网下载、不得用测试标签调阈值、先补收尾文档）并对结果复核**。凡尚未由本人完成的人工核验（Golden 签字、截图、演示视频），本表一律标“待完成”，不记为已完成。
> 3. AI 给出的 Badcase 根因属于“待验证假设”的，已在评测报告中与“已验证事实”分开，不能直接作为最终人工结论。

---

## 一、AI01–AI06 应用台账（对应工单 4.1）

| 编号 | 解决的问题 | 代表性输入（Prompt/任务） | AI 产出 | 人工修改/决策与验证 | 最终结果与证据 |
|---|---|---|---|---|---|
| AI01 | 数据集结构解析、处理代码 | “接入 MVTec bottle/screw”“D03 去泄漏”“按工单做数据质量检查” | `src/data/d02_mvtec.py`、`scripts/prepare_d02.py`、`scripts/dedupe_leakage_d03.py`、数据质量报告生成逻辑 | 本人确认复用本机已有 MVTec 目录、不联网下载；运行脚本核对样本数与 Mask 关联；D03 选择按 MD5 剔除跨集重复 | D02 772 张（450/79/243）、D03 7348 张并剔除 64 个重复；见 `reports/data_quality_D02_v1.0.md`、`data_versions/D0{2,3}_manifest_v1.0.json`。提交如 `51ea85c`、`cd894f5` |
| AI02 | 基线模型代码开发 | “实现 D02 PatchCore 训练/推理”“D03 分类基线”“能独立训练、推理、可运行” | `src/vision/patchcore_d02.py`、`train_d02.py`、`d02_dataset.py`，D03 ResNet18 训练/推理代码 | 本人在 RTX 4070 + yolo 环境实际训练；要求阈值只能来自正常验证集、不得偷看 test；确认记忆库子采样等简化并接受在报告中写明局限 | D02 权重 `memory_bank.pt`（234.4MB）、D03 `resnet18-d03-v0.1.0.pt`（42.7MB）；`thresholds.json`；提交 `d679d5f` 等 |
| AI03 | Golden Test Set 用例生成 | “按工单生成 D02/D03 Golden，固定种子，不能用模型分数挑样本” | `src/data/build_golden_d02.py`、D03 Golden 构建脚本、JSONL Schema、版本与审核 CSV | 本人确定先做 D02/D03；配额（normal25/tiny41/local24/large10）与面积阈值由配置固定；**人工抽检尚未执行，审核字段为空** | D02 100 条、D03 100 条：`golden_test_set/D0{2,3}_*/cases.jsonl`、`versions/`、`review/`。提交 `97ce2fe`。**验收目标“抽检通过率≥95%”需本人抽检后才能填写** |
| AI04 | MVP 前后端开发 | “把 D02 接入工作台四个页面”“中文界面、真实接口、不要 Mock 冒充推理”“网页打不开排查” | FastAPI 路由泛化（D02/D03）、`schemas.py`、`inference.html`/`evaluation.html`/`datasets.html`、`app.js`、启动 bat | 本人双击/命令行启动并反馈“网址打不开”，共同定位为后台进程被回收/端口占用；要求未接入的 D01/D04 明确返回 501 而非假数据 | 四页面可操作，`/api/health` 正常；静态产物挂载修复 Golden 文件 404；提交 `22a2e15`、`8f921e6` |
| AI05 | Badcase 归因与优化建议 | “分析 D02 漏检/定位失败原因”“区分事实和假设”“形成可追溯证据” | 评测脚本的 Badcase 采集、四联图、`badcase_records.jsonl`、评测报告中的根因分析初稿 | 本人查看案例网格图确认热力图与 GT 对齐；确认“阈值保守、224 分辨率、随机 patch 子采样”等为有数据支撑的结论，其余优化方向列为假设 | D02 test 15 组、golden 12 组证据；D03 3 个 NG 漏检；`badcases/D0{2,3}/`、`reports/D02_evaluation_*.md`。提交 `9f88c45` |
| AI06 | Git 提交信息与变更说明 | “提交代码”“按规范写 commit”“关机前先保存进度” | Conventional Commits 中文提交信息、WIP 提交、`.gitignore` 规则（忽略 `*.pt`、raw 数据） | 本人确认提交；明确禁止强推覆盖他人（多人协作仓库场景）；本仓库暂无远程，未推送 | 20 个提交，如 `feat(d02): ...`、`fix(...)`、`test(d02): ...`、`docs: ...`；`git log --oneline` 可查 |

---

## 二、4.2 三项 AI 实战任务完成情况

### 任务一：AI 辅助生成 Golden 测试集

- **使用的核心 Prompt（依据工单参考 Prompt 落地）**：要求按数据集任务类型生成唯一 `case_id`、数据集/版本、输入路径、真实标签、场景与难度、预期输出与判定标准，输出 JSONL；不得编造样本和标签，无法从数据确定的字段标记待人工确认。
- **AI 结果**：
  - D02：仅使用官方类别、缺陷类型与 GT Mask 面积分层，固定 `seed=20261225`，生成 100 条（GT05 正常 25、GT06 局部 24、GT07 微小 41，另含大面积 10）。
  - D03：按 OK/NG 与易错/去泄漏口径生成 100 条。
  - 每条含 `case_id/dataset_id/dataset_version/task_type/input_path/ground_truth/scenario/difficulty/expected_output/review_status`。
- **人工修改/复核记录**：
  - 已完成的人工决策：配额、面积阈值、随机种子、“不使用模型分数筛选”的原则。
  - **待完成（需曹力升本人）**：在 `golden_test_set/review/D02_human_review.csv`、`D03_human_review.csv` 填写抽检人、日期、是否正确、修正意见；建议抽检比例 ≥20%，并保存抽检记录与通过率。未签字前 `review_status=pending`。
- **证据**：`golden_test_set/D02_MVTecAD/cases.jsonl`、`golden_test_set/D03_Casting/cases.jsonl`、`golden_test_set/versions/*.json`、`golden_test_set/*/changelog.md`、`golden_test_set/manifest.jsonl`。

### 任务二：AI 辅助开发白盒调试工作台

- **使用的核心 Prompt（依据工单参考 Prompt 落地）**：实现数据集管理、算法配置、检测结果分析、评测与实验追溯四个页面；统一布局与中文导航；D02/D03 展示视觉任务；展示模型版本、数据集版本、运行时间；支持检测结果与 Badcase 查看；前端经 FastAPI 获取真实数据；不得用静态模拟数据伪装真实推理。
- **AI 结果**：
  - 后端 `src/api/main.py` 支持 D02/D03 的预测、批量评测、指标、Badcase、Golden、实验追溯；D01/D04 未接入时返回明确的 501。
  - 前端 `frontend/` 四个页面，D02 支持类别选择、分数-阈值条、热力图、Golden 抽样与 Badcase 三联图。
  - 自动化测试 `tests/test_d02.py`、`tests/test_api.py` 等共 30 项通过。
- **人工修改/复核记录**：
  - 本人实际启动服务并访问页面，反馈“网址打不开”，排查为进程回收/端口占用，补充了 `启动工作台.bat` 与端口排查说明。
  - **待完成**：按 `docs/演示脚本与截图清单.md` 逐页操作并截图/录屏；AI 生成的前端代码需本人能讲解接口与数据流（工单要求人工检查与接口联调）。
- **证据**：`frontend/*.html`、`src/api/main.py`、`启动工作台.bat`、`docs/部署运行文档.md`、提交 `22a2e15`。

### 任务三：AI 辅助 Badcase 分析与测试报告生成

- **使用的核心 Prompt（依据工单参考 Prompt 落地）**：按“是否误检/漏检/定位偏差、真实与预期差异、可能技术原因、需补充证据、优化方向、是否纳入下一版 Golden”结构分析；缺少证据不得断言根因；区分已验证事实与待验证假设。
- **AI 结果**：
  - D02 真实 Badcase：test 15 组（漏检 FN 8、定位失败 LOC 7，误报 FP=0），golden 12 组；每组含输入、GT Mask、热力图、预测区域、分数与阈值、记录 JSON。
  - D03：3 个 NG 漏检样本与混淆矩阵。
  - 汇总进 `docs/测试执行记录_TC01-TC26.md` 与评测报告。
- **人工修改/复核记录**：
  - 本人查看案例网格图确认可视化与 GT 对齐；根因中“阈值由正常 val 99% 分位导致偏保守”“screw 微小纹理缺陷在 224 分辨率与随机 patch 子采样下不敏感”有指标/样本支撑，列为已验证方向；更细的标注/光照成因需补充实验，列为假设。
  - **待完成**：在 `badcases/D02/badcase_records.jsonl` 与 D03 记录中补 `reviewed_by`/人工结论（如工单模板要求），并由本人确认优化方向。
  - **缺口**：工单 3.2 要求三类核心 Badcase——D01 视觉误检漏检、D02 定位不准、D04 音频不稳定。当前仅 D02（定位）与 D03（分类错误）有真实案例，**D01、D04 两类因数据未接入缺失**。
- **证据**：`badcases/D02/20261225_133811/`、`badcases/D02/20261225_134303/`、`badcases/D03/20261224_162838/`、`reports/figures/D02_cases_*.png`、`reports/D02_evaluation_*.md`。

---

## 三、4.3 AI 工具使用记录表（按工单字段）

> 每一行对应一个可核验的工作单元。“验收证据”均为仓库内真实路径或可复现命令。

| 使用时间 | 使用工具 | 对应任务 | 输入 Prompt（代表性） | AI 输出 | 人工修改/判断 | 最终结果 | 验收证据 |
|---|---|---|---|---|---|---|---|
| 2026-12-24 | 豆包 | D03 数据接入与去泄漏 | “接入铸件数据集并防止重复泄漏” | 解析、MD5 去重、test_clean 生成 | 确认按产品/内容去重口径 | 7348 张，剔除 64 重复，clean=651 | `scripts/dedupe_leakage_d03.py`、D03 manifest |
| 2026-12-24 | 豆包 | D03 基线训练评测 | “跑出真实 Accuracy/P/R/F1，不许编造” | ResNet18 训练与评测、Badcase | 本机训练并核对混淆矩阵 | clean Acc 0.9954、F1 0.9967 | `reports/metrics/D03_*_20261224_162838.json` |
| 2026-12-24 | 豆包 | D03 Golden 与 API | “生成 100 条 Golden 并在页面展示” | Golden JSONL、API、前端初版 | 运行接口、反馈页面问题 | Golden F1 0.9928，接口可查 | `golden_test_set/D03_Casting/`、`src/api/main.py` |
| 2026-12-25 上午 | 豆包 | D02 数据与训练 | “继续 D02，复用本机数据，省流量” | MVTec 解析、PatchCore 训练脚本 | 确认 bottle/screw 范围与阈值口径；午饭关机前要求先提交 | 训练脚本与 WIP 提交 `d679d5f`，权重本地保存 | `configs/d02_mvtec.yaml`、`src/vision/` |
| 2026-12-25 下午 | 豆包 | D02 评测排障 | “继续 D02”（修复 AUPRO 解包、Badcase 字段错误） | 评测脚本 bug 修复、指标与证据落盘 | 重跑命令、确认结果真实 | test Image AUROC 0.9358 等，15 组 Badcase；提交 `9f88c45` | `reports/D02_evaluation_test_*_20261225_133811.md` |
| 2026-12-25 | 豆包 | D02 Golden | “构建 D02 Golden，不能用分数挑样本” | 配额抽样、版本/changelog/审核 CSV | 确认 seed 与面积分层阈值 | 100 条 Golden，golden AUROC 0.9163；提交 `97ce2fe` | `golden_test_set/D02_MVTecAD/` |
| 2026-12-25 | 豆包 | 工作台 D02 接入与测试 | “把 D02 接入前后端并补测试” | API 泛化、三个页面改造、14 项测试 | 全量回归发现 1 个旧接口回归并修复 | 30 passed；提交 `22a2e15` | `tests/`、`frontend/` |
| 2026-12-25 | 豆包 | 收尾文档 | “先补工单02收尾文档/测试记录” | 部署、测试记录、AI 记录、总报告、演示脚本 | 本人选择“先文档、不下载大数据”的顺序；**待本人复核签字** | `docs/` 下文档 | 本目录 |

---

## 四、AI 实际解决的问题与人工不可替代项（答辩口径）

**AI 解决的工程问题：**

1. 快速搭建 D02/D03 从数据解析、训练、评测到 API/页面的成套骨架，减少重复样板代码。
2. 定位并修复评测脚本中的返回值解包、DataFrame 行访问、静态文件挂载 404、接口回归等具体 bug。
3. 自动生成 Golden 分层抽样、指标复算脚本、Badcase 证据目录与文档初稿，保证产物结构统一、可追溯。

**人工判断与验证（必须由曹力升本人掌握并在答辩说明）：**

1. 数据范围、去泄漏策略、阈值不使用测试标签、Golden 不使用模型分数等**防作弊口径**。
2. 所有指标均在本机真实数据/模型上跑出，并通过留存预测 CSV 复算一致。
3. Golden 人工抽检与签字、Badcase 最终根因确认、演示录屏、Git 远程与 Tag 仍需本人完成。
4. 能讲清每条链路：原始样本 → 数据版本/划分 → 模型版本与参数 → 预测 CSV → 指标/Badcase → 页面/报告。

> 工单明确：AI 使用的核心评价不是使用次数，而是“AI 解决了什么问题、生成了什么成果、人工做了哪些判断、最终如何验证”。本节即按此组织；未完成项已显式标注，请勿在答辩中表述为“全部人工核验通过”。
