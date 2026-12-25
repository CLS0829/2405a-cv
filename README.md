# 工业产品多模态智能质检系统 MVP（工单02）

> 工单：工业制造-工业产品多模态智能质检与未知缺陷诊断系统 · 工单02【MVP 验证型】
> 目标：把 **D01 DeepPCB 缺陷检测、D02 MVTec AD 视觉异常检测、D03 铸件 OK/NG 分类、D04 MIMII Pump 音频异常检测**（D05 跨工况选做）整合为**可运行、可评测、可追溯**的原型。
>
> **红线：所有指标来自真实数据与真实模型预测；不使用 Mock 冒充推理，不用训练集结果冒充测试集，不编造准确率。未接入的数据集明确标注“未接入”。**

---

## 1. 当前进度（2026-12-25）

| 模块 | 状态 | 真实结果 |
|---|---|---|
| 工程骨架 / Git 规范 | ✅ | 标准目录、`.gitignore`、`requirements.txt`、main/develop/feature 分支、Conventional Commits，本地 20 个提交 |
| D02 MVTec AD（bottle+screw） | ✅ 全链路 | 772 张（450/79/243）；PatchCore 基线；test Image AUROC 0.9358 / Pixel AUROC 0.9912 / AUPRO 0.8948；Golden 100 条；Badcase 证据 |
| D03 铸件 OK/NG 分类 | ✅ 全链路 | 7348 张，去泄漏 test_clean=651；ResNet18；Accuracy 0.9954 / F1_NG 0.9967；Golden 100 条；3 个漏检 Badcase |
| Golden Test Set | 🟡 待人工签字 | D02/D03 各 100 条，标签真实、版本与审核表齐备；**人工抽检字段尚未填写** |
| Web 工作台（四个页面） | ✅ 已接入 D02/D03 | 数据集、算法配置、检测分析、评测与白盒追溯；FastAPI 真实接口；未接入数据集返回 501 |
| 自动化测试 | ✅ 30 passed | `pytest -q`，覆盖数据/指标/Golden/API/推理/参数校验 |
| 部署与收尾文档 | ✅ 初稿 | `docs/` 下部署、TC01–TC26 测试记录、AI 使用记录、验收总报告、演示脚本 |
| D01 DeepPCB | ⛔ 未接入 | 数据约 66MB，待 WiFi 下载后实现 YOLO 基线（TC01/08/09 等阻塞） |
| D04 MIMII Pump 音频 | ⛔ 未接入 | 数据较大，待下载后实现音频基线（TC04/14–16 等阻塞） |
| D05 跨工况 | ⛔ 选做未开始 | 依赖 D04 |
| Git 远程 / Tag / 演示视频 | ⏳ 待本人完成 | 暂无远程地址与 Tag；演示脚本已就绪，需本人录屏 |

> **工单 5.4 提示**：因 D01/D04 两个必做数据集尚未实际接入、Golden 人工核验未签字、Git 远程未配置，**当前不能宣称工单02整体验收通过**。详见 [`docs/MVP验收总报告.md`](docs/MVP验收总报告.md) 第 5–7 节。

---

## 2. 快速开始

环境：Windows + Python 3.11 + PyTorch 2.4.1+cu121（开发机使用 `D:\Miniconda3\envs\yolo\python.exe`，RTX 4070）。

```powershell
Set-Location "C:\Users\caolisheng\Desktop\工单\工单02"
$py = "D:\Miniconda3\envs\yolo\python.exe"   # 或已激活的 python

# 自动化测试
& $py -m pytest -q

# 数据准备（D02 需先把本机 MVTec bottle/screw 复制到 raw，详见部署文档）
& $py scripts/prepare_d02.py --config d02_mvtec.yaml
& $py scripts/prepare_d03.py
& $py scripts/dedupe_leakage_d03.py

# 训练（权重 *.pt 不进 Git，换机需重训或单独拷贝）
& $py scripts/train_d02.py
& $py scripts/train_d03.py

# 评测（test / golden）
& $py scripts/evaluate_d02.py --source test
& $py scripts/evaluate_d02.py --source golden
& $py scripts/evaluate_d03.py --source test_clean
& $py scripts/evaluate_d03.py --source golden

# 仅用已保存预测 CSV 复算 D03 指标（不加载模型，验证可复现）
& $py scripts/evaluate_d03.py --from-predictions `
  "experiments/predictions/D03_test_clean_resnet18-d03-v0.1.0_20261224_162838.csv"

# 启动工作台：浏览器打开 http://127.0.0.1:8000/
& $py -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

也可直接双击 **`启动工作台.bat`**（按脚本所在目录定位，优先使用 yolo 环境）。

完整数据获取、权重路径、端口占用排查见 [`docs/部署运行文档.md`](docs/部署运行文档.md)。

---

## 3. 实测 Baseline 指标（真实测试集）

| 数据集 | 来源 / run | 样本数 | 关键指标 |
|---|---|---|---|
| D02 | test `20261225_133811` | 243 | Image AUROC 0.9358，Pixel AUROC 0.9912，AUPRO 0.8948，F1 0.6468 |
| D02 | golden `20261225_134303` | 100 | Image AUROC 0.9163，Pixel AUROC 0.9928，AUPRO 0.8924 |
| D03 | test_clean `20261224_162838` | 651 | Accuracy 0.9954，Precision_NG 1.0，Recall_NG 0.9934，F1_NG 0.9967 |
| D03 | golden `20261224_102347` | 100 | Accuracy 0.9900，F1_NG 0.9928 |

D03 test_clean 混淆矩阵（OK/NG）：`[[198, 0], [3, 450]]`。
所有指标可由 `experiments/predictions/` 下预测 CSV 与 `reports/metrics/` 下 JSON 重新计算。

---

## 4. 目录结构

```text
工单02/
├─ configs/                # d02_mvtec.yaml 等配置（阈值/种子/配额）
├─ src/
│  ├─ data/                # D02/D03 解析、划分、Golden 构建
│  ├─ vision/              # PatchCore、ResNet18 模型与训练
│  ├─ evaluation/          # 指标、评测、Badcase 采集
│  ├─ audio/               # D04 占位（未实现）
│  └─ api/                 # FastAPI（main.py / schemas.py）
├─ frontend/               # 四个页面 + assets/app.js
├─ scripts/                # prepare/train/evaluate/download 入口
├─ tests/                  # 30 项 pytest
├─ datasets/               # 原始/处理数据（不入库；D01/D04/D05 为占位）
├─ models/                 # *.pt 权重与模型注册（不入库）
├─ golden_test_set/        # D02/D03 JSONL、人工审核 CSV、版本、changelog
├─ experiments/predictions/# 逐样本预测 CSV（指标复算依据）
├─ reports/                # 评测报告、指标 JSON、图、数据质量报告
├─ badcases/               # 原图/GT/热力图/记录 JSON
├─ data_versions/          # 数据 manifest
├─ docs/                   # 部署、测试记录、AI 记录、总报告、演示脚本
└─ 启动工作台.bat
```

---

## 5. 文档索引（`docs/`）

1. [部署运行文档](docs/部署运行文档.md)：环境、数据/权重获取、训练评测、启动与端口排查。
2. [测试执行记录 TC01–TC26](docs/测试执行记录_TC01-TC26.md)：逐条状态、证据路径、复现命令；D01/D04 用例如实标阻塞。
3. [AI 工具使用记录](docs/AI工具使用记录.md)：AI01–AI06、三项实战任务、Prompt/产出/人工复核台账。
4. [MVP 验收总报告](docs/MVP验收总报告.md)：16 项交付矩阵、10 条红线自查、补齐清单。
5. [演示脚本与截图清单](docs/演示脚本与截图清单.md)：按工单 5.5 三步的录屏/截图操作脚本。

---

## 6. Golden 人工核验（不可跳过）

- `golden_test_set/review/D02_human_review.csv`
- `golden_test_set/review/D03_human_review.csv`

当前 `reviewed_by/reviewed_at/结论` 为空，需本人抽检 ≥20% 并填写。**签字前 Golden 状态为 `pending`，不宣称已通过人工验收。**

---

## 7. Git 与版本

- 分支：`main`（稳定）、`develop`（集成）、`feature/*`（数据/视觉/评测等）。
- 提交信息遵循 Conventional Commits（`feat/fix/test/docs/refactor`）。
- 计划 Tag（应在对应能力真正齐备后打，不提前空打）：
  `v0.1.0` 数据接入、`v0.2.0` 多任务基线、`v0.3.0` 评测与 Golden、`v1.0.0` MVP 验收。
- **待办**：创建远程仓库（Gitee/GitHub）、推送并补充仓库地址；当前仅本地 Git。

---

## 8. 后续：D01/D04 与工单03

- D01 DeepPCB：YOLO 检测，mAP@0.5/P/R/F1，检测类 Badcase（框/IoU/置信度）。
- D04 MIMII Pump：音频特征与异常基线，AUROC/AUPRC/F1/Recall，波形频谱与工况对比。
- 工单03（视觉增强/音频跨工况/多模态融合/VLM+RAG）尚未开工，且应在工单02同一测试集 Baseline 之上做对照优化；D02 当前最直接的优化靶子是 screw 微小缺陷高漏检与保守阈值。
