# 工业产品多模态智能质检系统 MVP（工单02）

> 工单编号：人工智能CV-工业制造-工业产品多模态智能质检与未知缺陷诊断系统-002
> 目标：把 **D01 DeepPCB 缺陷检测、D02 MVTec AD 视觉异常检测、D03 铸件 OK/NG 分类、D04 MIMII Pump 音频异常检测**（D05 跨工况选做）整合为**可运行、可评测、可追溯**的原型系统。
>
> 本仓库坚持一条红线：**所有指标必须来自真实数据与真实模型预测，不使用 Mock 数据冒充推理结果，不提前编造准确率。**

---

## 1. 当前进度（诚实状态）

| 模块 | 状态 | 说明 |
|---|---|---|
| 工程骨架 / Git 规范 | ✅ 已完成 | 标准目录、`.gitignore`、`requirements.txt`、main/develop/feature 分支、Conventional Commits |
| D03 数据解析/质检/分组划分/清单 | ✅ 代码+单测 | 损坏图、缺失标签、重复文件、同源增强分组防泄漏、固定种子复现；**待真实数据运行** |
| D03 Golden Test Set 构建器 | ✅ 代码完成 | 分层抽样 JSONL、人工审核 CSV、版本与变更记录；**待真实数据生成并人工抽检** |
| D03 ResNet18 训练/推理 | ✅ 代码完成 | 迁移学习、类别加权、模型注册、统一推理结构；**待真实数据训练出 Baseline** |
| D03 评测/Badcase/报告 | ✅ 代码完成 | Accuracy/Precision/Recall/F1、混淆矩阵、预测落盘可复算、FP/FN 记录与待验证根因 |
| FastAPI + SQLite 追溯 | ✅ 代码+单测 | 数据集/模型/任务/预测/评测/Badcase/追溯接口；13 个自动化测试通过 |
| Web 白盒工作台（四页面） | 🚧 待接入 | 接口已就绪，前端页面联调在下一阶段 |
| D01/D02/D04/D05 | 📋 已登记 | 下载脚本与各基线按 D03 样板复制（D04 Zenodo 可直连） |

> 说明：当前仓库**尚未放入真实数据集**，因此还没有产生任何真实准确率数字。
> 这是有意为之——工单一票否决项禁止用训练集结果、Mock 或编造指标冒充 Baseline。

---

## 2. 目录结构

```text
industrial-qc-mvp/
├── datasets/                 # D01~D05 原始/处理数据（大文件不进 Git）
│   └── D03_Casting/{raw,processed,splits}
├── golden_test_set/          # 黄金测试集 JSONL、人工审核、版本
├── configs/                  # 各任务 YAML 配置（当前 d03_casting.yaml）
├── models/                   # 权重与模型注册（*.pt 不进 Git）
├── src/
│   ├── common/               # 路径、配置、日志、种子、SQLite
│   ├── data/                 # 数据解析、质检、划分、Golden 构建
│   ├── vision/               # D01 YOLO / D02 PatchCore / D03 ResNet18
│   ├── audio/                # D04/D05（后续）
│   ├── evaluation/           # 指标、Badcase、报告
│   └── api/                  # FastAPI 统一接口
├── frontend/                 # 白盒调试工作台（四页面）
├── tests/                    # pytest 用例（对应 TC 编号）
├── experiments/              # 训练历史、预测 CSV、qc_mvp.db
├── badcases/                 # 错误样本证据与根因记录
├── reports/                  # 数据质量报告、评测报告、混淆矩阵
├── data_versions/            # 数据集清单与版本 manifest
├── scripts/                  # 下载/准备/训练/评测入口
└── docs/                     # 部署、AI 使用记录、测试记录
```

---

## 3. 环境安装

已验证环境：Windows 11 + Python 3.11.18 + RTX 4070 Laptop（8GB）+ CUDA 12.1。

```powershell
conda activate yolo
# 若需自建环境：
# conda create -n qc python=3.11 -y
# pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

---

## 4. D03 数据获取（需要 Kaggle 登录，约 7348 张）

数据集：**Casting Product Image Data for Quality Inspection**（水泵叶轮铸件，300×300 灰度，
`train/test × ok_front/def_front`；训练 OK 2875 / NG 3758，测试 OK 262 / NG 453）。

### 方式 A：浏览器下载（最简单）

1. 登录 Kaggle，搜索 `casting product image data`（作者 Ravirajsinh Dabhi），或访问：
   <https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product>
2. 点击 **Download** 得到 zip（约数百 MB）。
3. 导入并自动解压归位：

```powershell
python scripts/download_d03.py --zip "C:\Users\你\Downloads\archive.zip"
python scripts/download_d03.py --status
```

### 方式 B：Kaggle API

将 `kaggle.json` 放到 `C:\Users\你\.kaggle\kaggle.json`，然后：

```powershell
pip install kaggle
python scripts/download_d03.py --kaggle
```

> 原始 `raw/` 目录只读保留；脚本只读取与建立清单，不移动、不删除原图。

---

## 5. 一键跑通 D03 端到端闭环

```powershell
# 1) 解析 -> 质检 -> 分组防泄漏划分 -> manifest -> Golden 候选集
python scripts/prepare_d03.py

# 2) 训练 ResNet18（4070 上约数分钟~十几分钟，12 epoch）
python scripts/train_d03.py

# 3) 在官方测试集上评测（指标 + 预测CSV + 混淆矩阵 + Badcase + 报告）
python scripts/evaluate_d03.py --source test

# 4) 在 Golden Test Set 上评测
python scripts/evaluate_d03.py --source golden

# 5) 不加载模型，仅用已保存预测复算指标（验证 TC23 可复现）
python scripts/evaluate_d03.py --from-predictions "experiments/predictions/<某个预测文件>.csv"
```

产物：

- 划分：`datasets/D03_Casting/splits/{train,val,test}.csv`
- 数据质量报告：`reports/data_quality_D03_v1.0.md`
- Golden：`golden_test_set/D03_Casting/cases.jsonl`、`golden_test_set/review/D03_human_review.csv`
- 权重/注册：`models/D03_Casting/`（`*.pt` 不进 Git）
- 预测明细：`experiments/predictions/*.csv`
- 评测报告：`reports/D03_evaluation_*.md`
- Badcase：`badcases/D03/<run_id>/<badcase_id>/`（原图 + `record.json`）

### Golden 人工核验（不可跳过）

`prepare_d03.py` 生成的 Golden 标签来自官方目录，`review_status=pending_human_review`。
请至少抽检 20%（CSV 中 `suggest_20pct_audit=yes`），在 `D03_human_review.csv` 填写
`human_label/reviewer/review_date/agreement`。**人工核验完成前，报告不会声称 Golden 已全部核验。**

---

## 6. 启动后端与工作台

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- 接口文档（Swagger）：<http://127.0.0.1:8000/docs>
- 主要接口：
  - `GET /api/datasets`、`GET /api/models`、`GET /api/evaluations`
  - `POST /api/predict`（上传图片）、`POST /api/predict/path`
  - `POST /api/tasks`（批量评测任务）、`GET /api/tasks/{id}`
  - `GET /api/predictions?case_id=...`（结果反查数据/模型/参数/任务）
  - `GET /api/badcases`、`GET /api/golden/D03`

前端四页面工作台完成后由同一服务在根路径托管。

---

## 7. 测试

```powershell
$env:QC_MVP_DB="$env:TEMP\qc_mvp_test.db"
python -m pytest tests/ -q
```

当前覆盖：D03 标签/路径解析、损坏文件不崩溃、重复检测、分组防泄漏、种子复现，
以及 API 参数校验（422）、模型缺失（404）、任务创建、追溯结构、未接入任务不返回 Mock（501）。

---

## 8. 复现与版本

- 数据划分种子、训练超参、git commit、CUDA/torch 版本均记录在
  `experiments/D03/<run>/train_meta.json` 与 `models/D03_Casting/registry.jsonl`。
- 分支：`main`（稳定）、`develop`（集成）、`feature/*`（数据/视觉/音频/UI/评测）。
- 计划 Tag：`v0.1.0` 数据接入、`v0.2.0` 多任务基线、`v0.3.0` 评测与 Golden、`v1.0.0` MVP 验收。
- 远程仓库：本地 Git 已初始化；推送到 Gitee/GitHub 后在此补充仓库地址。

---

## 9. 后续复制到 D01/D02/D04

D03 已沉淀“数据解析 → 划分 → Golden → 训练 → 评测 → Badcase → API → 报告”模板，
其余任务按同一契约实现：

- **D01 DeepPCB**：YOLO 检测，指标 mAP@0.5/P/R/F1，Badcase 聚焦小目标/相似缺陷/标注。
- **D02 MVTec AD**：PatchCore，Image/Pixel AUROC，异常热力图与 Mask 定位。
- **D04 MIMII Pump**：Log-Mel + CNN，AUROC/AUPRC/F1/Recall，噪声与误报漏报分析。
- **D05 MIMII DUE（选做）**：按工况/环境分组统计指标衰减。
