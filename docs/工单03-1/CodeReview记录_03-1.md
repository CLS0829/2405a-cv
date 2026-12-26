# 工单03-1 Code Review 记录

- 分支：`feature/03-1-vision`
- 审查区间：基线 Tag `wo03-1-v0.1-baseline`（`36ecedc`）至当前 `HEAD`
- 审查方式：**AI 辅助自查 + 自动化测试 + 命令核查**；人工 Review 需曹力升/协作同学/老师完成并在第四节签字。

> **诚信边界（重要）**
> 工单要求“至少 3 次有实质内容的 Code Review”。本文件第一至三节是开发过程中**真实执行的 AI 自查/问题修复复盘**，可作为“AI 代码审查工具留痕”（工单 3.2 表中“AI 代码审查工具：留存审查记录和修改记录”）。
> 但 **AI 自查不能替代人工 Code Review**，也不能伪造他人“批准/LGTM”。第四节的 3 次人工评审记录当前为**待填写**，必须由实际审阅人补充意见与签名/日期。

---

## 一、Review 轮次总览

| 轮次 | 主题 | 覆盖提交/模块 | 方式 | 结论 |
|---|---|---|---|---|
| CR-01 | 数据泄漏与“测试集调参”红线 | D02 分辨率/种子实验、D03 消融与阈值、split 脚本 | 读代码 + 核对阈值来源 + 预测 CSV | 未发现用 test/Golden 选超参；阈值与 best epoch 均来自 val/正常验证集 |
| CR-02 | 测量计量诚信、单位与异常处理 | `src/vision/measurement/`、测量 API、标定 CLI | 单测 + 中文路径/极性/UNKNOWN 专项排查 | 开发中发现并修复 3 个真实缺陷；修复后 22 项测量测试通过 |
| CR-03 | 可解释性边界、Schema/API 与权重加载 | Grad-CAM、`visual_contract.py`、`src/api/main.py`、predictor | 静态检索 + 全量回归 | 未发现把热力图当真实 mask、未发现 Mock 指标；记录 3 条后续建议 |

---

## 二、CR-01：数据泄漏与测试集调参审查

**审查重点（工单 3.1 Code Review 第 1、2 条）**：是否存在训练/测试泄漏；是否用测试集参与模型调参、阈值或早停。

**核查内容与证据：**

1. D03 固定去泄漏口径：`test_clean.csv`（651）由官方 test 剔除与训练集 MD5 重复样本得到；训练 `train.csv`（5638）、验证 `val.csv`（995）。去重逻辑见 `src/data/leakage_d03.py`、`scripts/dedupe_leakage_d03.py`。
2. D03 消融 `scripts/run_d03_ablation.py`：
   - 每个 epoch 的指标来自 `val`（`collect_probs(model, val_dl, ...)`），按 **val F1** 保存 best checkpoint 与早停；
   - 阈值函数 `best_f1_threshold / max_recall_with_precision_floor` 的入参是 **val 概率**（`val_y, val_p`）；
   - `test_clean` 仅在训练、checkpoint、阈值全部锁定后推理一次（脚本中 `test_csv`/`collect_probs(...test_dl...)` 位于阈值选择之后），并同时保留固定 0.5 与 val 阈值两种**报告口径**，不据 test 结果回改。
3. D02 E1/E2：阈值仍由正常验证集分位数校准；256 分辨率与多种子实验使用同一 `test.csv`/Golden，配对 bootstrap 与 McNemar 在 `scripts/` 评测分析中完成，未按 test 分数挑模型。详见 `E1_D02分辨率256对照实验.md`、`E2_D02采样种子稳健性.md`。
4. Golden 不参与训练/阈值，仅用于最终抽样（`00_基线冻结与实验方案.md` 第 2 节纪律）。

**发现与处置：**

- 未发现阻断性泄漏或 test 调参。
- 记录一个**口径风险（非违规）**：D03 `val` 与 `test_clean` 的 NG 占比不同（val 564/995≈56.7%，test 453/651≈69.6%，去重改变了分布），且错误为个位数，val 阈值迁移到 test 不稳定（weightoff 的 val 最优 0.8 阈值使 test FN 由 1 回升到 2）。已在 D03 报告第 4 节明确“阈值不稳、主口径保持 0.5、需更大校准集”，避免把 val 阈值包装成稳定提升。

**复算命令：**

```powershell
$env:PYTHONPATH="."
D:\Miniconda3\envs\yolo\python.exe -m pytest tests/test_d03_data.py -q
# 从留存预测 CSV 复算，不重新推理：
D:\Miniconda3\envs\yolo\python.exe scripts\evaluate_d03.py `
  --from-predictions experiments/predictions/D03_test_clean_ablation_weightoff_20261225_162811.csv
```

---

## 三、CR-02：精密测量单位、标定与异常处理审查

**审查重点（工单 3.1 第 3、4 条）**：单位是否统一为 mm；是否正确做相机标定/校正；缺标定、坏图、透视异常时是否静默输出无效尺寸。

**开发中真实发现并已修复的问题（复盘）：**

1. **Windows 中文路径静默失败**：`cv2.imwrite/imread` 对含“工单”的非 ASCII 路径返回失败/`None`，导致标注图不落盘、标定 CLI 读不到图。
   - 修复：写图改 `cv2.imencode(...).tofile()`，读图改 `np.fromfile + cv2.imdecode`（`run_measurement_synthetic_demo.py`、`calibrate_camera.py`）。
   - 复核：全仓检索 `cv2.imread(`/`cv2.imwrite(` 已无残留（检索 0 命中）。
2. **前景极性反转导致测到画布外框**：早期 `segment_foreground` 用“白色像素面积是否过半”反转极性，大工件占比 >0.5 时把背景当前景，矩形被测成约 49×29mm 的错误外框。
   - 修复：改为统计图像**四周边框**亮度判断亮/暗背景（`src/vision/measurement/edges.py`）。
3. **UNKNOWN 原因未进 warnings**：缺像素当量时具体原因只在 `message`，未同步到结构化 `warnings`。
   - 修复：`unknown()` 同步追加警告，便于 API 调用方程序化判断。

**计量诚信核查：**

- 所有毫米值必须由 `scale_mm_per_pixel` 或标定/参考长度换算；缺当量时 `measured_mm=null` + `status=UNKNOWN`，禁止像素冒充毫米（`engine.py`、`geometry.py`）。
- 合成标定 RMS、fx/fy 误差仅证明标定算法在理想投影数据上正确；报告与文档均标注 `data_source=synthetic`，**未宣称 ±0.10mm 真实精度**（无棋盘格实拍与标准件 GT）。
- 坏图/低对比/无轮廓/严格透视均走 UNKNOWN 或 API 4xx，不返回伪造尺寸；API 错误码 `INVALID_IMAGE/INVALID_SPECS/CALIBRATION_NOT_FOUND/INVALID_CALIBRATION/MEASUREMENT_FAILED`。

**验证：** `tests/test_measurement.py`（18）+ `tests/test_measurement_api.py`（4）通过；合成报告 `reports/measurement/latest.json` 与 5 张标注图可查。

---

## 四、CR-03：可解释性边界、统一契约与服务化审查

**审查重点（工单 3.1 第 5、6 条）**：是否把模型关注热力图错误标注为真实缺陷掩码；测试指标能否由代码重新计算；接口是否可运行、是否 Mock。

**核查内容：**

1. Grad-CAM `src/vision/gradcam.py` 与出图脚本/报告均在标题、JSON `disclaimer`、文档中声明“仅为分类关注区域，D03 无像素 mask，不是分割结果，不计算 IoU”。未发现把 CAM 输出命名/描述为“缺陷掩码/像素定位 GT”。
2. 统一结果契约 `src/schemas/visual_contract.py` 在工单02 八字段上以**可选字段**扩展测量/异常信息，未破坏既有接口；测量端点不加载模型、不写 predictions 表，属于真实 CV 计算。
3. `src/api/main.py` 检索 `mock/fake/dummy` 仅命中“D01 未接入时明确 501、**绝不返回 Mock 检测框**”的注释；D02/D03/测量均调用真实推理/算法。
4. D03 推理器 `predict_d03.py` 从 checkpoint 读取 `backbone`，旧工单02 权重无该字段时默认 `resnet18`，向后兼容；`weights_only=False` 仅加载本地自训练权重（来源可信），后续若引入外部权重应改为 `weights_only=True` 并校验来源。
5. 全量回归：`pytest -q` → **77 passed**（2026-12-26）。

**后续建议（非阻断，记入待办）：**

- R3-1：若把 Grad-CAM/异常热力图接入 Web 工作台，前端文案需同样标注“关注区域/异常响应，非像素级缺陷标注”，避免答辩误读。
- R3-2：D03 消融目前单种子，发版 `v0.3.0` 前补 3–5 种子均值/方差；`ablation_weightoff.pt` 未更新 `latest` 是有意为之。
- R3-3：测量模块当前适用于高对比单工件/给定 ROI；复杂背景需接 D01 检测框或前端 ROI，透视平面需标定板单应校正。

---

## 五、人工 Code Review 记录（**待实际审阅人填写，不得由 AI 代签**）

> 建议至少 3 次，可分别请同学/老师按下面重点审阅；每次对应明确 commit 区间或文件，留下审阅意见与修改闭环。

### 人工评审 1：数据与实验纪律

- 审阅人：__________　日期：__________
- 对应范围：D02 `E1/E2` 提交 `08af64d/a48a120/fc6550c/a8eb3d7`；D03 `50ff48a`；`scripts/run_d03_ablation.py`、`src/evaluation/d03_threshold.py`
- 重点：是否存在测试集调参、阈值是否只来自 val、显著性结论是否克制。
- 意见：

  ________________________________________________________________

- 是否要求修改 / 复核结果：__________　签名：__________

### 人工评审 2：测量算法与 API

- 审阅人：__________　日期：__________
- 对应范围：`d4459bd`、`6553cef`；`src/vision/measurement/`、`src/api/main.py` 测量端点、`scripts/calibrate_camera.py`
- 重点：mm 换算与公差、UNKNOWN/错误码、中文路径处理、是否误称真实精度。
- 意见：

  ________________________________________________________________

- 修改闭环 commit（如有）：__________　签名：__________

### 人工评审 3：可解释性、契约与测试

- 审阅人：__________　日期：__________
- 对应范围：`c3c9c7e`、`ae68496`、`8d8c3a4`；Grad-CAM、`visual_contract.py`、测试与报告
- 重点：CAM 是否被误当分割 mask、Schema 兼容性、77 项测试是否可复跑、指标能否由 CSV 重算。
- 意见：

  ________________________________________________________________

- 修改闭环 commit（如有）：__________　签名：__________

> 若课程使用 Gitee/GitHub PR，可把上述范围分别开 PR，把平台上的 Review 截图/导出链接补充到本节；本仓库当前无远程，故先以本地 commit 区间 + 纸质/表格签字留痕。
