# 工单03-1 任务3：铸件 OK/NG 分类增强、消融与 Grad-CAM 可解释性

- 分支：`feature/03-1-vision`
- 数据集：D03 Casting（去泄漏 `test_clean` 口径）
- 线上稳定版本：`resnet18-d03-v0.1.0`（**本次消融未自动替换 `latest.json`**）
- 消融权重：`models/D03_Casting/ablation_{robust,weightoff,wide50}.pt`（权重不进 Git，仅本地）
- 预测明细：`experiments/predictions/D03_test_clean_ablation_*.csv`
- 指标：`reports/metrics/D03_test_clean_ablation_*.json`、`D03_ablation_summary_*.json`
- Grad-CAM：`reports/figures/d03_gradcam/`
- 测试：新增 14 项，全量 **77 passed**

> **两条红线**
> 1. **禁止用测试集调参**：best epoch、早停、阈值、骨干/增强选择全部只依据 `train/val`；`test_clean` 在配置锁定后只评估一次。报告同时列出 test 数字，但不根据 test 结果回头改模型。
> 2. **Grad-CAM 不是缺陷分割 mask**：D03 只有图像级 OK/NG 标签，没有像素级缺陷标注。热力图只表示“模型分类时关注的区域”，不能当真实缺陷轮廓，也不能计算分割 IoU。

---

## 1. 数据与类别不均衡

| 划分 | 总数 | OK(0) | NG(1) |
|---|---:|---:|---:|
| train | 5638 | 2444 | 3194（56.6%） |
| val | 995 | 431 | 564 |
| test_clean（去同源泄漏） | 651 | 198 | 453 |

训练集 NG 仅比 OK 多约 13 个百分点，属于**温和不均衡**。工单02 的逆频率权重为

\[
w_c=\frac{N}{2N_c},\qquad [w_{OK},w_{NG}]\approx[1.153,\ 0.883],
\]

权重接近 1，因此“类别加权”的预期收益本来就有限——这一点在第 3 节的 `weightoff` 对照中得到印证。

---

## 2. 实验设置（预注册，避免看 test 调参）

所有变体统一：seed=42、图像 224、ImageNet 归一化、Adam(lr=1e-3, wd=1e-4)、最多 12 epoch、patience=4、按 **val F1** 保存最佳权重；测试阈值主口径固定 **0.5**（阈值选择单独在 val 上做敏感性分析，见第 4 节）。

| 变体 | 骨干 | 增强 | 类别加权 | batch |
|---|---|---|---|---:|
| baseline（工单02 v0.1.0） | ResNet18 | baseline（翻转/旋转10°/轻颜色抖动） | 是 | 64 |
| robust | ResNet18 | robust（温和尺度平移/旋转15°/光照/轻模糊与噪声） | 是 | 64 |
| weightoff | ResNet18 | baseline | **否** | 64 |
| wide50 | Wide-ResNet50-2（本机已缓存权重） | baseline | 是 | 32 |

`robust` 增强只模拟固定顶视工况下合理的距离/平移、光照、轻微失焦与传感器噪声，**不使用会凭空改变缺陷形态的强透视扭曲**。

复现：

```powershell
cd C:\Users\caolisheng\Desktop\工单\工单02
$env:PYTHONPATH="."
D:\Miniconda3\envs\yolo\python.exe scripts\run_d03_ablation.py --variants all
# 或单组：--variants robust / weightoff / wide50
```

---

## 3. 消融结果

### 3.1 验证集（用于选择，不看 test）

| 变体 | best epoch | best val F1 |
|---|---:|---:|
| baseline | 1 | 0.9929 |
| robust | 2 | **0.9947** |
| weightoff | 9 | **0.9955** |
| wide50 | 8 | 0.9938 |

按“val F1 最高”的预注册规则，`weightoff` 略优；但四个变体 val F1 差距 ≤0.003，且只跑了单种子，**不能据此断言某一策略稳定更好**。训练日志还显示 lr=1e-3 全量微调时 val 指标在 epoch 间有明显波动（如 wide50 第 6/12 轮 Precision 大幅震荡），说明小数据 + 大骨干的方差偏大。

### 3.2 test_clean 一次性评估（阈值固定 0.5）

| 变体 | Accuracy | Precision(NG) | Recall(NG) | F1(NG) | 混淆矩阵 `[[TN,FP],[FN,TP]]` | FN | FP |
|---|---:|---:|---:|---:|---|---:|---:|
| baseline v0.1.0 | 0.9954 | 1.0000 | 0.9934 | 0.9967 | `[[198,0],[3,450]]` | 3 | 0 |
| robust | 0.9969 | 1.0000 | 0.9956 | 0.9978 | `[[198,0],[2,451]]` | 2 | 0 |
| weightoff | **0.9985** | 1.0000 | **0.9978** | **0.9989** | `[[198,0],[1,452]]` | 1 | 0 |
| wide50 | 0.9923 | 0.9891 | **1.0000** | 0.9945 | `[[193,5],[0,453]]` | 0 | 5 |

混淆矩阵图：

- `reports/figures/D03_cm_test_clean_ablation_robust_20261225_162136_fixed_0.5.png`
- `reports/figures/D03_cm_test_clean_ablation_weightoff_20261225_162811_fixed_0.5.png`
- `reports/figures/D03_cm_test_clean_ablation_wide50_20261226_082254_fixed_0.5.png`

### 3.3 怎么解读（避免过度结论）

1. **差异只有 1–3 个样本，不具统计显著性。** 651 张测试集上 FN 从 3 到 1 的变化，落在二项抽样波动范围内；没有多种子重复与置信区间，不能宣称“weightoff 稳定提升”。
2. **类别加权在本数据集上作用很小。** 不均衡温和（权重仅 1.15/0.88），`weightoff` 单种子下甚至略好，但这不足以否定加权；是否保留应由多种子均值决定，当前代码保留开关并默认开启。
3. **大骨干是另一种权衡，不是“更强就更好”。** wide50 把 NG Recall 拉到 100%（零漏检），但新增 5 个 OK 误报，F1 反而最低。它的 5 个 FP（`cast_ok_0_1865/2330/246/3278/5009`）NG 概率仅 0.57–0.64，都是**刚过阈值的边界误报**，对应更松的决策边界。工业质检中漏检与误报代价不同，是否选择高召回模型取决于业务代价，而不是只看单一 F1。
4. **不自动切换线上模型。** `latest.json` 仍指向经过工单02完整流程的 `resnet18-d03-v0.1.0`；`ablation_weightoff` 仅作为 val 最优实验候选，需多种子复跑/人工复核后再决定是否发 `v0.3.0`。

---

## 4. 阈值选择只用验证集（且证明不能照搬 val 阈值）

`src/evaluation/d03_threshold.py` 提供 val 阈值扫描、val-F1 最优、精度下限约束下最大化召回三个纯函数。

- robust：val-F1 最优阈值就是 **0.5**；精度下限 0.99 方案给出 0.25，但 val 召回没有提升。
- weightoff：0.5 与 0.8 的 val-F1 相同（预测 NG 数都是 559，概率呈两极分布，0.5–0.8 之间几乎无样本）；精度下限方案给出 0.2。
- **反例**：把 weightoff 的 val 最优阈值 0.8 锁到 test，FN 反而从 1 变成 2（见 `D03_..._weightoff_..._val_best_f1_threshold.json`）。

这说明在仅约千张验证集、错误只有个位数时，阈值估计本身不稳定。因此**主报告统一使用与基线一致的 0.5**，阈值扫描只作为敏感性记录；不允许用 test 结果反向挑阈值。

---

## 5. 漏检 / 误检归类（对应工单“对误检、漏检分类归因”）

### 5.1 跨模型漏检重叠（NG 概率，越低越确信为 OK）

| 源文件 | baseline | robust | weightoff | 归类（待人工最终确认） |
|---|---:|---:|---:|---|
| `cast_def_0_150.jpeg` | 0.078 | 0.031 | 0.208 | **三组共同顽固 FN**：缺陷极轻微/与加工反光纹理近似，或潜在目录标签噪声；阈值与加权无法根治 |
| `cast_def_0_1591.jpeg` | 0.100 | 0.005 | 判 NG（救回） | 轻微缺陷/边界样本，不同增强与决策面影响大 |
| `cast_def_0_2102.jpeg` | 0.251 | 判 NG（救回） | 判 NG（救回） | 靠近 0.5 的边界样本，增强/去加权后被修正 |

- **高置信漏检**：150、1591（baseline 概率 <0.11）。模型“自信地犯错”，优先排查标签正确性、拍摄批次差异与该类难例是否不足，而不是简单降阈值。
- **边界漏检**：2102（0.251）。对阈值/增强更敏感，robust 与 weightoff 均修正。
- baseline/robust/weightoff 在 test_clean 上 **FP=0**；wide50 的 5 个 FP 均为低余量边界误报（0.57–0.64），属“OK 表面正常纹理被宽松边界误判”，不是高置信错误。

> 上述根因是**待人工复核的假设**，不是最终标签结论。建议把 `cast_def_0_150` 等加入 Golden 难例复核清单，由人工确认是真实轻微缺陷还是误标；在确认前不修改 Ground Truth。

### 5.2 与 D02 异常检测的分工

D03 是图像级 OK/NG 分类，给不出缺陷位置。对“疑似轻微缺陷/误报”样本，可调用工单03-1 任务2 的 D02 PatchCore 异常分数与热力图做二次复核；但 D02 热力图同样是异常响应，不是像素级 GT 分割。

---

## 6. Grad-CAM 关注区域（仅解释，非缺陷掩码）

实现：`src/vision/gradcam.py`（对最后一个卷积块做梯度加权类激活映射，不依赖第三方 grad-cam 包）；出图脚本 `scripts/run_d03_gradcam.py`。

下图为顽固漏检 `cast_def_0_150`：左为原图，中为模型预测类 `OK` 的 CAM（主要落在下半圈加工反光带），右为真实类 `NG` 的 CAM（响应偏向上部叶片/边缘）。预测类与真实类关注区不一致，且缺陷视觉信号弱，与“高置信漏检”吻合。

![FN150 Grad-CAM](../../reports/figures/d03_gradcam/resnet18-d03-v0.1.0_20261226_082321/FN_D03_TESTCLEAN_0080.png)

下图为高置信 TP，热力集中在外圈可见的边缘磕碰/异常处：

![TP Grad-CAM](../../reports/figures/d03_gradcam/resnet18-d03-v0.1.0_20261226_082321/TP_D03_TESTCLEAN_0429.png)

其余样本（2 个 FN、2 个 TP、2 个 TN）见
`reports/figures/d03_gradcam/resnet18-d03-v0.1.0_20261226_082321/`，
逐样本概率与目标类记录在
`reports/metrics/D03_gradcam_cases_resnet18-d03-v0.1.0_20261226_082321.json`。

**再次声明**：这些彩色区域是模型决策的关注区，**不是真实缺陷分割结果**，不能据此计算像素级精确率/IoU，也不能在报告或前端标注为“缺陷掩码”。

---

## 7. 工程产物与复现

| 类型 | 路径 |
|---|---|
| 骨干工厂 | `src/vision/model.py`（resnet18 / wide_resnet50_2） |
| 增强策略 | `src/vision/d03_dataset.py`（baseline / robust + 噪声模块） |
| 阈值工具 | `src/evaluation/d03_threshold.py` |
| Grad-CAM | `src/vision/gradcam.py` |
| 消融训练/评测 | `scripts/run_d03_ablation.py` |
| CAM 出图 | `scripts/run_d03_gradcam.py` |
| 推理兼容 | `src/vision/predict_d03.py` 从 checkpoint 读 `backbone`，旧权重默认 resnet18 |
| 训练历史/阈值 | `experiments/D03/ablation/<时间戳>_<variant>/` |
| 测试 | `tests/test_d03_gradcam.py`、`test_d03_threshold.py`、`test_d03_augment.py` |

```powershell
# 消融（train/val 选模型，test 一次性评估）
D:\Miniconda3\envs\yolo\python.exe scripts\run_d03_ablation.py --variants all
# Grad-CAM（默认 latest；也可 --model-version ablation_weightoff）
D:\Miniconda3\envs\yolo\python.exe scripts\run_d03_gradcam.py
# 测试
$env:PYTHONPATH="."; D:\Miniconda3\envs\yolo\python.exe -m pytest -q
```

---

## 8. 局限与下一步

1. **单种子、个位数错误**：需补 3–5 个种子的均值±标准差，并做配对显著性/置信区间，再决定是否把 `weightoff` 或 `robust` 发版。
2. **顽固 FN 需人工结论**：`cast_def_0_150` 等先核标签与缺陷等级，再决定补拍/补难例或引入 D02 异常复核；不能用降阈值掩盖。
3. **阈值不稳**：若要在产线调整 NG 阈值，应使用独立的、量更大的校准集，并结合漏检/误报业务代价，而非当前 651 张测试集。
4. **无像素监督**：若工单后续要求缺陷定位/分割指标，需要像素级标注或走 D02 无监督异常定位；Grad-CAM 不能替代。
5. **wide50 代价权衡**：若业务更看重“零漏检”且能接受人工复核 5 个误报，可在多种子验证后把高召回变体作为候选，否则保留轻量稳定的 ResNet18。

## 9. 工单验收对应

- 任务3“对比不同骨干与数据增强、分析类别不均衡、输出混淆矩阵”：第 1–3 节。
- “Grad-CAM 展示关注区域”：第 6 节（仅解释，非 mask）。
- “对误检、漏检分类归因”：第 5 节。
- “禁止测试集调参 / 指标可重新计算”：第 2、4 节，预测 CSV 与脚本均已留存。
