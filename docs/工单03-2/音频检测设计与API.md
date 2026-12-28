# 工单03-2 水泵音频异常检测与跨工况泛化 — 设计与 API

> 分支：`feature/03-2-audio`（从 `feature/03-4-diagnosis` 切出，复用同一工单02仓库）
> 数据：D04 MIMII DUE Pump，本机实测 **7218** 个 wav / 约 2.2GB，16kHz、单声道、10s、PCM16。
> 最后更新：2026-12-28

## 0. 一句话结论（诚信边界）

数据到位后，本工单完成了**可复现的数据管线、normal-only AutoEncoder、按设备隔离的 CNN 对照、
四档合成噪声实验、统一推理 API 与可点击网页**。但必须如实说明：

- 当前 v1 模型在 D04 上**区分度弱**（AE 源域 AUROC 0.568、目标域 0.495；99 分位阈值下异常召回接近 0），
  **未达到“可替代人工”的验收线**。这些是真实预测结果，不是占位，也没有用测试异常训练 AE 后再在同一测试集报分。
- D05 独立跨工况数据集**仍未到位**；`target_test` 只是 D04 内部的目标域（domain shift），
  **不能等同于 D05，也不能宣称已通过 D05 跨数据集泛化**。
- 噪声样本全部是**人工合成加噪**（`synthetic_gaussian_*`），不是真实现场录音。
- 异常分数 `anomaly_score` 与置信度 `confidence` 是两个不同字段，**都不是校准概率**。

## 1. 数据协议与防泄漏（对应一票否决②）

文件名（实测）：

```
section_00_source_train_normal_0000_serial_no_000_water.wav
section_00_source_test_anomaly_0000.wav
section_00_target_test_normal_0001.wav
```

| 划分 | 数量 | 标签 | 用途 |
|---|---:|---|---|
| fit_normal（train, section 00–04） | 5015 | 全 normal | AE 拟合 + Mel 归一化统计 |
| val_normal（train, section 05） | 1003 | 全 normal | 阈值/归一化验证，不参与梯度 |
| source_test | 600 | 300 正常 / 300 异常 | 源域最终评估 |
| target_test | 600 | 300 正常 / 300 异常 | D04 内部目标域偏移评估 |

- 清单：`datasets/D04_MIMII_Pump/processed/manifest.csv`（相对路径，入库；wav 与 Mel 缓存不入库）。
- `src/audio/dataset.py::check_no_leakage` 校验各集合 sample_id 无交集、训练/验证不含异常标签。
- 每条 wav 是独立 10s 录音；若以后切长音频，按原始录音分组划分，不随机切，避免同录音片段跨训练/测试。
- 有监督 CNN 因官方 `train/` 无异常标签，只能在 `source_test` 内按 **section 留一交叉验证**，
  属于“使用测试目录异常标签的有监督对照实验”，与 AE 的 normal-only 协议不同，**不混称为同一 Baseline 提升**。

## 2. 预处理与特征（任务1）

`src/audio/config.py::AudioConfig`（版本 `audio_preprocess.v1.0`）：

- 统一 16kHz、单声道；短音频尾部补零、长音频默认中心裁剪（`split_chunks` 支持切片聚合）。
- STFT：`n_fft=1024, hop=512, win=1024`；Log-Mel `n_mels=64, fmax=8000`；MFCC `n_mfcc=20`。
- 读取用 `soundfile`，重采样用已随 torch 安装的 `torchaudio`，**未额外联网安装 librosa**。
- `FeatureExtractor.extract_file` 返回 Mel 与元数据（原始采样率/时长/帧数）。

## 3. 模型与阈值（任务2）

- `models.ConvAutoEncoder`：三次下采样/上采样的卷积自编码器，异常分数=每条样本 Mel 的平均重构 MSE。
- `models.MelCNN`：Log-Mel CNN，用于有监督对照（BCEWithLogits）。
- 阈值（`threshold_version=normal_val_quantile.v1.0`）：
  **仅**由 section05 正常验证集重构误差的 99 分位确定（实测 `0.33536`，经验正常误报率 1.10%），
  不在 source/target 测试集上选阈值。
- 训练：20 epoch、batch 64、Adam 1e-3、seed 42、GPU，约 80s。

### 真实指标（同一测试集，详见 `reports/audio/`）

| 模型 / 集合 | AUROC | AUPRC | 异常Recall | F1 | 正常误报率 | 混淆 TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---|
| AE source_test | 0.568 | 0.599 | 0.003 | 0.007 | 0.000 | 300/0/299/1 |
| AE target_test | 0.495 | 0.485 | 0.007 | 0.013 | 0.003 | 299/1/298/2 |
| CNN 留一section OOF（对照） | 0.475 | 0.494 | 0.340 | 0.399 | 0.363 | 191/109/198/102 |

CNN 分折：held 00 AUROC 0.579 / Recall 0.590；held 01 0.460 / 0.010；held 02 0.389 / 0.420，
说明跨设备（section）分布差异大、模型不稳定。**当前没有可声称“优于”的工单02 音频 Baseline
（工单02 阶段 D04 为空、未产出模型与指标），本版是第一个可复现实测基线 v1。**

## 4. 噪声鲁棒性（任务3）

`evaluate_noise.py` 对同一批 600 条 source_test 波形人工加高斯噪声，阈值固定不重调：

| 条件 | AUROC | 异常Recall | 正常误报率 | F1 |
|---|---:|---:|---:|---:|
| clean | 0.568 | 0.003 | 0.000 | 0.007 |
| 10dB | 0.556 | 0.003 | 0.000 | 0.007 |
| 0dB | 0.552 | 0.000 | 0.000 | 0.000 |
| -5dB | 0.550 | 0.000 | 0.000 | 0.000 |

每条评估记录 `augmentation=synthetic_gaussian_*`；SpecAugment（频带/时间遮挡）与音量扰动见 `augment.py`。
真实环境噪声需另行采集并以 `real_noise` 标记，不得用合成噪声冒充。

## 5. 跨工况（任务4，D05 选做）

- 已实现 D04 内部 `source → target` 域偏移评估（上表 target_test），并保留按 section/domain/属性
  （如 `water`、`serial_no`）分组的清单能力。
- **D05（独立工况/数据集）未到位**：保留 `datasets/D05_MIMII_DUE/` 与本设计，不输出 D05 指标、
  不宣称跨工况泛化通过。后续数据到位后按“同设备/同工况不跨训练测试”的原则补测，并可尝试域归一化/域适配。

## 6. 统一 API（任务5）

服务：`uvicorn src.api.main:app --host 127.0.0.1 --port 8000`，网页 `http://127.0.0.1:8000/audio.html`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/audio/info` | 模型是否就绪、阈值/版本、已落盘指标 |
| GET | `/api/v1/audio/samples?group=&label=&section=&limit=` | 列出真实样本 |
| POST | `/api/v1/audio/predict/sample` | body `{"sample_id": "..."}`，按清单推理 |
| POST | `/api/v1/audio/predict` | multipart 上传 wav |
| GET | `/api/v1/audio/visualize?sample_id=` | 波形+Log-Mel PNG |

统一响应（字段与工单示例对齐）：

```json
{
  "sample_id": "section_00_source_test_anomaly_0000",
  "dataset_id": "D04",
  "task_type": "audio_anomaly_detection",
  "model_version": "audio_ae_v1.0",
  "prediction": {
    "status": "normal",
    "anomaly_score": 0.3274,
    "confidence": 0.3451,
    "raw_reconstruction_error": 0.287081,
    "threshold": 0.335356,
    "needs_review": false
  },
  "features": {"sample_rate": 16000, "duration_seconds": 10.0, "n_mels": 64},
  "inference_time_ms": 165.8,
  "augmentation": "clean"
}
```

字段口径（红线④）：

- `raw_reconstruction_error`：模型直接输出的重构 MSE（无界、可复算）。
- `anomaly_score`：以阈值为中心做 sigmoid 校准到 (0,1)，阈值点对应 0.5；**不是异常概率**。
- `confidence = 2*|anomaly_score-0.5|`：离决策边界的归一化间隔，越贴近阈值越低；**不是置信概率**。
- 贴近阈值（低间隔）在网页提示人工抽查/复核；`needs_review` 为辅助标志。

错误码（A08/A09，服务不崩）：

| HTTP | error_code | 触发 |
|---:|---|---|
| 422 | `AUDIO_EMPTY` | 上传 0 字节 |
| 422 | `AUDIO_UNREADABLE` | 损坏/无法解码/无有效采样点 |
| 404 | `SAMPLE_NOT_FOUND` | sample_id 不在清单 |
| 503 | `MODEL_NOT_READY` | 权重未训练 |
| 500 | `AUDIO_INFERENCE_ERROR` | 其他推理异常（记日志） |

## 7. 复现命令

```powershell
$env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"
# 1) 清单 + Mel 缓存（首次几分钟，缓存不入库）
python -m src.audio.data_cache
# 2) AE 训练/阈值/源域目标域评估/Badcase
python -m src.audio.train_ae --epochs 20
# 3) CNN 按 section 留一对照
python -m src.audio.train_cnn_cv
# 4) 四档合成噪声评估
python -m src.audio.evaluate_noise
# 5) 服务与网页
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

产物：`models/audio/autoencoder_v1.pt`（权重，不入库）、
`reports/audio/metrics_ae_v1.json`、`metrics_cnn_cv_v1.json`、
`noise_robustness_v1.json`、`badcases_ae_v1.csv`、`reports/audio/figures/*.png`。

## 8. 下一步优化方向（当前弱指标的诚实归因）

1. pump 弱异常在整段平均 MSE 下被正常稳态能量淹没：尝试帧级/频带加权误差、正常特征高斯建模、
   更适合机械声的特征（MFCC 统计量、谱质心/平坦度）或 AST 等预训练模型。
2. 阈值缺少“异常验证集”：可在按 section 隔离的前提下划出阈值校准 section（含异常），
   但必须与最终测试 section 分开，不能在同一测试集选阈值又报成绩。
3. 跨 section/目标域下降明显：补 serial/工况均衡、域归一化或域适配；D05 到位后做正式跨数据集验证。
4. 所有误报/漏报需人工听辨复核后再改标或增强，禁止用合成噪声冒充实录、禁止自动编造根因。
