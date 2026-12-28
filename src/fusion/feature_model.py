"""工单03-3 任务4：特征级融合模型（可训练/可推理骨架）。

工单要求特征级融合（拼接/加权/Cross-Attention）至少有一种“可训练、可推理”的模型代码。
当前没有真实 D03 图像 × D04 音频配对样本，因此本模块只交付：

- 明确维度契约的多模态特征拼接融合网络（视觉/音频/尺寸 + 缺失 mask）；
- 真实的 ``train_step``（前向 + CrossEntropy + 反向 + 参数更新）；
- ``predict_proba`` 推理与 state_dict 存取。

红线：网络权重是**随机初始化、未训练**的，``predict_proba`` 输出不具备任何诊断含义，
不得在页面/报告中作为模型预测或融合准确率；真实训练必须等配对数据集并划分
train/val/test 后进行，指标只能来自测试集真实预测。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from .schema import STATUS_NG, STATUS_OK

FEATURE_MODEL_VERSION = "concat_fusion_net.v0.1-untrained"


class ConcatFusionNet(nn.Module):
    """三模态特征投影 -> 拼接（含缺失 mask）-> MLP 二分类。

    每个模态输入为已经由各自特征提取器得到的一维 embedding：
    visual [B, visual_dim]、audio [B, audio_dim]、measurement [B, measure_dim]。
    缺失模态传 None（或对应 mask=0），投影特征置零并通过 mask 位告知网络“缺失”，
    避免把缺失误当成数值为 0 的真实测量。
    """

    def __init__(self,
                 visual_dim: int,
                 audio_dim: int,
                 measure_dim: int = 0,
                 hidden_dim: int = 64,
                 n_classes: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        if visual_dim <= 0 or audio_dim <= 0:
            raise ValueError("visual_dim/audio_dim 必须为正整数")
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.measure_dim = measure_dim
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout

        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.measure_proj = (
            nn.Linear(measure_dim, hidden_dim) if measure_dim > 0 else None
        )
        # 3 个模态各一个有效性 mask 位。
        fused_dim = hidden_dim * 3 + 3
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        self.act = nn.ReLU()

    def _slot(self, x: Optional[torch.Tensor], dim: int,
              mask: Optional[torch.Tensor], batch: int, device: torch.device):
        if x is None:
            feat = torch.zeros(batch, dim, device=device)
            present = torch.zeros(batch, 1, device=device)
            return feat, present, False
        if x.dim() != 2 or x.shape[1] != dim:
            raise ValueError(f"期望特征形状 [B,{dim}]，得到 {tuple(x.shape)}")
        if mask is None:
            present = torch.ones(x.shape[0], 1, device=x.device)
        else:
            present = mask.reshape(-1, 1).to(x.device, dtype=x.dtype)
        # mask=0 的样本特征置零（保留梯度图，简单乘法门控）。
        feat = x * present
        return feat, present, True

    def forward(self,
                visual: Optional[torch.Tensor] = None,
                audio: Optional[torch.Tensor] = None,
                measurement: Optional[torch.Tensor] = None,
                visual_mask: Optional[torch.Tensor] = None,
                audio_mask: Optional[torch.Tensor] = None,
                measure_mask: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        if visual is None and audio is None:
            raise ValueError("视觉与音频不能同时缺失，至少需要一个模态特征")
        ref = visual if visual is not None else audio
        batch = ref.shape[0]
        device = ref.device

        v_raw, v_present, _ = self._slot(visual, self.visual_dim, visual_mask, batch, device)
        a_raw, a_present, _ = self._slot(audio, self.audio_dim, audio_mask, batch, device)

        v = self.act(self.visual_proj(v_raw))
        a = self.act(self.audio_proj(a_raw))

        if self.measure_proj is not None:
            m_raw, m_present, _ = self._slot(
                measurement, self.measure_dim, measure_mask, batch, device)
            m = self.act(self.measure_proj(m_raw))
        else:
            m = torch.zeros(batch, self.visual_proj.out_features, device=device)
            m_present = torch.zeros(batch, 1, device=device)

        fused = torch.cat(
            [v, a, m, v_present, a_present, m_present], dim=1
        )
        logits = self.head(fused)
        return {"logits": logits, "embedding": fused}


@dataclass
class TrainStepResult:
    loss: float
    grad_norm: float


def train_step(model: ConcatFusionNet,
               batch: Dict[str, torch.Tensor],
               optimizer: torch.optim.Optimizer) -> TrainStepResult:
    """单次真实参数更新。

    batch 可含 visual/audio/measurement 特征、对应 mask 与 labels（0=OK,1=NG）。
    返回 loss 与梯度范数，供训练循环记录；不代表模型已具备泛化能力。
    """
    model.train()
    optimizer.zero_grad()
    out = model(
        visual=batch.get("visual"),
        audio=batch.get("audio"),
        measurement=batch.get("measurement"),
        visual_mask=batch.get("visual_mask"),
        audio_mask=batch.get("audio_mask"),
        measure_mask=batch.get("measure_mask"),
    )
    labels = batch["labels"].long()
    loss = nn.functional.cross_entropy(out["logits"], labels)
    loss.backward()
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    )
    optimizer.step()
    return TrainStepResult(loss=float(loss.detach()), grad_norm=grad_norm)


@torch.no_grad()
def predict_proba(model: ConcatFusionNet,
                  visual: Optional[torch.Tensor] = None,
                  audio: Optional[torch.Tensor] = None,
                  measurement: Optional[torch.Tensor] = None,
                  **masks) -> Dict[str, object]:
    """推理：返回 OK/NG 概率与状态。未训练模型输出无业务含义（见模块警告）。"""
    model.eval()
    out = model(visual=visual, audio=audio, measurement=measurement, **masks)
    probs = torch.softmax(out["logits"], dim=1)
    ng_prob = probs[:, 1]
    statuses = [STATUS_NG if p >= 0.5 else STATUS_OK for p in ng_prob.tolist()]
    return {
        "model_version": FEATURE_MODEL_VERSION,
        "trained": False,
        "ok_prob": probs[:, 0].tolist(),
        "ng_prob": ng_prob.tolist(),
        "status": statuses,
        "warning": "随机初始化未训练，禁止作为真实预测或准确率依据。",
    }


def save_weights(model: ConcatFusionNet, path: str) -> None:
    """仅保存 state_dict 与维度配置，便于后续真实训练后复用。"""
    torch.save({
        "model_version": FEATURE_MODEL_VERSION,
        "dims": {
            "visual_dim": model.visual_dim,
            "audio_dim": model.audio_dim,
            "measure_dim": model.measure_dim,
            "hidden_dim": model.hidden_dim,
            "n_classes": model.n_classes,
            "dropout": model.dropout_p,
        },
        "state_dict": model.state_dict(),
    }, path)


def load_weights(path: str, map_location: str = "cpu") -> ConcatFusionNet:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    dims = ckpt["dims"]
    model = ConcatFusionNet(**dims)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
