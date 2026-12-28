"""D04 MIMII Pump 文件名解析、清单构建与防泄漏划分。

MIMII DUE pump 的真实命名（已在解压数据上核对）：
    section_00_source_train_normal_0000_serial_no_000_water.wav
    section_00_source_test_anomaly_0000.wav
    section_00_target_test_normal_0001.wav

字段含义：
    section : 设备/机台编号（00~05），划分时要按它防止同设备高度相似泄漏；
    domain  : source（源工况）/ target（目标工况，跨域偏移）；
    split   : train / test；
    label   : normal / anomaly（train 全部为 normal）；
    其余     : 序列号 serial_no 与工况属性（如 water），统一收进 attributes。

注意：target_test 是 D04 内部的“跨工况域偏移”测试；工单里的 D05 是另一个
独立数据集（当前未到位），二者不能混为一谈，也不能据此宣称完成 D05 泛化。
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..common.paths import dataset_dir, ensure_dir
from .config import AudioConfig, DEFAULT_CONFIG

# section_XX_(source|target)_(train|test)_(normal|anomaly)_序号
_NAME_RE = re.compile(
    r"section_(?P<section>\d+)_"
    r"(?P<domain>source|target)_"
    r"(?P<split>train|test)_"
    r"(?P<label>normal|anomaly)_"
    r"(?P<index>\d+)"
    r"(?P<rest>.*)$"
)
_SERIAL_RE = re.compile(r"serial_no_(\d+)")


@dataclass(frozen=True)
class AudioRecord:
    sample_id: str          # 用文件 stem，全局唯一且可追溯
    path: str              # 相对项目根的路径（不写死本机绝对路径）
    machine: str           # 固定 pump
    section: str
    domain: str            # source / target
    split: str             # train / test
    label: str             # normal / anomaly / unknown
    index: int
    serial_no: Optional[str]
    attributes: str        # 下划线拼接的工况属性，可能为空
    duration_hint: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)


def parse_filename(path: Path, machine: str = "pump") -> Optional[AudioRecord]:
    """把一个 wav 路径解析成 AudioRecord；不符合 MIMII 命名时返回 None。"""
    m = _NAME_RE.search(path.stem)
    if not m:
        return None
    gd = m.groupdict()
    rest = gd.get("rest") or ""
    serial = None
    sm = _SERIAL_RE.search(rest)
    if sm:
        serial = sm.group(1)
    # 去掉 serial_no_xxx 后剩下的才是工况属性词（如 water）
    attr_tokens = [
        tok for tok in rest.lstrip("_").split("_")
        if tok and tok != "serial" and not tok.isdigit()
    ]
    try:
        rel = Path(path).relative_to(_project_root())
        rel_str = rel.as_posix()
    except Exception:
        # 不在项目根下、或传入的是仅含 stem 的轻量对象时，退化为字符串
        try:
            rel_str = Path(path).as_posix()
        except Exception:
            rel_str = str(path)
    return AudioRecord(
        sample_id=path.stem,
        path=rel_str,
        machine=machine,
        section=gd["section"],
        domain=gd["domain"],
        split=gd["split"],
        label=gd["label"],
        index=int(gd["index"]),
        serial_no=serial,
        attributes="_".join(attr_tokens),
    )


def _project_root() -> Path:
    # src/audio/dataset.py -> 上三级为项目根
    return Path(__file__).resolve().parents[2]


def raw_audio_dir() -> Path:
    """D04 原始 wav 根目录：datasets/D04_MIMII_Pump/raw/pump。"""
    return dataset_dir("D04") / "raw" / "pump"


def build_manifest(
    raw_root: Optional[Path] = None,
    out_csv: Optional[Path] = None,
) -> List[AudioRecord]:
    """扫描 raw 目录生成清单；可选落盘 CSV（CSV 被 .gitignore 例外允许提交）。"""
    root = Path(raw_root) if raw_root else raw_audio_dir()
    records: List[AudioRecord] = []
    if root.exists():
        for wav in sorted(root.rglob("*.wav")):
            rec = parse_filename(wav)
            if rec is not None:
                records.append(rec)
    if out_csv is not None and records:
        out_csv = Path(out_csv)
        ensure_dir(out_csv.parent)
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].to_dict().keys()))
            writer.writeheader()
            for r in records:
                writer.writerow(r.to_dict())
    return records


def load_manifest(csv_path: Path) -> List[dict]:
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def partition_records(
    records: Sequence[AudioRecord | dict],
    cfg: AudioConfig = DEFAULT_CONFIG,
) -> Dict[str, List]:
    """按防泄漏协议划分。

    返回：
        fit_normal   : 参与训练的正常声音（train 且不在验证 section）
        val_normal   : 仅用于阈值/归一化的正常声音（默认 section 05）
        source_test  : 同源域测试（含正常+异常，只用于最终评估）
        target_test  : 目标域测试（跨工况偏移，D04 内部域泛化）
    """
    def get(r, k):
        return r[k] if isinstance(r, dict) else getattr(r, k)

    fit, val, src_test, tgt_test = [], [], [], []
    val_secs = set(cfg.val_sections)
    for r in records:
        split, domain, label, sec = (
            get(r, "split"), get(r, "domain"), get(r, "label"), get(r, "section")
        )
        if split == "train" and label == "normal":
            if sec in val_secs:
                val.append(r)
            else:
                fit.append(r)
        elif split == "test" and domain == "source":
            src_test.append(r)
        elif split == "test" and domain == "target":
            tgt_test.append(r)
    return {
        "fit_normal": fit,
        "val_normal": val,
        "source_test": src_test,
        "target_test": tgt_test,
    }


def check_no_leakage(parts: Dict[str, List]) -> Dict[str, object]:
    """检查各集合 sample_id 是否有交集，并确认异常标签没混进训练。

    返回 {"ok": bool, "problems": [...]}。这是工单一票否决项②的自动护栏。
    """
    problems: List[str] = []
    ids = {}
    for name, rows in parts.items():
        s = {r["sample_id"] if isinstance(r, dict) else r.sample_id for r in rows}
        ids[name] = s
    names = list(ids)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = ids[names[i]] & ids[names[j]]
            if inter:
                problems.append(f"{names[i]} 与 {names[j]} 存在 {len(inter)} 个重复样本")
    # fit/val 只能是 normal
    for name in ("fit_normal", "val_normal"):
        for r in parts.get(name, []):
            label = r["label"] if isinstance(r, dict) else r.label
            if label != "normal":
                problems.append(f"{name} 中出现非 normal 标签: {label}")
                break
    return {"ok": not problems, "problems": problems, "sizes": {k: len(v) for k, v in parts.items()}}
