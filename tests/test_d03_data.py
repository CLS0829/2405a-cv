"""D03 数据接入/质检/划分的单元测试（对应 TC03、TC05、TC06、TC07）。

这些测试使用 tmp_path 临时生成的小图片，不依赖真实数据集，
也不产生任何模型指标；只验证数据处理逻辑正确、可复现、不泄漏。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.d03_casting import (  # noqa: E402
    _group_id,
    _label_from_path,
    _split_from_path,
    check_group_leakage,
    find_duplicates,
    group_aware_split,
    scan_raw,
)

GROUP_RE = r"^(cast_(?:def|ok)_\d+)_\d+\.(?:jpe?g|png)$"


def _make_img(path: Path, color=(120, 120, 120), size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_group_id_modes():
    # regex 模式：仅当正则确实能捕获“同源组”时才归并
    assert _group_id("cast_def_0_2930.jpeg", GROUP_RE, method="regex") == "cast_def_0"
    assert _group_id("cast_ok_10_0.jpeg", GROUP_RE, method="regex") == "cast_ok_10"

    # unique 模式（D03 真实文件名无法还原同源关系时的默认策略）：
    # 用含 split/类别的相对路径作唯一键，train/test 同名文件不会被错误并组
    k_train = "datasets/D03/raw/casting_data/train/def_front/cast_def_0_0.jpeg"
    k_test = "datasets/D03/raw/casting_data/test/def_front/cast_def_0_0.jpeg"
    assert _group_id("cast_def_0_0.jpeg", unique_key=k_train) == k_train
    assert _group_id("cast_def_0_0.jpeg", unique_key=k_test) == k_test
    assert k_train != k_test


def test_label_and_split_parse(tmp_path):
    f = tmp_path / "train" / "def_front" / "cast_def_0_0.jpeg"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert _label_from_path(f) == ("NG", 1)
    assert _split_from_path(f) == "train"

    g = tmp_path / "test" / "ok_front" / "x.jpeg"
    g.parent.mkdir(parents=True)
    assert _label_from_path(g) == ("OK", 0)
    assert _split_from_path(g) == "test"


def test_scan_marks_corrupt_and_missing_label_without_crash(tmp_path):
    # 正常图
    _make_img(tmp_path / "train" / "ok_front" / "cast_ok_1_0.jpeg")
    # 损坏图：扩展名是 jpg，内容却是文本
    bad = tmp_path / "train" / "def_front" / "cast_def_2_0.jpeg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("not an image", encoding="utf-8")
    # 标签目录无法识别
    _make_img(tmp_path / "train" / "unknown_dir" / "cast_x_3_0.jpeg")

    df = scan_raw(tmp_path, compute_hash=False)
    assert len(df) == 3
    by_name = df.set_index("filename")
    assert bool(by_name.loc["cast_def_2_0.jpeg", "corrupt"]) is True
    assert by_name.loc["cast_x_3_0.jpeg", "label"] == "UNKNOWN"
    assert int((df["corrupt"] | (df["label_idx"] == -1)).sum()) == 2


def _toy_train_df(seed_groups=20):
    rows = []
    for label, idx, prefix in [("OK", 0, "ok"), ("NG", 1, "def")]:
        for g in range(seed_groups):
            # 每个原始组 3 个增强副本
            for aug in range(3):
                rows.append({
                    "path": f"train/{prefix}_front/cast_{prefix}_{g}_{aug}.jpeg",
                    "label": label, "label_idx": idx,
                    "group_id": f"cast_{prefix}_{g}",
                    "source_split": "train",
                })
    # 官方 test 样本
    for label, idx, prefix in [("OK", 0, "ok"), ("NG", 1, "def")]:
        for k in range(5):
            rows.append({
                "path": f"test/{prefix}_front/cast_{prefix}_t{k}.jpeg",
                "label": label, "label_idx": idx,
                "group_id": f"cast_{prefix}_test{k}",
                "source_split": "test",
            })
    return pd.DataFrame(rows)


def test_group_split_no_leak_and_seed_reproducible():
    df = _toy_train_df()
    s1 = group_aware_split(df, seed=42, val_ratio=0.15)
    s2 = group_aware_split(df, seed=42, val_ratio=0.15)

    # TC07：固定种子划分一致
    pd.testing.assert_series_equal(
        s1["split"].reset_index(drop=True),
        s2["split"].reset_index(drop=True),
    )
    # test 原样保留
    assert (s1.loc[s1.source_split == "test", "split"] == "test").all()
    # 无组跨集合
    counts = check_group_leakage(s1)
    assert set(counts.keys()) <= {"train", "val", "test"}
    # val 确实来自 train 组且数量大于 0
    assert (s1["split"] == "val").sum() > 0


def test_duplicate_detection(tmp_path):
    _make_img(tmp_path / "a.jpeg", color=(10, 20, 30))
    _make_img(tmp_path / "sub" / "b.jpeg", color=(10, 20, 30))  # 同像素=同md5
    _make_img(tmp_path / "c.jpeg", color=(200, 200, 200))
    df = scan_raw(tmp_path, GROUP_RE)
    dup = find_duplicates(df)
    assert len(dup) == 2
    assert dup["md5"].nunique() == 1
