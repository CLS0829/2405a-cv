"""D01 DeepPCB 解析/转换/划分的离线单元测试。

用 tmp_path 构造符合官方布局的迷你数据集（含“清单 .jpg 实际为 _test.jpg”、
空格/逗号两种标注分隔符、非法行），不依赖真实 86MB 数据。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.data.d01_deeppcb import (CLASS_NAMES, assign_train_val,
                                 parse_annotation, prepare, size_bucket,
                                 to_yolo_lines)


def test_parse_annotation_maps_ids_and_separators():
    text = "0 0 10 20 1\n1,2,30,40,6\n99 99 10 10 2\n1 2 3 4 9\n"
    boxes, issues = parse_annotation(text, 640, 640)
    # 前两行合法（空格 + 逗号），后两行分别是退化框与非法类别。
    assert len(boxes) == 2
    assert [b["class_id"] for b in boxes] == [0, 5]
    assert boxes[0]["class_name"] == "open"
    assert boxes[1]["class_name"] == "pin-hole"
    assert len(issues) == 2


def test_to_yolo_normalization_full_image():
    boxes = [{"x1": 0, "y1": 0, "x2": 640, "y2": 640,
              "class_id": 2, "class_name": "mousebite"}]
    lines = to_yolo_lines(boxes, 640, 640)
    assert lines == ["2 0.500000 0.500000 1.000000 1.000000"]


def test_size_bucket_thresholds():
    assert size_bucket(0, 0, 10, 10) == "small"      # 100 < 1024
    assert size_bucket(0, 0, 40, 40) == "medium"    # 1600 < 9216
    assert size_bucket(0, 0, 200, 200) == "large"


def _make_sample(pcb: Path, group: str, image_id: str, type_id: int):
    img_dir = pcb / group / image_id[:5]
    not_dir = pcb / group / f"{image_id[:5]}_not"
    img_dir.mkdir(parents=True, exist_ok=True)
    not_dir.mkdir(parents=True, exist_ok=True)
    Image.new("L", (640, 640), 0).save(img_dir / f"{image_id}_test.jpg")
    Image.new("L", (640, 640), 128).save(img_dir / f"{image_id}_temp.jpg")
    # 一个合法框 + 一个逗号分隔框。
    (not_dir / f"{image_id}.txt").write_text(
        f"10 10 50 60 {type_id}\n20,20,80,90,{(type_id % 6) + 1}\n",
        encoding="utf-8")
    rel_img = f"{group}/{image_id[:5]}/{image_id}.jpg"
    rel_ann = f"{group}/{image_id[:5]}_not/{image_id}.txt"
    return f"{rel_img} {rel_ann}"


def _build_mini_dataset(root: Path, n_trainval=24, n_test=4):
    pcb = root / "raw" / "DeepPCB-master" / "PCBData"
    tv, te = [], []
    for i in range(n_trainval):
        gid = f"{20000 + (i // 10) * 1000}"
        iid = f"{gid}{i % 1000:03d}"
        tv.append(_make_sample(pcb, f"group{gid}", iid, (i % 6) + 1))
    for i in range(n_test):
        gid = "30000"
        iid = f"{gid}{i:03d}"
        te.append(_make_sample(pcb, f"group{gid}", iid, (i % 6) + 1))
    (pcb / "trainval.txt").write_text("\n".join(tv), encoding="utf-8")
    (pcb / "test.txt").write_text("\n".join(te), encoding="utf-8")
    return pcb


def test_prepare_end_to_end(tmp_path):
    ds_root = tmp_path / "D01"
    _build_mini_dataset(ds_root)
    manifest = prepare(
        dataset_root=ds_root,
        data_versions_dir=tmp_path / "dv",
        reports_dir=tmp_path / "rep",
        seed=42, val_ratio=0.1,
    )
    stats = manifest["stats"]
    assert stats["total_images"] == 28
    assert stats["split_counts"]["test"] == 4
    assert sum(stats["split_counts"][k] for k in ("train", "val")) == 24
    assert stats["total_boxes"] == 56
    assert stats["class_names"] == CLASS_NAMES

    # CSV 落盘且表头正确。
    for split in ("train", "val", "test"):
        csv_path = ds_root / "splits" / f"{split}.csv"
        assert csv_path.exists()
        text = csv_path.read_text(encoding="utf-8-sig")
        assert "image_id" in text and "_test.jpg" in text

    # YOLO 标签镜像：每张图一个同名 txt（xxx_test.jpg -> xxx_test.txt），
    # 每行 5 列、类别 0~5。
    img_root = ds_root / "processed" / "yolo" / "images"
    lbl_root = ds_root / "processed" / "yolo" / "labels"
    img_stems = {p.stem for p in img_root.rglob("*.jpg")}
    txt_files = list(lbl_root.rglob("*.txt"))
    lbl_stems = {p.stem for p in txt_files}
    assert len(txt_files) == 28
    assert img_stems == lbl_stems
    for f in txt_files:
        for line in f.read_text().splitlines():
            parts = line.split()
            assert len(parts) == 5
            assert 0 <= int(parts[0]) <= 5

    runtime_yaml = ds_root / "processed" / "yolo" / "deeppcb.runtime.yaml"
    assert runtime_yaml.exists()
    assert "pin-hole" in runtime_yaml.read_text(encoding="utf-8")
    assert (tmp_path / "dv" / "D01_manifest_v1.0.json").exists()
    assert (tmp_path / "rep" / "data_quality_D01_v1.0.md").exists()


def test_assign_train_val_no_overlap():
    rows = [{"image_id": str(i), "boxes": [{"class_name": CLASS_NAMES[i % 6]}]}
            for i in range(30)]
    out = assign_train_val(rows, val_ratio=0.2, seed=1)
    tr, va = out["train"], out["val"]
    assert len(tr) + len(va) == 30
    ids_tr = {r["image_id"] for r in tr}
    ids_va = {r["image_id"] for r in va}
    assert not (ids_tr & ids_va)
