"""D01 DeepPCB 数据入库：官方清单解析 -> 质检 -> train/val/test 划分 ->
YOLO 标签转换 -> CSV / 版本清单 / 质检报告。

数据真实结构（2026-12-26 下载的官方仓库 master 实测，以文件为准）：
    PCBData/<group>/<id>/<id>_test.jpg   待检测图（640x640，灰度为主）
    PCBData/<group>/<id>/<id>_temp.jpg   无缺陷模板（检测不使用）
    PCBData/<group>/<group>_not/<id>.txt 标注，每行 x1 y1 x2 y2 type（空格分隔）
    PCBData/trainval.txt                 1000 行：<图逻辑路径> <标注路径>
    PCBData/test.txt                      500 行，格式相同

注意：清单第一列写的是 `<id>.jpg`，仓库里实际文件是 `<id>_test.jpg`，
因此路径解析必须做文件名兜底，不能直接按清单路径读图。

类别 ID（官方 README，1~6；0 为背景不使用）：
    1 open, 2 short, 3 mousebite, 4 spur, 5 copper(spurious copper), 6 pin-hole
转换为 YOLO 时类别下标减 1，即 0~5，**不自编类别名**。

划分纪律：官方 trainval(1000)/test(500) 固定；再从 trainval 按固定种子切
900/100 的 train/val。test 只用于最终评测，不参与训练、阈值或超参选择。
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from src.common.paths import (DATA_VERSIONS_DIR, PROJECT_ROOT, REPORTS_DIR,
                              dataset_dir, ensure_dir)

DATASET_ID = "D01"
RAW_SUBDIR = Path("raw") / "DeepPCB-master" / "PCBData"

# 官方 6 类（下标 0~5 对应原始 type 1~6）。
CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CLASS_ID_TO_NAME = {i + 1: name for i, name in enumerate(CLASS_NAMES)}

# COCO 面积分组阈值（像素面积，按 640x640 输入；small < 32^2，medium < 96^2）。
SMALL_AREA_PX = 32 ** 2
MEDIUM_AREA_PX = 96 ** 2

CSV_FIELDS = [
    "image_id", "path", "split", "official_split", "width", "height", "mode",
    "n_boxes", "class_ids", "class_names", "corrupt", "issues",
]


# --------------------------------------------------------------------------- #
# 解析纯函数（便于单测，不依赖真实数据集）
# --------------------------------------------------------------------------- #
def parse_annotation(text: str, width: int, height: int
                     ) -> Tuple[List[dict], List[str]]:
    """解析一个 DeepPCB 标注文件。

    兼容官方空格分隔与 README 描述的逗号分隔；越界坐标裁剪到图像范围，
    非法行/非法类别记入 issues 并跳过，不静默伪造框。
    返回像素框（x1,y1,x2,y2,class_id 0-based,class_name）与问题列表。
    """
    boxes: List[dict] = []
    issues: List[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) != 5:
            issues.append(f"line{lineno}: 字段数!=5 ({len(parts)})")
            continue
        try:
            x1, y1, x2, y2, type_id = (float(v) for v in parts)
        except ValueError:
            issues.append(f"line{lineno}: 存在非数值字段")
            continue

        x1 = max(0.0, min(x1, width))
        x2 = max(0.0, min(x2, width))
        y1 = max(0.0, min(y1, height))
        y2 = max(0.0, min(y2, height))
        if not (x2 > x1 and y2 > y1):
            issues.append(f"line{lineno}: 退化框 x1={x1:.1f} y1={y1:.1f} "
                          f"x2={x2:.1f} y2={y2:.1f}")
            continue

        tid = int(type_id)
        if tid not in CLASS_ID_TO_NAME:
            issues.append(f"line{lineno}: 非法类别 id={tid}")
            continue

        boxes.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "class_id": tid - 1,
            "class_name": CLASS_ID_TO_NAME[tid],
        })
    return boxes, issues


def to_yolo_lines(boxes: List[dict], width: int, height: int) -> List[str]:
    """像素框 -> YOLO 归一化 `cls cx cy w h`。"""
    lines = []
    for b in boxes:
        cx = ((b["x1"] + b["x2"]) / 2.0) / width
        cy = ((b["y1"] + b["y2"]) / 2.0) / height
        w = (b["x2"] - b["x1"]) / width
        h = (b["y2"] - b["y1"]) / height
        lines.append(f"{b['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def size_bucket(x1: float, y1: float, x2: float, y2: float) -> str:
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area < SMALL_AREA_PX:
        return "small"
    if area < MEDIUM_AREA_PX:
        return "medium"
    return "large"


def parse_split_list(list_path: Path) -> List[Tuple[str, str]]:
    """读取 trainval.txt/test.txt；每行可能是“图路径 标注路径”或仅图路径。"""
    items: List[Tuple[str, str]] = []
    for line in list_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        cols = s.split()
        img_rel = cols[0]
        ann_rel = cols[1] if len(cols) > 1 else ""
        items.append((img_rel, ann_rel))
    return items


def resolve_image(pcb_root: Path, img_rel: str, image_id: str) -> Optional[Path]:
    """清单逻辑图片路径 -> 实际 `{id}_test.jpg`，带多级兜底。"""
    direct = pcb_root / img_rel
    if direct.exists():
        return direct
    parent = direct.parent
    for name in (f"{image_id}_test.jpg", f"{image_id}.jpg"):
        cand = parent / name
        if cand.exists():
            return cand
    hits = list(pcb_root.rglob(f"{image_id}_test.jpg"))
    if not hits:
        hits = list(pcb_root.rglob(f"{image_id}.jpg"))
    return hits[0] if hits else None


def resolve_annotation(pcb_root: Path, ann_rel: str,
                       image_path: Optional[Path], image_id: str) -> Optional[Path]:
    """清单标注路径优先；失败时按 `{group}_not/{id}.txt` / 全局同名兜底。"""
    if ann_rel:
        cand = pcb_root / ann_rel
        if cand.exists():
            return cand
    if image_path is not None:
        group_dir = image_path.parent.parent          # .../<group>/<id>/
        not_dir = group_dir / f"{image_path.parent.name}_not"
        cand = not_dir / f"{image_id}.txt"
        if cand.exists():
            return cand
    hits = list(pcb_root.rglob(f"{image_id}.txt"))
    return hits[0] if hits else None


def _rel_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


# --------------------------------------------------------------------------- #
# 记录构建与划分
# --------------------------------------------------------------------------- #
def build_records(pcb_root: Path) -> Tuple[List[dict], List[dict], List[str]]:
    """解析官方 trainval/test，返回 trainval 记录、test 记录与全局问题。"""
    global_issues: List[str] = []
    tv_items = parse_split_list(pcb_root / "trainval.txt")
    te_items = parse_split_list(pcb_root / "test.txt")

    def handle(items: List[Tuple[str, str]], official: str) -> List[dict]:
        rows: List[dict] = []
        for img_rel, ann_rel in items:
            image_id = Path(img_rel).stem.replace("_test", "")
            img_path = resolve_image(pcb_root, img_rel, image_id)
            if img_path is None:
                global_issues.append(f"[{official}] 找不到图片: {img_rel}")
                continue

            width = height = 0
            mode = ""
            corrupt = False
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    width, height = im.size
                    mode = im.mode
            except Exception as e:  # 损坏图不致命，标记后由调用方决定是否剔除
                corrupt = True
                global_issues.append(f"[{official}] 图片损坏 {img_path.name}: {e}")

            ann_path = resolve_annotation(pcb_root, ann_rel, img_path, image_id)
            boxes: List[dict] = []
            ann_issues: List[str] = []
            if ann_path is None:
                ann_issues.append("找不到标注文件")
                global_issues.append(f"[{official}] 缺标注: {image_id}")
            elif width and height:
                boxes, ann_issues = parse_annotation(
                    ann_path.read_text(encoding="utf-8", errors="replace"),
                    width, height)
                for it in ann_issues:
                    global_issues.append(f"[{official}] {image_id}: {it}")

            rows.append({
                "image_id": image_id,
                "image_path": img_path,
                "ann_path": ann_path,
                "path": _rel_project(img_path),
                "official_split": official,
                "width": width, "height": height, "mode": mode,
                "corrupt": corrupt,
                "boxes": boxes,
                "issues": ann_issues,
            })
        return rows

    return handle(tv_items, "trainval"), handle(te_items, "test"), global_issues


def assign_train_val(trainval: List[dict], val_ratio: float = 0.1,
                     seed: int = 42) -> Dict[str, List[dict]]:
    """从官方 trainval 固定切出 train/val；按首张框类别做主类分层。"""
    from sklearn.model_selection import train_test_split

    labels = []
    for r in trainval:
        labels.append(r["boxes"][0]["class_name"] if r["boxes"] else "background")
    try:
        train_rows, val_rows = train_test_split(
            trainval, test_size=val_ratio, random_state=seed, stratify=labels)
    except ValueError:
        # 某类别样本过少无法分层时，退化为固定随机划分（仍可复现）。
        train_rows, val_rows = train_test_split(
            trainval, test_size=val_ratio, random_state=seed)
    return {"train": train_rows, "val": val_rows}


# --------------------------------------------------------------------------- #
# 落盘
# --------------------------------------------------------------------------- #
def _write_split_csv(rows: List[dict], split: str, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "image_id": r["image_id"],
                "path": r["path"],
                "split": r.get("split", split),
                "official_split": r["official_split"],
                "width": r["width"], "height": r["height"], "mode": r["mode"],
                "n_boxes": len(r["boxes"]),
                "class_ids": ";".join(str(b["class_id"]) for b in r["boxes"]),
                "class_names": ";".join(b["class_name"] for b in r["boxes"]),
                "corrupt": int(r["corrupt"]),
                "issues": " | ".join(r["issues"]),
            })


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)          # 同盘硬链接，不重复占空间
    except OSError:
        shutil.copy2(src, dst)


def write_yolo_tree(splits: Dict[str, List[dict]], yolo_dir: Path) -> None:
    """生成 Ultralytics 标准 images/labels 镜像；图片硬链接，标签为 txt。"""
    for split, rows in splits.items():
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        # 幂等重建：标签命名必须与图片 stem 完全一致（xxx_test.jpg -> xxx_test.txt），
        # 清空旧产物可避免早期按 image_id 命名的残留 txt 干扰扫描。
        for d in (img_dir, lbl_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        for r in rows:
            img_name = r["image_path"].name
            _link_or_copy(r["image_path"], img_dir / img_name)
            lines = to_yolo_lines(r["boxes"], r["width"] or 640,
                                  r["height"] or 640)
            label_path = lbl_dir / f"{Path(img_name).stem}.txt"
            label_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # 运行时 data yaml（path 为本机绝对路径；该目录被 .gitignore 忽略，不入库）。
    yaml_text = (
        f"path: {yolo_dir.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
    )
    (yolo_dir / "deeppcb.runtime.yaml").write_text(yaml_text, encoding="utf-8")


def summarize(splits: Dict[str, List[dict]], issues: List[str],
              seed: int, val_ratio: float) -> dict:
    class_box = Counter()
    size_box = Counter()
    per_split = {}
    total_boxes = 0
    corrupt = 0
    for split, rows in splits.items():
        c = Counter()
        s = Counter()
        nbox = 0
        for r in rows:
            corrupt += int(r["corrupt"])
            nbox += len(r["boxes"])
            for b in r["boxes"]:
                c[b["class_name"]] += 1
                s[size_bucket(b["x1"], b["y1"], b["x2"], b["y2"])] += 1
        per_split[split] = {"images": len(rows), "boxes": nbox}
        total_boxes += nbox
        class_box.update(c)
        size_box.update(s)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed, "val_ratio_from_trainval": val_ratio,
        "class_names": CLASS_NAMES,
        "split_counts": {k: v["images"] for k, v in per_split.items()},
        "boxes_per_split": {k: v["boxes"] for k, v in per_split.items()},
        "total_images": sum(v["images"] for v in per_split.values()),
        "total_boxes": total_boxes,
        "corrupt_images": corrupt,
        "class_box_counts": dict(class_box),
        "box_size_counts_640_coco": dict(size_box),
        "issue_count": len(issues),
        "issues_sample": issues[:50],
        "test_used_for_fitting_or_threshold": False,
    }


def write_quality_report(stats: dict, report_path: Path) -> None:
    lines = [
        "# D01 DeepPCB 数据质量报告",
        "",
        f"- 生成时间：{stats['generated_at']}",
        f"- 划分：官方 trainval/test；trainval 再按 seed={stats['seed']}、"
        f"val_ratio={stats['val_ratio_from_trainval']} 分层切 train/val；test 锁定。",
        f"- 图片总数：**{stats['total_images']}**；标注框总数：**{stats['total_boxes']}**；"
        f"损坏图：{stats['corrupt_images']}；解析问题：{stats['issue_count']}。",
        "",
        "## 1. 划分数量",
        "",
        "| split | 图片 | 框 |",
        "|---|---:|---:|",
    ]
    for k in ("train", "val", "test"):
        lines.append(f"| {k} | {stats['split_counts'].get(k, 0)} | "
                     f"{stats['boxes_per_split'].get(k, 0)} |")
    lines += ["", "## 2. 各类缺陷框数量（真实官方 6 类）", "",
              "| 类别 | 框数 |", "|---|---:|"]
    for name in CLASS_NAMES:
        lines.append(f"| {name} | {stats['class_box_counts'].get(name, 0)} |")
    lines += ["", "## 3. 目标尺寸分组（640×640，COCO 面积阈值）", "",
              "| 尺寸 | 框数 |", "|---|---:|"]
    for k in ("small", "medium", "large"):
        lines.append(f"| {k} | {stats['box_size_counts_640_coco'].get(k, 0)} |")
    lines += [
        "",
        "> DeepPCB 为二值化线性扫描图，缺陷框普遍偏小；该分组用于工单03-1 "
        "小目标增强与按尺寸分组评估，不使用模型分数筛选。",
        "",
        "## 4. 解析问题（前 50 条）",
        "",
    ]
    if stats["issues_sample"]:
        lines += [f"- {x}" for x in stats["issues_sample"]]
    else:
        lines.append("无。")
    lines += [
        "",
        "## 5. 真实性声明",
        "",
        "图片与标注均来自官方 DeepPCB 仓库，未使用生成样本；类别名与 ID 严格按官方 "
        "README 映射；test 不参与训练、验证阈值或超参选择。",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def prepare(dataset_root: Optional[Path] = None,
            raw_subdir: Path = RAW_SUBDIR,
            seed: int = 42, val_ratio: float = 0.1,
            write_yolo: bool = True,
            data_versions_dir: Optional[Path] = None,
            reports_dir: Optional[Path] = None) -> dict:
    root = dataset_root or dataset_dir(DATASET_ID)
    pcb_root = root / raw_subdir
    if not (pcb_root / "trainval.txt").exists():
        raise FileNotFoundError(
            f"未找到 {pcb_root/'trainval.txt'}，请先下载并解压 DeepPCB 到 raw/。")

    trainval, test_rows, issues = build_records(pcb_root)
    tv_split = assign_train_val(trainval, val_ratio=val_ratio, seed=seed)
    splits = {"train": tv_split["train"], "val": tv_split["val"], "test": test_rows}
    for split_name, rows in splits.items():
        for r in rows:
            r["split"] = split_name

    splits_dir = ensure_dir(root / "splits")
    processed_dir = ensure_dir(root / "processed")
    for split, rows in splits.items():
        _write_split_csv(rows, split, splits_dir / f"{split}.csv")
    _write_split_csv(trainval + test_rows, "all",
                     processed_dir / "all_samples.csv")

    if write_yolo:
        write_yolo_tree(splits, processed_dir / "yolo")

    stats = summarize(splits, issues, seed, val_ratio)

    dv_dir = data_versions_dir or DATA_VERSIONS_DIR
    rep_dir = reports_dir or REPORTS_DIR
    ensure_dir(dv_dir)
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_name": "DeepPCB",
        "version": "v1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "https://github.com/tangsanli5201/DeepPCB (MIT, research use)",
        "raw_dir": "datasets/D01_DeepPCB/raw/DeepPCB-master/PCBData",
        "categories": CLASS_NAMES,
        "image_size": 640,
        "split": {
            "method": "official_trainval_test + stratified_val_from_trainval",
            "seed": seed, "val_ratio_from_trainval": val_ratio,
            "test_used_for_fitting_or_threshold": False,
        },
        "stats": stats,
        "files": {
            "all_samples": "datasets/D01_DeepPCB/processed/all_samples.csv",
            "train": "datasets/D01_DeepPCB/splits/train.csv",
            "val": "datasets/D01_DeepPCB/splits/val.csv",
            "test": "datasets/D01_DeepPCB/splits/test.csv",
            "yolo_dir": "datasets/D01_DeepPCB/processed/yolo",
            "quality_report": "reports/data_quality_D01_v1.0.md",
        },
    }
    manifest_path = dv_dir / "D01_manifest_v1.0.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    write_quality_report(stats, rep_dir / "data_quality_D01_v1.0.md")
    return manifest
