"""D03 水泵叶轮铸件 OK/NG 数据解析、质量检查、防泄漏划分与清单生成。

设计原则（对应工单 1.2 / 2.3 与 Code Review 检查项）：
1. raw/ 原始目录只读，本模块不删除、不移动、不修改任何原始图片；
2. 标签来自类别目录名（ok_front->OK=0, def_front->NG=1），无法识别的样本单独报错；
3. 损坏图片、缺失标签、完全重复文件、同源增强副本分组全部输出；
4. 官方 test 原样保留为测试集；从官方 train 中按“原始产品/原图分组”分层切 val，
   防止同一张原图的增强版本跨 train/val/test 泄漏；
5. 所有结果落 CSV/JSON/Markdown，路径相对项目根，可复算、可追溯。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import DATA_VERSIONS_DIR, ensure_dir

logger = get_logger("d03_data")

IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}

# 不同来源/压缩包可能出现的目录命名
LABEL_ALIASES = {
    "ok_front": ("OK", 0),
    "ok": ("OK", 0),
    "ok_images": ("OK", 0),
    "non-defective": ("OK", 0),
    "normal": ("OK", 0),
    "def_front": ("NG", 1),
    "def": ("NG", 1),
    "defective": ("NG", 1),
    "defect": ("NG", 1),
    "ng": ("NG", 1),
}
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def _label_from_path(path: Path) -> Optional[tuple]:
    """从图片的各级父目录中识别 OK/NG 标签，返回 (label_name, idx)。"""
    for parent in reversed(path.parents):
        key = parent.name.strip().lower()
        if key in LABEL_ALIASES:
            return LABEL_ALIASES[key]
    return None


def _split_from_path(path: Path) -> str:
    """从路径中识别官方 train/test；识别不到时归为 unknown（后续按配置处理）。"""
    for parent in path.parents:
        key = parent.name.strip().lower()
        if key in SPLIT_ALIASES:
            return SPLIT_ALIASES[key]
    return "unknown"


def _group_id(filename: str, pattern: str) -> str:
    """提取“原始样本组 id”。

    增强文件名形如 cast_def_0_2930.jpeg：cast_def_0 是原始图，2930 是增强序号，
    同一原始图的多个增强副本必须落在同一个集合。匹配不到时退化为文件主干，
    保守地不与其他文件合并。
    """
    stem = Path(filename).stem
    m = re.match(pattern, stem)
    if m:
        return m.group(1)
    # 再尝试去掉末尾增强序号 _0/_1 ...（兼容未写进配置正则的情况）
    m2 = re.match(r"^(cast_(?:def|ok)_\d+)(?:_\d+)?$", stem)
    return m2.group(1) if m2 else stem


def _md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_raw(raw_dir, group_pattern: str, compute_hash: bool = True) -> pd.DataFrame:
    """扫描 raw 目录，逐图校验可读性并生成样本记录表。

    参数刻意与配置解耦，方便单元测试传入临时目录。
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"原始数据目录不存在: {raw_dir}\n"
            f"请先运行: python scripts/download_d03.py --status / --zip <zip路径>"
        )

    files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    logger.info("在 %s 下发现 %d 个图片文件", raw_dir, len(files))

    rows: List[dict] = []
    issues: List[dict] = []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(resolve_project_path(".")) if _is_relative_to(p, resolve_project_path(".")) else p
        label_info = _label_from_path(p)
        split_src = _split_from_path(p)
        stat = p.stat()

        width = height = mode = None
        corrupt = False
        err_msg = ""
        try:
            with Image.open(p) as im:
                im.verify()  # 校验文件完整性
            with Image.open(p) as im2:  # verify 后需重新打开才能读属性
                width, height = im2.size
                mode = im2.mode
        except Exception as e:  # 损坏图不应让整个任务崩溃（对应 TC05）
            corrupt = True
            err_msg = repr(e)[:200]
            issues.append({"path": str(p), "type": "corrupt_image", "detail": err_msg})

        if label_info is None:
            issues.append({"path": str(p), "type": "missing_label_dir",
                           "detail": "父目录未识别为 ok_front/def_front"})

        md5 = _md5_of_file(p) if compute_hash and not corrupt else None
        label_name, label_idx = label_info if label_info else ("UNKNOWN", -1)
        rows.append({
            "path": str(rel).replace("\\", "/"),
            "abs_path": str(p),
            "filename": p.name,
            "source_split": split_src,
            "label": label_name,
            "label_idx": label_idx,
            "group_id": _group_id(p.name, group_pattern),
            "width": width,
            "height": height,
            "mode": mode,
            "bytes": stat.st_size,
            "md5": md5,
            "corrupt": corrupt,
            "error": err_msg,
        })
        if i % 1000 == 0:
            logger.info("已解析 %d/%d", i, len(files))

    df = pd.DataFrame(rows)
    # 异常清单随主表一起返回（通过属性不方便，这里直接写实例外文件由 prepare 处理）
    df.attrs["issues"] = issues
    return df


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def find_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """完全相同内容（md5 相同）的重复文件分组。"""
    valid = df[(~df["corrupt"]) & df["md5"].notna()]
    dup = valid[valid.duplicated("md5", keep=False)].sort_values("md5")
    return dup


def group_aware_split(df: pd.DataFrame, seed: int, val_ratio: float) -> pd.DataFrame:
    """保留官方 test；从官方 train 按 group 分层切出 train/val。

    同一 group_id 的所有增强副本只进同一个集合，杜绝增强泄漏。
    """
    df = df.copy()
    df["split"] = df["source_split"]

    train_mask = df["source_split"] == "train"
    if not train_mask.any():
        # 没有官方 train/test 结构时，整体按组 8:1:1 划分（本数据集一般不会走到）
        logger.warning("未识别到官方 train 目录，将对全部样本按组 8:1:1 划分。")
        return _split_all_by_group(df, seed)

    rng = np.random.default_rng(seed)
    train_df = df[train_mask]
    # 每个原始组只有一个标签（同组增强图标签一致）
    group_label = train_df.groupby("group_id")["label_idx"].agg(lambda s: s.mode()[0])

    val_groups = set()
    for label_idx in sorted(group_label.unique()):
        groups = group_label[group_label == label_idx].index.to_numpy()
        groups = rng.permutation(groups)  # permutation 返回可写新数组
        n_val = int(round(len(groups) * val_ratio))
        val_groups.update(groups[:n_val])

    df.loc[train_mask & df["group_id"].isin(val_groups), "split"] = "val"
    # test / 其余 train 保持 source_split 映射（test->test, train->train）
    df.loc[df["source_split"] == "val", "split"] = "val"
    return df


def _split_all_by_group(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    group_label = df.groupby("group_id")["label_idx"].agg(lambda s: s.mode()[0])
    for label_idx in sorted(group_label.unique()):
        groups = group_label[group_label == label_idx].index.to_numpy()
        groups = rng.permutation(groups)
        n = len(groups)
        n_test = int(round(n * 0.1))
        n_val = int(round(n * 0.1))
        test_g, val_g = set(groups[:n_test]), set(groups[n_test:n_test + n_val])
        df.loc[df["group_id"].isin(test_g), "split"] = "test"
        df.loc[df["group_id"].isin(val_g), "split"] = "val"
    return df


def check_group_leakage(df: pd.DataFrame) -> Dict[str, int]:
    """断言同一 group 不出现在多个 split，返回各集合组数。"""
    g2splits = df.groupby("group_id")["split"].nunique()
    leaked = int((g2splits > 1).sum())
    counts = df.groupby("split")["group_id"].nunique().to_dict()
    if leaked > 0:
        raise AssertionError(f"发现 {leaked} 个样本组跨集合泄漏，划分不合格！")
    return counts


def build_quality_report(df: pd.DataFrame, dup: pd.DataFrame, split_counts: dict,
                        group_counts: dict, cfg: dict, out_md: Path) -> dict:
    total = len(df)
    label_split = pd.crosstab(df["split"], df["label"]).to_dict()
    size_counter = Counter(
        f"{w}x{h}" for w, h in zip(df["width"], df["height"]) if w is not None
    )
    stats = {
        "dataset_id": cfg["dataset"]["id"],
        "version": cfg["dataset"]["version"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_images": total,
        "corrupt_images": int(df["corrupt"].sum()),
        "unknown_label_images": int((df["label_idx"] == -1).sum()),
        "duplicate_rows": int(len(dup)),
        "duplicate_groups": int(dup["md5"].nunique()) if len(dup) else 0,
        "unique_groups": int(df["group_id"].nunique()),
        "split_image_counts": df["split"].value_counts().to_dict(),
        "split_label_counts": label_split,
        "split_group_counts": group_counts,
        "top_sizes": dict(size_counter.most_common(5)),
        "modes": df["mode"].value_counts(dropna=False).to_dict(),
        "seed": cfg["split"]["seed"],
    }

    lines = [
        f"# D03 铸件数据集质量检查报告（{stats['version']}）",
        "",
        f"- 生成时间：{stats['generated_at']}",
        f"- 样本总数：**{total}**",
        f"- 损坏图片：{stats['corrupt_images']}",
        f"- 标签无法识别：{stats['unknown_label_images']}",
        f"- 完全重复文件：{stats['duplicate_rows']} 个，分属 {stats['duplicate_groups']} 个内容组",
        f"- 同源样本组（group_id）：{stats['unique_groups']} 组",
        "",
        "## 划分结果（图片数 × 标签）",
        "",
        "| split | OK | NG | 图片合计 | 样本组数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for sp in ["train", "val", "test"]:
        ok = int(((df["split"] == sp) & (df["label"] == "OK")).sum())
        ng = int(((df["split"] == sp) & (df["label"] == "NG")).sum())
        tot = int((df["split"] == sp).sum())
        gc = group_counts.get(sp, 0)
        lines.append(f"| {sp} | {ok} | {ng} | {tot} | {gc} |")

    lines += [
        "",
        "## 图像规格",
        f"- 常见尺寸：{stats['top_sizes']}",
        f"- 色彩模式：{stats['modes']}",
        "",
        "## 防泄漏检查",
        "- 按原始样本组 group_id 划分，train/val/test 无共同 group：**通过**"
        if stats["corrupt_images"] == 0 else
        "- 存在损坏图片，已在样本清单标记 corrupt=true，训练 Dataset 会跳过并记录。",
        "",
        "## 说明",
        "- 本数据集标签仅为 OK/NG 图像级分类标签，不含划痕/裂纹等精细缺陷框，"
        "因此只能用于分类，不能当作 YOLO 多类别检测数据（与工单01数据盘点一致）。",
        "- “轻微缺陷/易混淆样本”无法从目录标签区分，需在模型评测后按低置信度候选"
        "结合人工复核补充，不得在数据准备阶段凭空标注难度。",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return stats


def prepare(cfg_path: str = "d03_casting.yaml") -> dict:
    """一键执行：扫描 -> 质检 -> 分组划分 -> 落 CSV/清单/报告。"""
    cfg = load_config(cfg_path)
    paths = {
        "splits": resolve_project_path(cfg["dataset"]["splits_dir"]),
        "processed": resolve_project_path(cfg["dataset"]["processed_dir"]),
    }
    for p in paths.values():
        ensure_dir(p)

    df = scan_raw(resolve_project_path(cfg["dataset"]["raw_dir"]),
                  cfg["dataset"]["group_regex"])
    dup = find_duplicates(df)

    df = group_aware_split(df, cfg["split"]["seed"], cfg["split"]["val_ratio_from_train"])
    group_counts = check_group_leakage(df)

    # 保存划分清单（相对路径，便于项目迁移与复算）
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        cols = ["path", "label", "label_idx", "group_id", "source_split",
                "width", "height", "mode", "bytes", "md5", "corrupt"]
        sub[cols].to_csv(paths["splits"] / f"{sp}.csv", index=False, encoding="utf-8-sig")
    df.drop(columns=["abs_path"]).to_csv(
        paths["processed"] / "all_samples.csv", index=False, encoding="utf-8-sig")
    if len(dup):
        dup.drop(columns=["abs_path"]).to_csv(
            paths["processed"] / "duplicates.csv", index=False, encoding="utf-8-sig")

    report_path = resolve_project_path(cfg["evaluation"]["reports_dir"]) / "data_quality_D03_v1.0.md"
    stats = build_quality_report(df, dup, df["split"].value_counts().to_dict(),
                                  group_counts, cfg, report_path)

    # 数据集清单 + 版本（工单 1.2 第6步）
    ensure_dir(DATA_VERSIONS_DIR)
    manifest = {
        "dataset_id": "D03",
        "dataset_name": cfg["dataset"]["name"],
        "version": cfg["dataset"]["version"],
        "created_at": stats["generated_at"],
        "raw_dir": cfg["dataset"]["raw_dir"],
        "source": "Kaggle: casting product image data for quality inspection (Ravirajsinh Dabhi)",
        "label_map": cfg["dataset"]["class_to_idx"],
        "image_size": cfg["dataset"]["image_size"],
        "split_seed": cfg["split"]["seed"],
        "split_group_aware": True,
        "stats": stats,
        "files": {
            "all_samples": "datasets/D03_Casting/processed/all_samples.csv",
            "train": "datasets/D03_Casting/splits/train.csv",
            "val": "datasets/D03_Casting/splits/val.csv",
            "test": "datasets/D03_Casting/splits/test.csv",
            "quality_report": str(report_path.relative_to(resolve_project_path("."))).replace("\\", "/"),
        },
    }
    manifest_path = DATA_VERSIONS_DIR / "D03_manifest_v1.0.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("D03 数据准备完成：%s", manifest_path)
    logger.info("划分统计：%s", stats["split_image_counts"])
    return manifest


if __name__ == "__main__":
    prepare()
