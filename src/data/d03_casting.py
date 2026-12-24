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


def resolve_scan_root(raw_dir: Path, source_subdir: str | None = None) -> Path:
    """确定真正参与划分的数据根目录。

    优先使用配置指定的 source_subdir；否则在 raw 下寻找“同时含有 train/ 与 test/
    子目录”的目录（兼容压缩包多层嵌套）。都找不到时退回 raw 本身。
    """
    raw_dir = Path(raw_dir)
    if source_subdir:
        cand = raw_dir / source_subdir
        if cand.exists():
            return cand
        logger.warning("指定 source_subdir 不存在: %s，改为自动探测。", cand)

    for d in raw_dir.rglob("*"):
        if d.is_dir() and (d / "train").is_dir() and (d / "test").is_dir():
            return d
    return raw_dir


def _group_id(filename: str, pattern: str | None = None,
              unique_key: str | None = None, method: str = "unique") -> str:
    """提取样本组 id，用于“同组不跨集合”的分组划分。

    - method="regex" 且提供 pattern：用正则捕获组提取同源 id；
    - method="unique"（D03 默认）：每张图视为独立样本，使用包含 split/类别的
      相对路径作为唯一键，避免 train/test 同名文件被错误并组或误报泄漏。

    注意：D03 的 cast_def_0_1000.jpeg 无法从文件名还原增强同源关系，
    因此不能想当然地用前缀分组（那会把同一类别全部并成一组）。
    """
    if method == "regex" and pattern:
        # pattern 按完整文件名（含扩展名）编写，直接匹配 filename
        m = re.match(pattern, filename)
        if m:
            return m.group(1)
    if unique_key is not None:
        return unique_key.replace("\\", "/")
    return Path(filename).stem


def _md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_raw(raw_dir, group_pattern: str | None = None,
             group_method: str = "unique", compute_hash: bool = True) -> pd.DataFrame:
    """扫描数据根目录，逐图校验可读性并生成样本记录表。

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
            "group_id": _group_id(p.name, group_pattern,
                                  unique_key=str(rel), method=group_method),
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
                        group_counts: dict, cfg: dict, out_md: Path,
                        raw_total: int | None = None) -> dict:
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
        "group_method": cfg["dataset"].get("group_method", "unique"),
        "raw_total_images": raw_total if raw_total is not None else len(df),
        "used_images": len(df),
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
        "## 划分与泄漏说明",
        (
            "- 官方 test 独立保留；val 从官方 train 内按类别分层随机划分，种子固定可复现。\n"
            + (
                "- group_method=unique：该数据集文件名无法还原增强同源关系，"
                "已用“split/类别/文件名”相对路径作为唯一键，不存在同一文件跨集合；"
                "但无法仅凭文件名识别增强副本级相似泄漏，因此模型优劣以独立官方 test 为准，"
                "val 仅用于早停。\n"
                if cfg["dataset"].get("group_method") == "unique"
                else "- 按样本组 group_id 划分，train/val/test 无共同 group。\n"
            )
            + (
                f"- 检测到 {stats['corrupt_images']} 张损坏图片，已标记 corrupt=true，训练自动跳过。"
                if stats["corrupt_images"]
                else "- 未发现损坏图片。"
            )
        ),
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
    ds_cfg = cfg["dataset"]
    paths = {
        "splits": resolve_project_path(ds_cfg["splits_dir"]),
        "processed": resolve_project_path(ds_cfg["processed_dir"]),
    }
    for p in paths.values():
        ensure_dir(p)

    raw_root = resolve_project_path(ds_cfg["raw_dir"])
    scan_root = resolve_scan_root(raw_root, ds_cfg.get("source_subdir"))
    group_method = ds_cfg.get("group_method", "unique")
    logger.info("数据扫描根目录: %s（group_method=%s）", scan_root, group_method)

    # raw 下可能并存多个版本（如 512x512 原始子集），只采用 scan_root，
    # 其余原样保留、不删除，通过数量对比在 manifest/报告中可追溯。
    raw_total = sum(
        1 for p in raw_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    df = scan_raw(scan_root, ds_cfg.get("group_regex"), group_method)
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
                                  group_counts, cfg, report_path, raw_total=raw_total)

    # 数据集清单 + 版本（工单 1.2 第6步）
    ensure_dir(DATA_VERSIONS_DIR)
    manifest = {
        "dataset_id": "D03",
        "dataset_name": cfg["dataset"]["name"],
        "version": cfg["dataset"]["version"],
        "created_at": stats["generated_at"],
        "raw_dir": ds_cfg["raw_dir"],
        "scan_subdir": str(scan_root.relative_to(raw_root)).replace("\\", "/")
        if scan_root != raw_root else ".",
        "raw_total_images": raw_total,
        "excluded_note": (
            "raw 下可能并存未采用版本（如 casting_512x512 原始子集），"
            "原样保留但不参与本次划分，避免与官方 train/test 版本重复或泄漏。"
        ),
        "source": "Kaggle: casting product image data for quality inspection (Ravirajsinh Dabhi)",
        "label_map": ds_cfg["class_to_idx"],
        "image_size": ds_cfg["image_size"],
        "split_seed": cfg["split"]["seed"],
        "group_method": group_method,
        "split_group_aware": group_method == "regex",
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
