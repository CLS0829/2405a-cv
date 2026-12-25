"""D02 MVTec AD 视觉异常检测数据解析、质检与划分。

与 D03 分类数据的区别：
- MVTec 是**无监督异常检测**：train/ 下只有正常样本（good），缺陷只出现在 test/；
- 缺陷样本带像素级 Mask（ground_truth/<缺陷类型>/<文件名>_mask.png），
  因此除图像级标签外，还要校验 Mask 是否一一对应、尺寸是否一致、异常面积分布；
- 官方 train/test 划分原样保留；再从 train 正常样本中固定切出 val，
  用于确定异常阈值，test 不参与记忆库拟合，也不参与阈值选择。

原始目录只读：本模块不删除、不移动、不修改任何图片。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

from ..common.config import load_config, resolve_project_path
from ..common.logging_utils import get_logger
from ..common.paths import DATA_VERSIONS_DIR, PROJECT_ROOT, ensure_dir

logger = get_logger("d02_data")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
NORMAL_DEFECT = "good"


def _md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _rel(path: Path) -> str:
    """统一转成相对项目根的正斜杠路径；不在项目内则返回绝对路径字符串。"""
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def find_source_root(raw_dir: Path, source_subdir: Optional[str],
                     categories: List[str]) -> Path:
    """定位包含 <category>/train|test 的 MVTec 根目录，兼容压缩包多层嵌套。"""
    raw_dir = Path(raw_dir)
    candidates = []
    if source_subdir:
        candidates.append(raw_dir / source_subdir)
    candidates.append(raw_dir)

    for cand in candidates:
        if cand.exists() and all((cand / c).is_dir() for c in categories):
            return cand

    # 自动向下搜索：任一目录同时包含至少一个目标类别且其下有 test 目录
    for d in raw_dir.rglob("*"):
        if d.is_dir() and any((d / c / "test").is_dir() for c in categories):
            return d
    raise FileNotFoundError(
        f"未在 {raw_dir} 下找到 MVTec 类别目录 {categories}（应含 <category>/test）。"
    )


def _mask_info(mask_path: Optional[Path], image_size, mask_threshold: int) -> dict:
    """读取像素 Mask，返回是否存在、尺寸、异常像素数/占比、是否近似二值。"""
    info = {
        "mask_path": "",
        "mask_exists": False,
        "mask_width": None,
        "mask_height": None,
        "anomaly_pixels": 0,
        "anomaly_ratio": 0.0,
        "mask_binarized": None,
        "mask_error": "",
    }
    if mask_path is None:
        return info

    info["mask_path"] = _rel(mask_path)
    if not mask_path.exists():
        info["mask_error"] = "missing_mask_file"
        return info

    try:
        with Image.open(mask_path) as m:
            gray = np.asarray(m.convert("L"))
        h, w = gray.shape
        binary = gray > mask_threshold
        info.update({
            "mask_exists": True,
            "mask_width": w,
            "mask_height": h,
            "anomaly_pixels": int(binary.sum()),
            "anomaly_ratio": float(binary.mean()),
            # 官方 Mask 只有 0/255；允许阈值化后统计原始唯一值数量
            "mask_binarized": bool(len(np.unique(gray)) <= 2),
        })
        if image_size and (w, h) != image_size:
            info["mask_error"] = f"size_mismatch image={image_size} mask=({w},{h})"
    except Exception as e:  # Mask 损坏不应中断整体扫描
        info["mask_error"] = f"unreadable_mask: {repr(e)[:160]}"
    return info


def scan_category(cat_dir: Path, category: str, mask_threshold: int,
                  compute_hash: bool = True) -> tuple[List[dict], List[dict]]:
    """扫描单个 MVTec 类别，返回样本行与问题清单。"""
    rows: List[dict] = []
    issues: List[dict] = []

    image_paths = sorted(
        p for p in cat_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        # ground_truth 下的 *_mask.png 是标注，不是样本图
        and "ground_truth" not in {part.lower() for part in p.relative_to(cat_dir).parts}
    )

    for p in image_paths:
        rel_parts = p.relative_to(cat_dir).parts
        top_split = rel_parts[0].lower() if rel_parts else "unknown"  # train / test
        source_split = top_split if top_split in {"train", "test"} else "unknown"
        defect_type = p.parent.name  # good / broken_large / ...

        is_normal = defect_type.lower() == NORMAL_DEFECT
        label = "normal" if is_normal else "anomaly"
        label_idx = 0 if is_normal else 1

        width = height = mode = None
        corrupt = False
        err = ""
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                width, height = im2.size
                mode = im2.mode
        except Exception as e:
            corrupt = True
            err = repr(e)[:200]
            issues.append({"category": category, "path": _rel(p),
                           "type": "corrupt_image", "detail": err})

        # 仅 test 缺陷样本应有 Mask
        mask_path = None
        if source_split == "test" and not is_normal:
            mask_path = cat_dir / "ground_truth" / defect_type / f"{p.stem}_mask.png"
        elif source_split == "test" and is_normal:
            expected_gt = cat_dir / "ground_truth" / defect_type / f"{p.stem}_mask.png"
            if expected_gt.exists():
                issues.append({"category": category, "path": _rel(p),
                               "type": "unexpected_mask_for_good",
                               "detail": str(expected_gt.name)})

        minfo = _mask_info(mask_path, (width, height) if width else None, mask_threshold)
        if source_split == "test" and not is_normal:
            if not minfo["mask_exists"]:
                issues.append({"category": category, "path": _rel(p),
                               "type": "missing_mask",
                               "detail": f"期望 {minfo['mask_path']}"})
            elif minfo["mask_error"]:
                issues.append({"category": category, "path": _rel(p),
                               "type": "mask_issue", "detail": minfo["mask_error"]})

        # train 目录必须全部是 good（无监督设定）
        if source_split == "train" and not is_normal:
            issues.append({"category": category, "path": _rel(p),
                           "type": "train_contains_defect",
                           "detail": f"train 下出现缺陷目录 {defect_type}"})

        md5 = _md5_of_file(p) if compute_hash and not corrupt else None
        row = {
            "path": _rel(p),
            "category": category,
            "source_split": source_split,
            "defect_type": defect_type,
            "label": label,
            "label_idx": label_idx,
            "width": width,
            "height": height,
            "mode": mode,
            "bytes": p.stat().st_size,
            "md5": md5,
            "corrupt": corrupt,
            "error": err,
        }
        row.update(minfo)
        rows.append(row)

    logger.info("类别 %s 扫描 %d 张图像", category, len(rows))
    return rows, issues


def split_train_val(df: pd.DataFrame, seed: int, val_ratio: float) -> pd.DataFrame:
    """保留官方 test；从官方 train 正常样本中按类别分层切出 val。"""
    df = df.copy()
    df["split"] = df["source_split"]
    rng = np.random.default_rng(seed)

    train_df = df[df["source_split"] == "train"]
    for cat in sorted(train_df["category"].unique()):
        idx = train_df[train_df["category"] == cat].index.to_numpy()
        perm = rng.permutation(idx)
        n_val = int(round(len(perm) * val_ratio))
        val_idx = set(perm[:n_val].tolist())
        df.loc[df.index.isin(val_idx), "split"] = "val"
    return df


def find_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[(~df["corrupt"].fillna(False)) & df["md5"].notna()]
    return valid[valid.duplicated("md5", keep=False)].sort_values("md5")


def build_quality_report(df: pd.DataFrame, dup: pd.DataFrame, issues: List[dict],
                         cfg: dict, out_md: Path) -> dict:
    total = len(df)
    split_counts = df["split"].value_counts().to_dict()
    ct = pd.crosstab(df["category"], [df["split"], df["label"]]).to_dict()

    defect = df[(df["label_idx"] == 1) & df["mask_exists"]]
    if len(defect):
        area = defect["anomaly_ratio"]
        area_stats = {
            "min": float(area.min()), "p25": float(area.quantile(0.25)),
            "median": float(area.median()), "p75": float(area.quantile(0.75)),
            "max": float(area.max()),
        }
    else:
        area_stats = {}

    defect_types = sorted(
        df[df["label_idx"] == 1]["defect_type"].dropna().unique().tolist()
    )
    stats = {
        "dataset_id": "D02",
        "version": cfg["dataset"]["version"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "categories": cfg["dataset"]["categories"],
        "total_images": total,
        "corrupt_images": int(df["corrupt"].fillna(False).sum()),
        "issue_count": len(issues),
        "duplicate_rows": int(len(dup)),
        "duplicate_md5_groups": int(dup["md5"].nunique()) if len(dup) else 0,
        "split_counts": split_counts,
        "defect_types": defect_types,
        "defect_with_mask": int(len(defect)),
        "defect_missing_mask": int(
            ((df["label_idx"] == 1) & (~df["mask_exists"].astype(bool))).sum()
        ),
        "anomaly_area_ratio": area_stats,
        "top_sizes": {f"{w}x{h}": int(n) for (w, h), n in
                      df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()},
    }

    lines = [
        f"# D02 MVTec AD 数据质量检查报告（{stats['version']}）",
        "",
        f"- 生成时间：{stats['generated_at']}",
        f"- 接入类别：{', '.join(stats['categories'])}",
        f"- 图像总数：**{total}**；损坏：{stats['corrupt_images']}；问题记录：{stats['issue_count']}",
        f"- 完全重复文件：{stats['duplicate_rows']} 个 / {stats['duplicate_md5_groups']} 组",
        "",
        "## 1. 划分结果（split × 图像级标签）",
        "",
        "| 类别 | train(normal) | val(normal) | test normal | test anomaly |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat in stats["categories"]:
        sub = df[df["category"] == cat]
        lines.append(
            f"| {cat} | "
            f"{int(((sub.split=='train')&(sub.label_idx==0)).sum())} | "
            f"{int(((sub.split=='val')&(sub.label_idx==0)).sum())} | "
            f"{int(((sub.split=='test')&(sub.label_idx==0)).sum())} | "
            f"{int(((sub.split=='test')&(sub.label_idx==1)).sum())} |"
        )

    lines += [
        "",
        "## 2. 缺陷类型与像素 Mask",
        "",
        f"- 缺陷类型目录：{defect_types}",
        f"- 带有效 Mask 的缺陷图：{stats['defect_with_mask']}；"
        f"缺失 Mask 的缺陷图：**{stats['defect_missing_mask']}**",
    ]
    if area_stats:
        lines += [
            "- 缺陷 Mask 面积占比（用于覆盖“局部/微小异常”维度）："
            f"min={area_stats['min']:.4f}，P25={area_stats['p25']:.4f}，"
            f"median={area_stats['median']:.4f}，P75={area_stats['p75']:.4f}，"
            f"max={area_stats['max']:.4f}。",
        ]

    lines += ["", "## 3. 图像规格", f"- 常见尺寸：{stats['top_sizes']}", ""]

    if issues:
        lines += ["## 4. 问题明细（最多 50 条）", "",
                  "| 类别 | 类型 | 路径 | 详情 |", "|---|---|---|---|"]
        for it in issues[:50]:
            lines.append(f"| {it['category']} | {it['type']} | `{it['path']}` | {it['detail']} |")
        lines.append("")
    else:
        lines += ["## 4. 问题明细", "- 未发现损坏、缺失 Mask 或 train 含缺陷等问题。", ""]

    lines += [
        "## 5. 划分与使用说明",
        "",
        "- MVTec 为无监督异常检测数据：`train/` 仅含正常样本，PatchCore 记忆库只用 train；",
        "- `val/` 由 train 正常样本固定种子切出，**仅用于确定图像/像素异常阈值**；",
        "- 官方 `test/`（含 good 与各类缺陷及像素 Mask）只用于最终评测，"
        "不参与特征记忆、阈值或超参选择；",
        "- 图像与 Mask 评测时统一 resize 到配置尺寸（图像双线性、Mask 最近邻），"
        "Pixel AUROC/AUPRO 在该分辨率计算，已在评测报告注明。",
        "",
        "## 6. 来源与许可",
        "- 数据集：MVTec Anomaly Detection（MVTec Software GmbH），"
        "官方下载页 https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads ；"
        "使用须遵守 MVTec AD 许可（研究/教学用途），不得将原始数据入库 Git。",
        "- 本次由本机已有的官方完整副本导入 bottle、screw 两类，未联网下载。",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return stats


def prepare(cfg_path: str = "d02_mvtec.yaml") -> dict:
    cfg = load_config(cfg_path)
    ds = cfg["dataset"]
    raw_dir = resolve_project_path(ds["raw_dir"])
    root = find_source_root(raw_dir, ds.get("source_subdir"), ds["categories"])
    logger.info("MVTec 扫描根目录: %s", root)

    all_rows: List[dict] = []
    all_issues: List[dict] = []
    for cat in ds["categories"]:
        rows, issues = scan_category(root / cat, cat, int(ds["mask_threshold"]))
        all_rows.extend(rows)
        all_issues.extend(issues)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError(f"在 {root} 下未扫描到任何图像。")

    dup = find_duplicates(df)
    df = split_train_val(df, cfg["split"]["seed"], float(cfg["split"]["val_ratio_from_train"]))

    processed = ensure_dir(resolve_project_path(ds["processed_dir"]))
    splits = ensure_dir(resolve_project_path(ds["splits_dir"]))

    csv_cols = [
        "path", "category", "source_split", "split", "defect_type",
        "label", "label_idx", "mask_path", "width", "height", "mode",
        "bytes", "md5", "corrupt", "mask_exists", "mask_width", "mask_height",
        "anomaly_pixels", "anomaly_ratio", "mask_binarized", "mask_error", "error",
    ]
    df[csv_cols].to_csv(processed / "all_samples.csv", index=False, encoding="utf-8-sig")
    for sp in ["train", "val", "test"]:
        df[df["split"] == sp][csv_cols].to_csv(
            splits / f"{sp}.csv", index=False, encoding="utf-8-sig")
    if len(dup):
        dup[csv_cols].to_csv(processed / "duplicates.csv", index=False, encoding="utf-8-sig")

    report_path = resolve_project_path(cfg["evaluation"]["reports_dir"]) / "data_quality_D02_v1.0.md"
    stats = build_quality_report(df, dup, all_issues, cfg, report_path)

    ensure_dir(DATA_VERSIONS_DIR)
    manifest = {
        "dataset_id": "D02",
        "dataset_name": ds["name"],
        "version": ds["version"],
        "created_at": stats["generated_at"],
        "source": "MVTec AD (https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)",
        "import_note": "从本机已有官方副本导入 bottle/screw；原始图片不入库 Git。",
        "raw_dir": ds["raw_dir"],
        "source_subdir": ds.get("source_subdir"),
        "categories": ds["categories"],
        "image_size": ds["image_size"],
        "mask_threshold": ds["mask_threshold"],
        "split": {
            "method": "official_train_test + stratified_val_from_train_normal",
            "seed": cfg["split"]["seed"],
            "val_ratio_from_train": cfg["split"]["val_ratio_from_train"],
            "test_used_for_fitting_or_threshold": False,
        },
        "stats": stats,
        "files": {
            "all_samples": "datasets/D02_MVTecAD/processed/all_samples.csv",
            "train": "datasets/D02_MVTecAD/splits/train.csv",
            "val": "datasets/D02_MVTecAD/splits/val.csv",
            "test": "datasets/D02_MVTecAD/splits/test.csv",
            "quality_report": str(report_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    }
    mp = DATA_VERSIONS_DIR / "D02_manifest_v1.0.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("D02 数据准备完成: %s；划分 %s", mp, stats["split_counts"])
    return manifest


if __name__ == "__main__":
    prepare()
