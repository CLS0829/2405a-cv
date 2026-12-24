"""D03 水泵叶轮铸件数据集下载 / 导入工具。

为什么需要两种方式：
    Kaggle 数据集下载必须登录（匿名接口返回 403），无法在没有用户凭据时自动拉取。
    因此本脚本支持：
      1) --kaggle  : 本机已放置 kaggle.json 时，用 Kaggle API 自动下载解压；
      2) --zip     : 用户在浏览器手动下载 zip 后，用本脚本导入并自动解压归位；
      3) --status  : 只检查数据是否已经就位、目录结构是否正确。

标准目录（解压后允许嵌套，prepare 阶段会自动识别 train/test）：
    datasets/D03_Casting/raw/.../train/{ok_front,def_front}
    datasets/D03_Casting/raw/.../test/{ok_front,def_front}

用法（在项目根目录、yolo 环境下）：
    python scripts/download_d03.py --status
    python scripts/download_d03.py --kaggle
    python scripts/download_d03.py --zip "C:/Users/你/Downloads/archive.zip"
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "D03_Casting" / "raw"

# Kaggle 上该数据集的常见 slug（作者 Ravirajsinh Dabhi）。
# 若官方地址变更，可用 `kaggle datasets list -s "casting product image"` 查询。
KAGGLE_SLUGS = [
    "ravirajsinh45/real-life-industrial-dataset-of-casting-product",
    "ravirajsingh08/casting-product-image-data-for-quality-inspection",
]

IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".bmp"}
LABEL_HINTS = ("ok_front", "def_front", "def", "ok")


def count_images(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def find_class_dirs(root: Path):
    """在 root 下递归寻找形如 train/test + ok_front/def_front 的类别目录。"""
    found = []
    if not root.exists():
        return found
    for d in root.rglob("*"):
        if d.is_dir() and d.name.lower() in {"ok_front", "def_front", "ok", "def", "defective"}:
            found.append(d)
    return found


def cmd_status() -> int:
    print(f"[D03] raw 目录: {RAW_DIR}")
    n = count_images(RAW_DIR)
    print(f"[D03] 图片总数: {n}")
    class_dirs = find_class_dirs(RAW_DIR)
    if not class_dirs:
        print("[D03] 尚未识别到 ok_front/def_front 类别目录。")
        print("       请先运行 --kaggle 或 --zip 导入数据。")
        return 1
    for d in sorted(set(class_dirs)):
        c = sum(1 for p in d.glob("*") if p.suffix.lower() in IMAGE_EXTS)
        print(f"  - {d.relative_to(ROOT)}: {c} 张")
    print("[D03] 数据目录可识别，可运行: python scripts/prepare_d03.py")
    return 0


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    """安全解压（防止 zip-slip 路径穿越）。"""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"压缩包内含非法路径，已中止: {member}")
        zf.extractall(dest)
    print(f"[D03] 已解压到 {dest}")


def cmd_import_zip(zip_file: str) -> int:
    zp = Path(zip_file).expanduser().resolve()
    if not zp.exists():
        print(f"[D03] 找不到 zip: {zp}")
        return 2
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[D03] 导入压缩包: {zp} ({zp.stat().st_size / 1e6:.1f} MB)")
    _safe_extract_zip(zp, RAW_DIR)
    return cmd_status()


def cmd_kaggle() -> int:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("[D03] 未找到 ~/.kaggle/kaggle.json。")
        print("      1) 浏览器登录 Kaggle -> Settings -> API -> Create New Token，")
        print("         下载 kaggle.json 放到:", kaggle_json.parent)
        print("      2) 或直接浏览器下载 zip 后用 --zip 导入（更简单）。")
        return 3

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for slug in KAGGLE_SLUGS:
        print(f"[D03] 尝试 Kaggle 数据集: {slug}")
        cmd = [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", slug, "-p", str(RAW_DIR), "--unzip",
        ]
        ret = subprocess.run(cmd).returncode
        if ret == 0 and count_images(RAW_DIR) > 0:
            print("[D03] Kaggle 下载并解压成功。")
            return cmd_status()
        print(f"[D03] slug {slug} 失败或为空，尝试下一个候选……")

    print("[D03] 自动下载未成功。可手动下载 zip 后执行 --zip 导入。")
    return 4


def main() -> None:
    ap = argparse.ArgumentParser(description="D03 铸件数据集下载/导入")
    ap.add_argument("--kaggle", action="store_true", help="使用 Kaggle API 下载")
    ap.add_argument("--zip", type=str, help="导入本地已下载的 zip 文件")
    ap.add_argument("--status", action="store_true", help="仅检查数据就位情况")
    args = ap.parse_args()

    if args.zip:
        sys.exit(cmd_import_zip(args.zip))
    if args.kaggle:
        sys.exit(cmd_kaggle())
    sys.exit(cmd_status())


if __name__ == "__main__":
    main()
