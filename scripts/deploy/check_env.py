"""工单04-01 部署环境自检脚本（Windows / Linux 均可运行）。

检查项：操作系统、Python、关键依赖、GPU/CUDA、磁盘、端口、模型权重与数据库。
结果同时打印到控制台并写入 reports/deploy/env_check_<时间>.json，作为
《部署环境说明》的真实证据；不联网、不安装任何包。

用法：
    python scripts/deploy/check_env.py
    python scripts/deploy/check_env.py --port 8000 --json
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import socket
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "deploy"

REQUIRED_PACKAGES = [
    "fastapi", "uvicorn", "pydantic", "python-multipart", "httpx",
    "numpy", "pandas", "scikit-learn", "Pillow", "PyYAML",
]
OPTIONAL_PACKAGES = ["torch", "torchvision", "ultralytics", "soundfile", "matplotlib"]

# 部署时希望存在的模型/数据（缺失只 WARN，不阻断 Web 启动）。
EXPECTED_PATHS = [
    "experiments/qc_mvp.db",
    "models/audio/autoencoder_v1.pt",
    "frontend/index.html",
    "frontend/audio.html",
    "frontend/fusion.html",
    "frontend/diagnosis.html",
]


def _pkg_version(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def check_port(port: int) -> dict:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        in_use = sock.connect_ex(("127.0.0.1", port)) == 0
    finally:
        sock.close()
    return {"port": port, "in_use": in_use,
            "note": "已被占用，启动前需释放或换 QC_PORT" if in_use else "空闲"}


def check_gpu() -> dict:
    info = {"torch_installed": False, "cuda_available": False}
    try:
        import torch  # noqa
        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["total_vram_gb"] = round(props.total_memory / 1024**3, 2)
            info["cuda_runtime"] = torch.version.cuda
    except Exception as exc:  # noqa: BLE001 - 无 torch/驱动时降级为 CPU 检查
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def check_disk() -> dict:
    usage = shutil.disk_usage(str(ROOT))
    return {
        "path": str(ROOT),
        "total_gb": round(usage.total / 1024**3, 1),
        "free_gb": round(usage.free / 1024**3, 1),
    }


def check_paths() -> list[dict]:
    rows = []
    for rel in EXPECTED_PATHS:
        p = ROOT / rel
        rows.append({"path": rel, "exists": p.exists(),
                     "size_mb": round(p.stat().st_size / 1024**2, 2)
                     if p.exists() and p.is_file() else None})
    return rows


def run(port: int) -> dict:
    missing_required = []
    packages = {}
    for name in REQUIRED_PACKAGES + OPTIONAL_PACKAGES:
        ver = _pkg_version(name)
        packages[name] = ver
        if name in REQUIRED_PACKAGES and ver is None:
            missing_required.append(name)

    report = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "os": {"system": platform.system(), "release": platform.release(),
               "machine": platform.machine()},
        "packages": packages,
        "missing_required": missing_required,
        "gpu": check_gpu(),
        "disk": check_disk(),
        "port": check_port(port),
        "paths": check_paths(),
        "env": {
            "QC_HOST": os.environ.get("QC_HOST", "(default 127.0.0.1)"),
            "QC_PORT": os.environ.get("QC_PORT", "(default 8000)"),
            "QC_AUTH_ENABLED": os.environ.get("QC_AUTH_ENABLED", "0"),
            "QC_MVP_DB": os.environ.get("QC_MVP_DB", "(default experiments/qc_mvp.db)"),
            "QC_MODEL_DEVICE": os.environ.get("QC_MODEL_DEVICE", "auto"),
        },
    }
    if missing_required:
        report["overall"] = "FAIL"
    elif report["port"]["in_use"]:
        report["overall"] = "WARN_PORT_IN_USE"
    else:
        report["overall"] = "PASS"
    return report


def print_human(rep: dict) -> None:
    print("=" * 64)
    print("工业质检系统 · 部署环境自检")
    print("=" * 64)
    print(f"操作系统 : {rep['os']['system']} {rep['os']['release']} ({rep['os']['machine']})")
    print(f"Python   : {rep['python']['version']}  {rep['python']['executable']}")
    g = rep["gpu"]
    if g.get("cuda_available"):
        print(f"GPU/CUDA : {g['gpu_name']} {g['total_vram_gb']}GB, CUDA {g.get('cuda_runtime')}, torch {g.get('torch_version')}")
    else:
        print(f"GPU/CUDA : 不可用（{g.get('error', 'CPU 模式或未安装 torch')}）")
    d = rep["disk"]
    print(f"磁盘空间 : 剩余 {d['free_gb']}GB / 共 {d['total_gb']}GB")
    p = rep["port"]
    print(f"端口 {p['port']}  : {'占用 - ' + p['note'] if p['in_use'] else '空闲'}")
    print("-" * 64)
    print("依赖包：")
    for name, ver in rep["packages"].items():
        flag = "OK " if ver else ("缺失" if name in REQUIRED_PACKAGES else "未装(可选)")
        print(f"  [{flag}] {name:<16} {ver or '-'}")
    print("-" * 64)
    print("关键文件：")
    for row in rep["paths"]:
        mark = "OK " if row["exists"] else "缺失"
        size = f"{row['size_mb']}MB" if row["size_mb"] is not None else ""
        print(f"  [{mark}] {row['path']} {size}")
    print("=" * 64)
    print(f"结论：{rep['overall']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("QC_PORT", "8000")))
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    rep = run(args.port)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"env_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print_human(rep)
        print(f"\nJSON 报告已保存: {out}")
    return 0 if rep["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
