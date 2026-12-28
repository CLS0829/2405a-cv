"""工单04-04 并发与延迟压测（DEP-09 / 量化指标 P95）。

只使用 Python 标准库，对**已经启动**的服务发压：
- health 场景：GET /api/health（轻量探针）；
- fusion 场景：POST /api/v1/fusion/inspect（真实走 03-3 融合规则引擎，
  不加载大模型、不写大文件，可稳定复现“多用户同时提交判定任务”的接口吞吐）。

视觉/音频大模型推理耗时受权重冷启动、GPU 显存和输入规格影响，单独用
--audio-n 做小样本顺序计时，不与 10 并发混在一起，避免 8GB 显存并发 OOM
后把“容量不足”误报成接口错误。所有数字为本机实测，不代表生产服务器。

用法：
    python -m uvicorn src.api.main:app --port 8000
    python scripts/deploy/load_test.py --base http://127.0.0.1:8000 \
        --concurrency 10 --total 100
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "deploy"


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _fusion_payload(i: int) -> bytes:
    return json.dumps({
        "link": {
            "inspection_id": f"LOAD-{uuid.uuid4().hex[:12]}",
            "product_id": "LOAD-PUMP", "batch_id": "B-LOAD",
            "pairing_type": "synthetic",
            "correlation_evidence": "压测合成请求，非真实配对",
        },
        "visual": {"status": "OK", "source_id": f"V-{i}", "confidence": 0.9,
                   "available": True, "evidence": {}},
        "measurement": {"status": "OK", "source_id": f"M-{i}", "confidence": 0.9,
                        "available": True, "evidence": {"calibrated": True}},
        "audio": {"status": "OK", "source_id": f"A-{i}", "confidence": 0.8,
                  "available": True, "evidence": {}},
        "require_all_modalities": True, "allow_synthetic": True,
    }).encode("utf-8")


def one_request(method: str, url: str, payload: bytes | None, timeout: float) -> dict:
    req = urllib.request.Request(url, data=payload, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    start = time.perf_counter()
    status = 0
    err = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            status = resp.status
    except urllib.error.HTTPError as e:
        status = e.code
        err = f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    ms = (time.perf_counter() - start) * 1000.0
    return {"ms": ms, "status": status, "ok": 200 <= status < 400, "error": err}


def run_scenario(name: str, base: str, path: str, method: str,
                 concurrency: int, total: int, timeout: float) -> dict:
    url = base.rstrip("/") + path

    def task(i: int):
        payload = _fusion_payload(i) if method == "POST" else None
        return one_request(method, url, payload, timeout)

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(task, range(total)))
    wall_s = time.perf_counter() - wall_start

    lat = sorted(r["ms"] for r in results)
    errors = [r for r in results if not r["ok"]]
    status_counts: dict[str, int] = {}
    for r in results:
        status_counts[str(r["status"])] = status_counts.get(str(r["status"]), 0) + 1

    summary = {
        "scenario": name,
        "method": method, "path": path,
        "concurrency": concurrency, "total_requests": total,
        "wall_seconds": round(wall_s, 3),
        "qps": round(total / wall_s, 2) if wall_s > 0 else None,
        "latency_ms": {
            "min": round(lat[0], 2), "mean": round(statistics.mean(lat), 2),
            "p50": round(_percentile(lat, 0.50), 2),
            "p95": round(_percentile(lat, 0.95), 2),
            "p99": round(_percentile(lat, 0.99), 2),
            "max": round(lat[-1], 2),
        },
        "success": total - len(errors),
        "error_count": len(errors),
        "error_rate": round(len(errors) / total, 4),
        "status_counts": status_counts,
        "sample_errors": [r["error"] for r in errors[:5]],
    }
    return summary


def run_audio_sequential(base: str, n: int, timeout: float) -> dict | None:
    """顺序调用真实音频样本推理（若服务/权重/数据不可用则记录 skipped，不编造）。"""
    if n <= 0:
        return None
    # 取一条 source_test 样本。
    try:
        with urllib.request.urlopen(
                base.rstrip("/") + "/api/v1/audio/samples?limit=1", timeout=10) as r:
            samples = json.loads(r.read().decode("utf-8"))
        if isinstance(samples, dict):
            items = samples.get("samples") or samples.get("items") or []
        else:
            items = samples
        if not items:
            return {"scenario": "audio_infer", "skipped": "无可用音频样本"}
        sid = items[0]["sample_id"]
    except Exception as e:  # noqa: BLE001
        return {"scenario": "audio_infer", "skipped": f"样本列表不可用: {e}"}

    url = base.rstrip("/") + "/api/v1/audio/predict/sample"
    lats, ok, err = [], 0, []
    for i in range(n):
        body = json.dumps({"sample_id": sid}).encode("utf-8")
        r = one_request("POST", url, body, timeout)
        # 首次含模型加载冷启动，单独标记。
        lats.append(r["ms"])
        if r["ok"]:
            ok += 1
        else:
            err.append(r["error"])
    return {
        "scenario": "audio_infer_sequential",
        "sample_id": sid, "runs": n, "success": ok,
        "cold_start_first_ms": round(lats[0], 2) if lats else None,
        "warm_latency_ms": [round(x, 2) for x in lats[1:]],
        "warm_mean_ms": round(statistics.mean(lats[1:]), 2) if len(lats) > 1 else None,
        "errors": err[:3],
        "note": "顺序单并发，避免8GB显存并发OOM；含首次模型加载",
    }


def to_markdown(rep: dict) -> str:
    lines = [
        "# 工单04 性能压测报告（真实实测）",
        "",
        f"- 时间：{rep['tested_at']}",
        f"- 目标服务：{rep['base_url']}",
        f"- 并发：{rep['concurrency']}；每场景请求数：{rep['total']}",
        f"- 环境：{rep['environment']}",
        "",
        "| 场景 | 方法/路径 | QPS | P50(ms) | P95(ms) | P99(ms) | 最大(ms) | 错误率 | 状态码分布 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in rep["scenarios"]:
        if s.get("skipped"):
            lines.append(f"| {s['scenario']} | - | 跳过：{s['skipped']} | | | | | | |")
            continue
        lat = s["latency_ms"]
        lines.append(
            f"| {s['scenario']} | {s['method']} {s['path']} | {s['qps']} | "
            f"{lat['p50']} | **{lat['p95']}** | {lat['p99']} | {lat['max']} | "
            f"{s['error_rate']:.2%} | {s['status_counts']} |"
        )
    a = rep.get("audio")
    if a and not a.get("skipped"):
        lines += [
            "",
            "## 音频真实推理（顺序）",
            "",
            f"- 样本：`{a.get('sample_id')}`，次数 {a.get('runs')}，成功 {a.get('success')}",
            f"- 首次（含模型加载）：{a.get('cold_start_first_ms')} ms",
            f"- 热推理平均：{a.get('warm_mean_ms')} ms；各次：{a.get('warm_latency_ms')}",
        ]
    lines += [
        "",
        "> 口径：以上为本机（RTX 4070 Laptop 8GB、单机单 worker、SQLite）实测，",
        "> 不是工单04 推荐的 48GB 内网 GPU 服务器成绩；10 并发为验收测试负载，",
        "> 不代表生产可长期承载 10 个完整模型并发推理。视觉大模型并发需独立模型服务与排队。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--total", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--audio-n", type=int, default=5)
    args = ap.parse_args()

    scenarios = [
        run_scenario("health", args.base, "/api/health", "GET",
                     args.concurrency, args.total, args.timeout),
        run_scenario("fusion_rule", args.base, "/api/v1/fusion/inspect", "POST",
                     args.concurrency, args.total, args.timeout),
    ]
    audio = run_audio_sequential(args.base, args.audio_n, args.timeout)

    env_note = "Windows + RTX 4070 Laptop 8GB + Python 3.11 + 单worker uvicorn"
    try:
        import torch  # noqa
        if torch.cuda.is_available():
            env_note += f" + {torch.cuda.get_device_name(0)}"
    except Exception:  # noqa: BLE001
        pass

    rep = {
        "tested_at": datetime.now().isoformat(timespec="seconds"),
        "base_url": args.base,
        "concurrency": args.concurrency,
        "total": args.total,
        "environment": env_note,
        "scenarios": scenarios,
        "audio": audio,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"perf_{stamp}.json"
    md_path = OUT_DIR / f"perf_{stamp}.md"
    json_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(rep), encoding="utf-8")

    for s in scenarios:
        print(f"[{s['scenario']}] QPS={s['qps']} P95={s['latency_ms']['p95']}ms "
              f"err={s['error_rate']:.2%} status={s['status_counts']}")
    if audio:
        print("[audio]", audio.get("warm_mean_ms") or audio.get("skipped"))
    print(f"saved: {json_path}\nsaved: {md_path}")


if __name__ == "__main__":
    main()
