"""构建 D02 MVTec AD Golden Test Set（黄金测试集）。

对应工单02 第四章 Golden Test Set 与 GT05~GT07：
- GT05 正常样本：验证不误报；
- GT06 局部异常：需要像素级定位；
- GT07 微小异常：小面积缺陷也要覆盖。

真实性与防作弊约束：
- 样本只来自官方 test，绝不进入训练/记忆库/阈值校准（阈值只用 train 切出的 val）；
- 抽样只依赖官方标签、类别、缺陷类型和 GT Mask 面积，**不读取任何模型预测分数**，
  避免“专挑模型答对的样本”美化 Golden 指标；
- 每条样本保留官方像素 Mask 相对路径，供定位评测与人工核验；
- 人工审核完成前 review_status 一律为 pending_human_review，不冒充已签字；
- 面积分层（tiny/local/large）来自 GT Mask 客观像素统计，不是模型难度臆测。

目录结构与 D03 Golden 保持一致：
    golden_test_set/D02_MVTecAD/cases.jsonl
    golden_test_set/D02_MVTecAD/changelog.md
    golden_test_set/review/D02_human_review.csv
    golden_test_set/versions/D02_v1.0.json
    golden_test_set/manifest.jsonl   （跨数据集汇总，仅重建 D02 行）
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..common.config import load_config, resolve_project_path
from ..common.paths import GOLDEN_DIR, ensure_dir

AUDIT_RATIO = 0.20  # 工单 4.2：至少 20% AI 生成用例经人工抽检


def _alloc_by_ratio(group_sizes: Dict[str, int], total: int) -> Dict[str, int]:
    """按各组样本量比例分配 total 个名额（最大余数法），且不超过组内样本数。"""
    total = max(0, min(total, sum(group_sizes.values())))
    if total == 0 or not group_sizes:
        return {k: 0 for k in group_sizes}
    n = sum(group_sizes.values())
    raw = {k: total * v / n for k, v in group_sizes.items()}
    alloc = {k: int(np.floor(x)) for k, x in raw.items()}
    # 先保证不超抽（理论上不会，防御性处理）
    for k in alloc:
        alloc[k] = min(alloc[k], group_sizes[k])
    remainder = total - sum(alloc.values())
    # 小数部分大的优先补 1；若被容量限制，则顺延到下一组
    order = sorted(raw, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    guard = 0
    while remainder > 0 and guard < 10_000:
        progressed = False
        for k in order:
            if remainder == 0:
                break
            if alloc[k] < group_sizes[k]:
                alloc[k] += 1
                remainder -= 1
                progressed = True
        if not progressed:
            break
        guard += 1
    return alloc


def stratified_sample(df: pd.DataFrame, n: int, strata_col: str,
                      seed: int) -> pd.DataFrame:
    """按 strata_col 分层、组内固定随机种子抽样；n 自动截断到可用量。"""
    if n <= 0 or df.empty:
        return df.iloc[0:0].copy()
    n = min(n, len(df))
    sizes = df[strata_col].value_counts().to_dict()
    alloc = _alloc_by_ratio(sizes, n)
    parts: List[pd.DataFrame] = []
    for key, k in alloc.items():
        if k <= 0:
            continue
        grp = df[df[strata_col] == key]
        parts.append(grp.sample(n=min(k, len(grp)), random_state=seed))
    out = pd.concat(parts, axis=0) if parts else df.iloc[0:0]
    # 极端取整导致数量不足时，从剩余样本随机补足（仍不重复）
    if len(out) < n:
        rest = df.drop(out.index)
        extra = rest.sample(n=min(n - len(out), len(rest)), random_state=seed)
        out = pd.concat([out, extra], axis=0)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _rel_path(p) -> str:
    """CSV 中已是项目相对路径；兼容绝对路径，统一转成相对项目根的正斜杠路径。"""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    s = str(p).strip()
    if not s or s.lower() == "nan":
        return ""
    path = Path(s)
    if path.is_absolute():
        try:
            from ..common.paths import PROJECT_ROOT
            s = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            s = path.as_posix()
    else:
        s = path.as_posix()
    return s.replace("\\", "/")


def build_golden(config_name: str = "d02_mvtec.yaml") -> dict:
    cfg = load_config(config_name)
    version = cfg["dataset"]["version"]
    golden_dir = resolve_project_path(cfg["golden"]["dir"])
    splits_dir = resolve_project_path(cfg["dataset"]["splits_dir"])
    ensure_dir(golden_dir)
    ensure_dir(GOLDEN_DIR / "review")
    ensure_dir(GOLDEN_DIR / "versions")

    test_csv = splits_dir / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"未找到 {test_csv}，请先运行 python scripts/prepare_d02.py")

    df = pd.read_csv(test_csv)
    df = df[~df["corrupt"].fillna(False)].copy()
    df["area"] = pd.to_numeric(df["anomaly_ratio"], errors="coerce").fillna(0.0)

    seed = int(cfg["golden"]["seed"])
    target = int(cfg["golden"]["target_size"])
    normal_quota = int(cfg["golden"].get("normal_quota", 25))
    anomaly_quota = int(cfg["golden"].get("anomaly_quota", target - normal_quota))
    tiny_quota = int(cfg["golden"].get("tiny_quota", 25))
    tiny_thr = float(cfg["golden"].get("tiny_area_ratio", 0.003))
    local_thr = float(cfg["golden"].get("local_area_ratio", 0.05))

    normal = df[df["label_idx"] == 0]
    anomaly = df[df["label_idx"] == 1]

    if len(normal) < normal_quota or len(anomaly) < anomaly_quota:
        print(f"[Golden][D02] 警告: 可用 normal={len(normal)}, anomaly={len(anomaly)}，"
              f"少于配额，按实际数量构建，不复制样本凑数。")

    # 1) GT05 正常样本：按类别分层
    normal_sel = stratified_sample(normal, min(normal_quota, len(normal)),
                                   "category", seed)

    # 2) GT07 微小异常保底：只按 GT Mask 面积定义，按缺陷类型分层
    tiny_df = anomaly[anomaly["area"] <= tiny_thr]
    tiny_sel = stratified_sample(tiny_df, min(tiny_quota, len(tiny_df)),
                                 "defect_type", seed)
    tiny_ids = set(tiny_sel["path"])

    # 3) 其余异常按缺陷类型比例抽取（覆盖 GT06 局部异常与各缺陷类型）
    rest_anomaly = anomaly[~anomaly["path"].isin(tiny_ids)]
    rest_n = min(anomaly_quota - len(tiny_sel), len(rest_anomaly))
    rest_sel = stratified_sample(rest_anomaly, max(0, rest_n),
                                 "defect_type", seed + 1)

    selected = pd.concat([normal_sel, tiny_sel, rest_sel], axis=0)
    selected = selected.drop_duplicates(subset="path")
    selected = selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def scenario_of(label_idx: int, area: float) -> str:
        if int(label_idx) == 0:
            return "normal"  # GT05
        if area <= tiny_thr:
            return "tiny_defect"  # GT07
        if area <= local_thr:
            return "local_defect"  # GT06
        return "large_defect"

    # 固定 20% 人工抽检建议名单（实际签字仍需人工在 CSV 完成）
    audit_paths = set(
        selected.sample(n=max(1, round(len(selected) * AUDIT_RATIO)),
                        random_state=seed)["path"].tolist()
    )

    cases = []
    review_rows = []
    for i, r in enumerate(selected.itertuples(index=False), start=1):
        case_id = f"D02_GT_{i:04d}"
        is_anom = int(r.label_idx) == 1
        label = "anomaly" if is_anom else "normal"
        scenario = scenario_of(r.label_idx, float(r.area))
        mask_rel = _rel_path(getattr(r, "mask_path", "")) if is_anom else ""
        area = float(r.area) if is_anom else 0.0
        defect_type = r.defect_type if is_anom else "good"

        case = {
            "case_id": case_id,
            "dataset_id": "D02",
            "dataset_version": version,
            "task_type": "visual_anomaly_detection",
            "input_path": _rel_path(r.path),
            "category": r.category,
            "ground_truth": {
                "label": label,
                "label_idx": int(r.label_idx),
                "defect_type": defect_type,
                "mask_path": mask_rel,
                "anomaly_area_ratio": round(area, 6),
                "gt_source": "mvtec_official_test_folder_and_pixel_mask",
            },
            "scenario": scenario,
            # 依据官方 Mask 面积的客观分层，不是模型预测难度
            "difficulty": scenario,
            "expected_output": {
                "decision": label,
                "expected_label": label,
                "must_match_gt": True,
                # 异常样本必须输出像素定位；评测以 IoU/AUPRO 衡量
                "require_pixel_localization": is_anom,
                "localization_mask_path": mask_rel or None,
                "iou_loc_fail_threshold": 0.10,
            },
            "source_split": "test",
            "review_status": "pending_human_review",
            "review_note": (
                "标签与像素Mask来自MVTec官方test；需人工核验图像-标签-Mask一致性。"
                "面积分层为客观统计；模型漏检/定位偏差样本在评测后回填Badcase分析。"
            ),
        }
        cases.append(case)
        review_rows.append({
            "case_id": case_id,
            "input_path": case["input_path"],
            "category": r.category,
            "official_label": label,
            "defect_type": defect_type,
            "mask_path": mask_rel,
            "anomaly_area_ratio": round(area, 6),
            "scenario": scenario,
            "suggest_20pct_audit": "yes" if r.path in audit_paths else "no",
            "human_label": "",        # 人工填写 normal/anomaly
            "human_mask_ok": "",      # 人工填写 yes/no（Mask 与缺陷区域是否一致）
            "reviewer": "",
            "review_date": "",
            "agreement": "",
            "note": "",
        })

    # 1) D02 独立 JSONL
    cases_path = golden_dir / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 2) 跨数据集 manifest：保留其它数据集行，仅重建 D02
    manifest_path = GOLDEN_DIR / "manifest.jsonl"
    kept: List[str] = []
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if json.loads(line).get("dataset_id") != "D02":
                    kept.append(line)
            except json.JSONDecodeError:
                continue
    with manifest_path.open("w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 3) 人工审核 CSV（utf-8-sig 方便 Excel 直接打开）
    review_csv = GOLDEN_DIR / "review" / "D02_human_review.csv"
    pd.DataFrame(review_rows).to_csv(review_csv, index=False, encoding="utf-8-sig")

    # 4) 版本元数据
    def _dist(key):
        return selected[key].value_counts().to_dict()

    scenario_dist = pd.Series([c["scenario"] for c in cases]).value_counts().to_dict()
    label_dist = {"normal": int((selected["label_idx"] == 0).sum()),
                  "anomaly": int((selected["label_idx"] == 1).sum())}
    version_meta = {
        "golden_set": "D02_MVTecAD",
        "version": "v1.0",
        "dataset_version": version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_split": "official test（不参与记忆库拟合与阈值校准）",
        "size": len(cases),
        "target_size": target,
        "sampling_seed": seed,
        "sampling": {
            "method": "按类别/缺陷类型分层；微小异常与正常样本设保底配额；不使用模型分数",
            "normal_quota": normal_quota,
            "anomaly_quota": anomaly_quota,
            "tiny_quota": tiny_quota,
            "tiny_area_ratio_threshold": tiny_thr,
            "local_area_ratio_threshold": local_thr,
        },
        "label_distribution": label_dist,
        "category_distribution": _dist("category"),
        "defect_type_distribution": _dist("defect_type"),
        "scenario_distribution": scenario_dist,
        "gt_coverage": {
            "GT05_normal": scenario_dist.get("normal", 0),
            "GT06_local_defect": scenario_dist.get("local_defect", 0),
            "GT07_tiny_defect": scenario_dist.get("tiny_defect", 0),
            "large_defect": scenario_dist.get("large_defect", 0),
        },
        "human_review": {
            "status": "pending",
            "required_min_audit_ratio": AUDIT_RATIO,
            "suggested_audit_count": len(audit_paths),
            "audited_count": 0,
            "review_csv": "golden_test_set/review/D02_human_review.csv",
        },
        "files": {
            "cases": "golden_test_set/D02_MVTecAD/cases.jsonl",
            "manifest": "golden_test_set/manifest.jsonl",
        },
    }
    (GOLDEN_DIR / "versions" / "D02_v1.0.json").write_text(
        json.dumps(version_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) 变更记录
    changelog = golden_dir / "changelog.md"
    changelog.write_text(
        "# D02 MVTec Golden Test Set 变更记录\n\n"
        "## v1.0 (初始版本)\n"
        f"- 构建时间：{version_meta['created_at']}\n"
        f"- 样本量：{len(cases)}（正常 {label_dist['normal']}、"
        f"异常 {label_dist['anomaly']}），仅来自官方 test，种子 {seed}。\n"
        f"- 场景覆盖：GT05 正常 {scenario_dist.get('normal', 0)} 张、"
        f"GT06 局部异常 {scenario_dist.get('local_defect', 0)} 张、"
        f"GT07 微小异常 {scenario_dist.get('tiny_defect', 0)} 张、"
        f"大面积异常 {scenario_dist.get('large_defect', 0)} 张。\n"
        f"- 微小异常定义：官方 Mask 面积占比 ≤ {tiny_thr}；"
        f"局部异常：≤ {local_thr}；其余为大面积异常。分层只使用 GT，不使用模型预测。\n"
        "- 每条异常样本保留官方像素 Mask，用于 Pixel AUROC/AUPRO/IoU 定位评测。\n"
        "- review_status=pending_human_review；人工至少抽检 "
        f"{len(audit_paths)} 条（20%），并在 "
        "`golden_test_set/review/D02_human_review.csv` 填写图像标签与 Mask 一致性结论；"
        "签字完成前不得声称 Golden 已全部人工核验。\n",
        encoding="utf-8")

    print(f"[Golden][D02] 生成 {len(cases)} 条 -> {cases_path}")
    print(f"[Golden][D02] 标签分布 {label_dist}")
    print(f"[Golden][D02] 场景分布 {scenario_dist}")
    print(f"[Golden][D02] 人工审核表 -> {review_csv}")
    return version_meta


if __name__ == "__main__":
    build_golden()
