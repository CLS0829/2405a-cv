"""工单03-4 任务5：诊断报告 HTML 渲染（10 节，可浏览器打印为 PDF）。

纯字符串模板 + ``html.escape``，不执行报告中的任何外部文本；
注入片段仅作为转义后的安全告警展示。人工复核签字区为空白占位，AI 不代签。
"""
from __future__ import annotations

import html
from typing import Any, Dict, List

from .schema import DiagnosisReport

_CSS = """
body{font-family:'Microsoft YaHei',Arial,sans-serif;color:#1f2937;margin:32px;line-height:1.7;font-size:13px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:15px;border-left:4px solid #2563eb;padding-left:9px;margin:22px 0 9px}
.sub{color:#6b7280;font-size:12px;margin-bottom:16px}
.banner{border-radius:10px;padding:14px 18px;color:#fff;font-size:18px;font-weight:800;margin:12px 0}
.banner.OK{background:#15803d}.banner.NG{background:#b91c1c}.banner.REVIEW{background:#b45309}
table{border-collapse:collapse;width:100%;font-size:12px} th,td{border:1px solid #e5e7eb;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f9fafb}.muted{color:#6b7280}.tag{display:inline-block;border-radius:5px;padding:1px 7px;font-size:11px;background:#e0e7ff;color:#3730a3;margin-right:4px}
.tag.k{background:#dcfce7;color:#15803d}.tag.h{background:#fee2e2;color:#b91c1c}.tag.warn{background:#fef3c7;color:#92400e}
.item{border:1px solid #e5e7eb;border-left:3px solid #2563eb;border-radius:0 8px 8px 0;padding:8px 11px;margin-bottom:7px;background:#fafbfc}
.item.process{border-left-color:#d97706;background:#fffbeb}.item.human{border-left-color:#dc2626;background:#fef2f2}
.warnbox{background:#fff7ed;border:1px solid #fdba74;color:#9a3412;border-radius:8px;padding:9px 12px;margin-bottom:8px}
.sign{margin-top:26px;border:1px dashed #9ca3af;border-radius:8px;padding:14px;color:#374151}
@media print{body{margin:14mm}}
"""


def e(v: Any) -> str:
    if v is None:
        return "—"
    return html.escape(str(v))


def _li(items: List[str], empty: str = "无") -> str:
    if not items:
        return f'<p class="muted">{empty}</p>'
    return "".join(f"<li>{x}</li>" for x in items)


def _cause(c: Dict[str, Any]) -> str:
    cls = "process" if c.get("cause_type") == "process" else (
        "human" if c.get("requires_human_confirmation") else "")
    tags = ['<span class="tag">%s</span>' % ("确定性规则" if c.get("deterministic") else "待确认")]
    tags += [f'<span class="tag">{e(x)}</span>' for x in c.get("evidence_ids", [])]
    tags += [f'<span class="tag k">{e(x)}</span>' for x in c.get("knowledge_refs", [])]
    if c.get("requires_human_confirmation"):
        tags.append('<span class="tag h">需人工确认</span>')
    return f'<div class="item {cls}">{e(c.get("cause"))}<div style="margin-top:5px">{"".join(tags)}</div></div>'


def _sug(s: Dict[str, Any]) -> str:
    tags = [f'<span class="tag">{e(s.get("source_type", "rule"))}</span>']
    tags += [f'<span class="tag">{e(x)}</span>' for x in s.get("evidence_ids", [])]
    tags += [f'<span class="tag k">{e(x)}</span>' for x in s.get("knowledge_refs", [])]
    if s.get("requires_human"):
        tags.append('<span class="tag h">人工执行</span>')
    note = f'<div class="muted" style="margin-top:4px">{e(s.get("note"))}</div>' if s.get("note") else ""
    return (f'<div class="item"><b>[{e(s.get("priority"))}]</b> {e(s.get("action"))}'
            f'<div style="margin-top:5px">{"".join(tags)}</div>{note}</div>')


def render_html(report: Any) -> str:
    r: Dict[str, Any] = report.model_dump() if hasattr(report, "model_dump") else dict(report)
    pi = r.get("product_info") or {}
    fusion = r.get("fusion_result") or {}
    q = r.get("quality_level", "REVIEW")

    info_rows = "".join(
        f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>"
        for k, v in pi.items()
    ) or '<tr><td colspan="2" class="muted">无产品信息</td></tr>'

    vis = r.get("visual_findings") or []
    meas = r.get("measurement_findings") or []
    aud = r.get("audio_findings") or []

    vis_html = "".join(
        f'<div class="item">来源 {e(x.get("source_id"))}：状态 {e(x.get("status"))}，'
        f'缺陷数 {e(x.get("defect_count"))}（{e(x.get("defect_summary") or "无")}）。'
        f'{e(x.get("message"))}</div>'
        for x in vis
    ) or '<p class="muted">无视觉结果。</p>'

    meas_html = "".join(
        f'<tr><td>{e(x.get("item"))}</td><td>{e(x.get("measured_mm"))}</td>'
        f'<td>[{e(x.get("tolerance_min_mm"))}, {e(x.get("tolerance_max_mm"))}]</td>'
        f'<td>{e(x.get("status"))}</td><td>{e(x.get("deviation_mm"))}</td></tr>'
        for x in meas
    ) or '<p class="muted">无测量项。</p>'

    aud_html = "".join(
        f'<div class="item">来源 {e(x.get("source_id"))}：状态 {e(x.get("status"))}，'
        f'异常分 {e(x.get("anomaly_score"))}（{e(x.get("score_note"))}）。</div>'
        for x in aud
    ) or '<p class="muted">无音频结果（D04 未接入/数据缺失）。</p>'

    fusion_path = _li([e(x) for x in fusion.get("decision_path", [])], "无融合决策路径。")
    causes_html = "".join(_cause(c) for c in r.get("possible_causes", [])) or '<p class="muted">无原因条目。</p>'
    sug_html = "".join(_sug(s) for s in r.get("handling_suggestion", [])) or '<p class="muted">无建议。</p>'

    ev_rows = "".join(
        f'<tr><td>{e(x.get("evidence_id"))}</td><td>{e(x.get("kind"))}</td>'
        f'<td>{e(x.get("source_id"))}</td><td>{e(x.get("summary"))}'
        f'{("<div class=muted>📄 " + e(x.get("doc_name")) + " " + e(x.get("locator")) + "</div>") if x.get("doc_name") else ""}'
        f'</td></tr>'
        for x in r.get("evidence_sources", [])
    )

    warnings = "".join(f'<div class="warnbox">⚠ {e(w)}</div>' for w in r.get("warnings", []))
    injections = "".join(
        f'<div class="warnbox">🛡 注入检测 [{e(x.get("code"))}] 来源 {e(x.get("source"))}：{e(x.get("snippet"))}</div>'
        for x in r.get("injection_events", [])
    )
    gates = _li([e(x) for x in r.get("gate_reasons", [])], "无降级条件。")

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>质检诊断报告 {e(r.get("report_id"))}</title><style>{_CSS}</style></head><body>
<h1>工业产品智能质量诊断报告</h1>
<div class="sub">报告编号 {e(r.get("report_id"))} · 生成时间 {e(r.get("generated_at"))} ·
Schema {e(r.get("schema_version"))} · 门控 {e(r.get("gate_version"))}</div>

<div class="banner {e(q)}">综合质量等级：{e(q)}　|　处置动作：{e(r.get("handling_action"))}
{("　|　建议隔离：" + e(r.get("containment"))) if r.get("containment") else ""}</div>
<p>{e(r.get("inspection_summary"))}</p>
{warnings}{injections}

<h2>一、产品与批次信息</h2><table><tbody>{info_rows}</tbody></table>

<h2>二、检测总览</h2>
<table><tbody>
<tr><th>综合置信度</th><td>{e(r.get("confidence_score"))}</td>
<th>是否需人工复核</th><td>{e(r.get("review_required"))}</td></tr>
<tr><th>知识检索(RAG)</th><td>{e(r.get("knowledge_enabled"))}</td>
<th>视觉语言模型(VLM)</th><td>{e(r.get("vlm_enabled"))}</td></tr>
</tbody></table>

<h2>三、视觉检测发现</h2>{vis_html}

<h2>四、尺寸测量发现</h2>
<table><thead><tr><th>项目</th><th>实测(mm)</th><th>公差区间</th><th>状态</th><th>偏差</th></tr></thead>
<tbody>{meas_html if meas else ""}</tbody></table>
{('<p class="muted">无测量项。</p>' if not meas else "")}

<h2>五、音频检测发现</h2>{aud_html}

<h2>六、多模态融合结果</h2>
<p>融合状态：<b>{e(fusion.get("quality_status"))}</b>；
冲突：{e(fusion.get("conflict_detected"))}；规则版本：{e(fusion.get("rule_version"))}</p>
<ol>{fusion_path}</ol>

<h2>七、质量门控与降级原因</h2><ol>{gates}</ol>

<h2>八、可能原因与检测证据</h2>{causes_html}

<h2>九、处置建议</h2>{sug_html}

<h2>十、证据来源、知识引用与人工复核</h2>
<table><thead><tr><th>ID</th><th>类型</th><th>来源</th><th>摘要/定位</th></tr></thead>
<tbody>{ev_rows}</tbody></table>
<div class="sign">
<b>人工复核意见（AI 不代签）：</b>
<p>复核结论：□ 维持系统判定　□ 改判：________　□ 转计量/返修/复检</p>
<p>意见：________________________________________________________________</p>
<p>复核人：____________　日期：____________　签字：____________</p>
<p class="muted">本报告由确定性规则与真实检测证据生成；未接入经审核 RAG/VLM 时不含自动生成的工艺根因与标准条款。
阈值为初始值，需以验证集校准；synthetic 配对与未标定测量不得作为真实效果/超差结论。</p>
</div>
</body></html>"""
