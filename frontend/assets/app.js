/* 工作台公共脚本：侧边栏注入、API 封装、产物路径映射、格式化与轮询。
   所有数据均来自真实后端 /api，前端不内置任何假指标。 */
(function () {
  "use strict";

  const NAV = [
    { href: "index.html", icon: "▦", label: "MVP 总览" },
    { href: "datasets.html", icon: "▤", label: "数据管理" },
    { href: "inference.html", icon: "◈", label: "模型验证" },
    { href: "pcb.html", icon: "⊡", label: "PCB 缺陷检测" },
    { href: "review.html", icon: "⌕", label: "误检人工复核" },
    { href: "fusion.html", icon: "⊕", label: "多模态融合" },
    { href: "diagnosis.html", icon: "⚑", label: "智能诊断报告" },
    { href: "audio.html", icon: "♪", label: "水泵音频检测" },
    { href: "analysis.html", icon: "∿", label: "结果分析" },
    { href: "evaluation.html", icon: "▣", label: "评测 / Badcase" },
  ];

  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  // 项目内相对路径 -> 后端只读静态挂载点
  // reports/.. -> /art/reports/.. ; badcases/.. -> /art/badcases/.. ; 以此类推
  function artUrl(rel) {
    if (!rel) return "";
    let p = String(rel).replaceAll("\\", "/").replace(/^\.?\//, "");
    if (/^https?:\/\//.test(p)) return p;
    const roots = ["reports", "badcases", "datasets", "experiments", "golden_test_set"];
    const seg = p.split("/")[0];
    if (roots.includes(seg)) return `/art/${seg}/` + p.slice(seg.length + 1);
    return p;
  }

  async function request(method, url, body, isForm) {
    const opt = { method, headers: {} };
    if (body !== undefined && body !== null) {
      if (isForm) { opt.body = body; } // FormData 由浏览器自动设置 multipart 边界
      else { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    }
    const r = await fetch(url, opt);
    let data = null;
    const txt = await r.text();
    try { data = txt ? JSON.parse(txt) : null; } catch { data = { raw: txt }; }
    if (!r.ok) {
      const msg = (data && (data.detail || data.message)) || `HTTP ${r.status}`;
      const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
      err.status = r.status; err.data = data;
      throw err;
    }
    return data;
  }
  const api = {
    get: (u) => request("GET", u),
    post: (u, b) => request("POST", u, b || {}),
    put: (u, b) => request("PUT", u, b || {}),
    upload: (u, form) => request("POST", u, form, true),
  };

  function pct(x, digits = 1) {
    if (x === null || x === undefined || Number.isNaN(Number(x))) return "—";
    return (Number(x) * 100).toFixed(digits) + "%";
  }
  function num(x, digits = 3) {
    if (x === null || x === undefined || Number.isNaN(Number(x))) return "—";
    return Number(x).toFixed(digits);
  }

  const STATUS_BADGE = {
    ready: ["green", "已就绪"], raw_present: ["blue", "仅有原始数据"],
    no_data: ["gray", "无数据"], pending: ["amber", "排队中"], running: ["blue", "运行中"],
    success: ["green", "成功"], failed: ["red", "失败"],
  };
  function statusBadge(s) {
    const [cls, txt] = STATUS_BADGE[s] || ["outline", s || "未知"];
    return `<span class="badge ${cls}">${esc(txt)}</span>`;
  }

  function emptyBox(text, icon = "∅") {
    return `<div class="empty"><div class="big">${icon}</div>${esc(text)}</div>`;
  }

  // 轮询任务直到 success/failed；onUpdate 每次回调
  function pollTask(taskId, onUpdate, intervalMs = 1500, timeoutMs = 600000) {
    const start = Date.now();
    return new Promise((resolve, reject) => {
      const timer = setInterval(async () => {
        try {
          const t = await api.get(`/api/tasks/${taskId}`);
          onUpdate && onUpdate(t);
          if (t.status === "success") { clearInterval(timer); resolve(t); }
          else if (t.status === "failed") { clearInterval(timer); reject(new Error(t.error || "任务失败")); }
          else if (Date.now() - start > timeoutMs) { clearInterval(timer); reject(new Error("任务超时")); }
        } catch (e) { clearInterval(timer); reject(e); }
      }, intervalMs);
    });
  }

  function mountChrome(active) {
    const path = location.pathname.split("/").pop() || "index.html";
    const links = NAV.map(n =>
      `<a href="${n.href}" class="${n.href === path ? "active" : ""}">
         <span class="ico">${n.icon}</span>${n.label}</a>`).join("");
    const html = `
      <aside class="sidebar">
        <div class="brand">
          <div class="logo">工业质检 MVP<br>白盒调试工作台</div>
          <div class="sub">industrial-qc-mvp</div>
        </div>
        <nav class="nav">${links}</nav>
        <div class="foot">D01–D04 必做 · D05 选做<br>真实接口 · 禁止 Mock 指标</div>
      </aside>
      <div class="main">
        <header class="topbar">
          <div class="proj">当前项目：industrial-qc-mvp<span>工业产品多模态智能质检与未知缺陷诊断</span></div>
          <div class="user"><span>本地单机 · 127.0.0.1</span><span class="avatar">曹</span></div>
        </header>
        <main class="content" id="page-content"></main>
      </div>`;
    const root = document.getElementById("app");
    if (root) root.innerHTML = `<div class="layout">${html}</div>`;
    if (location.protocol === "file:") {
      const c = document.getElementById("page-content");
      if (c) c.insertAdjacentHTML("afterbegin",
        `<div class="notice red">当前通过 file:// 直接打开，无法调用后端接口。请在项目根运行
         <b>python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000</b>
         后访问 <a href="http://127.0.0.1:8000">http://127.0.0.1:8000</a>。</div>`);
    }
  }

  window.QC = { esc, artUrl, api, pct, num, statusBadge, emptyBox, pollTask, mountChrome };
})();
