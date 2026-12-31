/* BTC 周期日报网页。
 * 数据：/data/index.json（元数据）、/data/history.json（逐日序列）、/data/reports/<日期>.json（存档日报）、
 * /data/detail.json（子项逐日原始值，点开子项详情或查看没有存档日报的日子时才加载）。
 * 任意日期的周期状态、回撤风险、波动区间、方向概率都按 scoring/regime.py、scoring/prob.py 的规则在浏览器里重算，
 * 且只用所选日期之前已经走完的行情（与 Python 版在最新日期上结果一致）。
 * 所有来自数据的文字都用 textContent 写入。
 */
(() => {
  "use strict";

  const DAY = 86400000;
  const $ = (s) => document.querySelector(s);
  const S = { idx: null, hist: null, n: 0, sel: 0, e0: 0, reports: new Map(), range: "all", hiddenStates: new Set() };

  // ---------- 小工具 ----------
  function el(tag, attrs = {}, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "style") e.style.cssText = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids.flat()) {
      if (k == null || k === false) continue;
      e.append(k instanceof Node ? k : document.createTextNode(String(k)));
    }
    return e;
  }
  // 只支持 **粗体**，其余按纯文本
  function rich(text) {
    const f = document.createDocumentFragment();
    String(text).split("**").forEach((part, i) => f.append(i % 2 ? el("strong", {}, part) : document.createTextNode(part)));
    return f;
  }
  // 行内：**粗体**、*斜体*、[文字](https 链接)（全部按 textContent 写入）
  function inlineMd(text) {
    const f = document.createDocumentFragment(), re = /\*\*(.+?)\*\*|\*(.+?)\*|\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) f.append(text.slice(last, m.index));
      f.append(m[1] != null ? el("strong", {}, m[1]) : m[2] != null ? el("em", {}, m[2])
        : el("a", { href: m[4], target: "_blank", rel: "noopener noreferrer" }, m[3]));
      last = re.lastIndex;
    }
    if (last < text.length) f.append(text.slice(last));
    return f;
  }
  // 日报用到的 Markdown 子集：标题、表格、无序列表、分隔线、段落
  function renderMd(md) {
    const out = el("div", { class: "md-body" }), lines = String(md).split("\n");
    const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    for (let i = 0; i < lines.length;) {
      const l = lines[i];
      if (!l.trim()) { i++; continue; }
      const h = /^(#{1,4})\s+(.*)$/.exec(l);
      if (h) { out.append(el(`h${Math.min(h[1].length + 1, 5)}`, {}, inlineMd(h[2]))); i++; continue; }
      if (/^-{3,}\s*$/.test(l)) { out.append(el("hr")); i++; continue; }
      if (l.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
        const head = cells(l), body = [];
        i += 2;
        while (i < lines.length && lines[i].trim().startsWith("|")) body.push(cells(lines[i++]));
        out.append(el("div", { class: "table-wrap" }, el("table", {},
          el("thead", {}, el("tr", {}, head.map((c) => el("th", {}, inlineMd(c))))),
          el("tbody", {}, body.map((r) => el("tr", {}, r.map((c) => el("td", {}, inlineMd(c)))))))));
        continue;
      }
      if (/^\s*- /.test(l)) {
        const ul = el("ul", { class: "bul" });
        while (i < lines.length && /^\s*- /.test(lines[i])) ul.append(el("li", {}, inlineMd(lines[i++].replace(/^\s*- /, ""))));
        out.append(ul);
        continue;
      }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|-{3,}\s*$|\s*- |\s*\|)/.test(lines[i])) para.push(lines[i++]);
      if (!para.length) para.push(lines[i++]);
      out.append(el("p", {}, para.flatMap((x, j) => [j ? el("br") : null, inlineMd(x)])));
    }
    return out;
  }
  const svgNS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs = {}, text) {
    const e = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    return e;
  }
  const fin = (x) => x != null && Number.isFinite(x);
  const fmtP = (x) => (fin(x) ? Math.round(x).toLocaleString("en-US") : "—");
  const pct = (x, signed = true, nd = 0) => (fin(x) ? `${signed && x > 0 ? "+" : ""}${(x * 100).toFixed(nd)}%` : "—");
  const sc = (x) => (fin(x) ? `${x > 0 ? "+" : ""}${x.toFixed(2)}` : "—");
  const signCls = (x) => (fin(x) ? (x > 0 ? "pos" : x < 0 ? "neg" : "") : "");
  // 子项色调：与 scoring.components.tone 一致（绿 = 偏多 / 低估，红 = 偏空 / 高估）
  const toneOf = (x) => (!fin(x) ? null : x >= 1.5 ? 2 : x >= 0.5 ? 1 : x > -0.5 ? 0 : x > -1.5 ? -1 : -2);
  // 读数约定（与 report.py 的 READING 一致）
  const READING = "读数约定：带 +/- 号的百分数是涨跌幅（如 -2.6%）；不带符号的百分数是概率或占比（如「上涨概率 87%」= 87% 的可能涨，「上涨占比 60%」= 历史上 10 天里约 6 天涨）；综合分、技能分、IC 是分数，用小数。带虚线的术语（如技能分）可悬停或点击查看解释。";
  const TONE_NAMES = { 2: "强烈偏多", 1: "偏多", 0: "中性", "-1": "偏空", "-2": "强烈偏空" };
  const dstr = (i) => new Date(S.t0 + i * DAY).toISOString().slice(0, 10);
  const didx = (s) => Math.round((Date.parse(s + "T00:00:00Z") - S.t0) / DAY);
  const stVar = (k) => `var(--st-${k})`;

  // ---------- 规则（与 scoring/regime.py 一致） ----------
  const ZONE_STATE = { "1,-1": "bottom", "1,0": "recovery", "1,1": "recovery", "0,1": "bull_mid", "0,0": "range",
                       "0,-1": "downtrend", "-1,1": "bull_late", "-1,0": "topping", "-1,-1": "topping" };
  const zoneOf = (v, lo, hi) => (v >= hi ? 1 : v <= lo ? -1 : 0);
  function stepZone(z, v, lo, hi, band) { // 滞后带：回到阈值内 band 以上才退出
    if (z === 1 && v < hi - band) z = 0;
    else if (z === -1 && v > lo + band) z = 0;
    const n = zoneOf(v, lo, hi);
    return z === 0 || n === -z ? n : z;
  }
  function stateSeries(C, T) { // 与 regime.state_frame 一致：滞后带 + 连续 confirm_days 天确认
    const th = S.idx.thresholds, n = C.length;
    const out = { state: new Array(n).fill(null), raw: new Array(n).fill(null), zc: new Array(n).fill(0),
                  zt: new Array(n).fill(0), pending: new Array(n).fill(0) };
    let zc = 0, zt = 0, cur = null, cand = null, cnt = 0;
    for (let i = 0; i < n; i++) {
      if (!fin(C[i]) || !fin(T[i])) { zc = zt = 0; cur = cand = null; cnt = 0; continue; }
      zc = stepZone(zc, C[i], th.c_expensive, th.c_cheap, th.band);
      zt = stepZone(zt, T[i], th.t_down, th.t_up, th.band);
      const raw = ZONE_STATE[`${zc},${zt}`];
      if (cur === null || raw === cur) { cur = raw; cand = null; cnt = 0; }
      else {
        cnt = raw === cand ? cnt + 1 : 1;
        cand = raw;
        if (cnt >= th.confirm_days) { cur = raw; cand = null; cnt = 0; }
      }
      out.state[i] = cur; out.raw[i] = raw; out.zc[i] = zc; out.zt[i] = zt; out.pending[i] = cnt;
    }
    return out;
  }
  function riskBucket(c) { // pd.cut：右闭区间
    if (!fin(c)) return null;
    const b = S.idx.risk_bins;
    for (let k = 0; k < b.length; k++) if (c <= b[k]) return k;
    return b.length;
  }
  function conclusionOf(x) {
    if (!fin(x)) return "数据不足";
    for (const [th, name] of S.idx.conclusions) if (x >= th) return name;
    return "—";
  }
  function episodes(list, gap = 60) {
    let n = 0, prev = null;
    for (const i of list) { if (prev == null || i - prev > gap) n++; prev = i; }
    return n;
  }
  function quantile(sorted, q) { // pandas 线性插值
    if (!sorted.length) return NaN;
    const p = (sorted.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
  }
  const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN);

  // ---------- 方向概率（与 scoring/prob.py 一致） ----------
  // 综合分 → 未来 h 天上涨概率：带 L2 收缩（只收缩斜率）的单变量逻辑回归，只用所选日期已知结果的样本。
  function fitLogit(xs, ys) {
    const P = S.idx.prob, n = xs.length, ra = P.lam * n / 365 * 1e-6, rb = P.lam * n / 365;
    let a = 0, b = 0;
    for (let it = 0; it < 50; it++) {
      let ga = ra * a, gb = rb * b, haa = ra, hab = 0, hbb = rb;
      for (let i = 0; i < n; i++) {
        const p = 1 / (1 + Math.exp(-(a + b * xs[i]))), w = p * (1 - p), r = p - ys[i];
        ga += r; gb += r * xs[i]; haa += w; hab += w * xs[i]; hbb += w * xs[i] * xs[i];
      }
      const det = haa * hbb - hab * hab;
      if (!(Math.abs(det) > 0)) break;
      const da = (hbb * ga - hab * gb) / det, db = (haa * gb - hab * ga) / det;
      a -= da; b -= db;
      if (Math.max(Math.abs(da), Math.abs(db)) < 1e-8) break;
    }
    return [a, b];
  }
  // 多变量版本（与 prob.fit 一致：只收缩斜率），X 为行数组；返回 [截距, 斜率...]
  function fitLogitN(X, ys) {
    const n = X.length, k = X[0].length + 1, lam = S.idx.prob.lam * n / 365;
    const reg = Array.from({ length: k }, (_, j) => (j ? lam : lam * 1e-6));
    let w = new Array(k).fill(0);
    for (let it = 0; it < 50; it++) {
      const g = w.map((v, j) => reg[j] * v), Hm = Array.from({ length: k }, (_, a) => Array.from({ length: k }, (_, b) => (a === b ? reg[a] : 0)));
      for (let i = 0; i < n; i++) {
        const x = [1, ...X[i]];
        const p = 1 / (1 + Math.exp(-x.reduce((s2, v, j) => s2 + v * w[j], 0))), q = p * (1 - p), r = p - ys[i];
        for (let a = 0; a < k; a++) { g[a] += r * x[a]; for (let b = 0; b < k; b++) Hm[a][b] += q * x[a] * x[b]; }
      }
      // 高斯消元解 Hm · step = g
      const A = Hm.map((row, a) => [...row, g[a]]);
      for (let c = 0; c < k; c++) {
        let piv = c;
        for (let r2 = c + 1; r2 < k; r2++) if (Math.abs(A[r2][c]) > Math.abs(A[piv][c])) piv = r2;
        [A[c], A[piv]] = [A[piv], A[c]];
        if (!(Math.abs(A[c][c]) > 0)) return w;
        for (let r2 = 0; r2 < k; r2++) {
          if (r2 === c) continue;
          const f = A[r2][c] / A[c][c];
          for (let b = c; b <= k; b++) A[r2][b] -= f * A[c][b];
        }
      }
      const step = A.map((row, a) => row[k] / row[a]);
      w = w.map((v, j) => v - step[j]);
      if (Math.max(...step.map(Math.abs)) < 1e-8) break;
    }
    return w;
  }
  // 90 天内跌超 thr 的概率：周期层 + 趋势层 → 逻辑回归（与 regime.drawdown_probability 一致）
  function ddProb(d) {
    const L = S.hist.layers, h = S.idx.drawdown.h, X = [], dd = [];
    for (let i = S.e0; i + h <= d; i++) {
      if (fin(L.C[i]) && fin(L.T[i]) && fin(S.dd90[i])) { X.push([L.C[i], L.T[i]]); dd.push(S.dd90[i]); }
    }
    if (X.length < S.idx.prob.min_train || !fin(L.C[d]) || !fin(L.T[d])) return null;
    return S.idx.drawdown.thresholds.map((thr) => {
      const ys = dd.map((x) => (x < -thr ? 1 : 0));
      const w = fitLogitN(X, ys);
      return { thr, p: 1 / (1 + Math.exp(-(w[0] + w[1] * L.C[d] + w[2] * L.T[d]))), base: mean(ys) };
    });
  }
  function ddLevel(p20) {
    if (!fin(p20)) return "—";
    for (const [th, name] of S.idx.drawdown.levels) if (p20 >= th) return name;
    return "—";
  }
  function upProb(d, h) {
    const comp = S.hist.layers.composite, xs = [], ys = [];
    for (let i = S.e0; i + h <= d; i++) {
      if (fin(comp[i]) && fin(S.fwd[h][i])) { xs.push(comp[i]); ys.push(S.fwd[h][i] > 0 ? 1 : 0); }
    }
    if (xs.length < S.idx.prob.min_train || !fin(comp[d])) return null;
    const [a, b] = fitLogit(xs, ys);
    return { h, p: 1 / (1 + Math.exp(-(a + b * comp[d]))), base: mean(ys), n: xs.length };
  }
  function probTilt(pr) {
    const bt = S.idx.prob.backtest[String(pr.h)], e = S.idx.prob.edge, dlt = pr.p - pr.base;
    if (!bt) return null;
    if (dlt >= e) return `${pr.h} 天上涨概率比基准高 ${(dlt * 100).toFixed(0)} 个百分点：回测中这类日子之后实际上涨占比 ${pct(bt.high, false)}（同期全部日子 ${pct(bt.base, false)}）。`;
    if (dlt <= -e) return `${pr.h} 天上涨概率比基准低 ${(-dlt * 100).toFixed(0)} 个百分点（偏空）：回测中这类日子之后实际上涨占比只有 ${pct(bt.low, false)}（同期全部日子 ${pct(bt.base, false)}），但历史上只有约 6～7 段这样的行情。`;
    return `${pr.h} 天上涨概率与基准相差不到 ${(e * 100).toFixed(0)} 个百分点：没有明显的方向倾向。`;
  }

  // 还没有到期时：最早一条哪天记的、哪天到期（与 forward._due_text 一致）
  const dueText = (x) => (x.nextDue ? `还没有到期：最早一条（${dstr(didx(x.nextDue) - x.h).slice(5)} 记的）${x.nextDue} 到期` : "—");

  // ---------- 术语气泡 ----------
  // 术语表来自 index.json 的 glossary（btc_analyze/glossary.py）。每张卡片里每个术语只标第一次出现，
  // 日报全文里按小节各标一次，免得满屏虚线。悬停 / 键盘聚焦时显示，点击（触屏轻点）固定，再点、点别处或 Esc 关闭。
  let TERM_RE = null;
  function termRegex() {
    if (TERM_RE !== null) return TERM_RE;
    const of = new Map();
    ((S.idx && S.idx.glossary) || []).forEach((t, i) => t.aliases.forEach((a) => of.set(a, i)));
    S.termOf = of;
    const alts = [...of.keys()].sort((a, b) => b.length - a.length).map((a) => {
      const e = a.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return /^[A-Za-z]/.test(a) ? `(?<![A-Za-z])${e}(?![A-Za-z])` : e; // 英文术语按整词匹配
    });
    TERM_RE = alts.length ? new RegExp(alts.join("|"), "g") : false;
    return TERM_RE;
  }
  function annotateTerms(root) {
    const re = termRegex();
    if (!re) return;
    const SKIP = "button,select,option,input,textarea,svg,summary,.term,.term-pop";
    for (const scope of root.querySelectorAll(".card, .tile, .banner, .detail-body")) {
      if (scope.parentElement && scope.parentElement.closest(".card, .tile")) continue; // 只处理最外层
      const seen = new Set(), texts = [];
      const walk = document.createTreeWalker(scope, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        if (n.nodeType === 1) {
          if (/^H[2-4]$/.test(n.tagName) && n.parentElement.classList.contains("md-body")) texts.push(null); // 日报全文：每个小节重新计
        } else if (n.nodeValue.trim() && !n.parentElement.closest(SKIP)) texts.push(n);
      }
      for (const n of texts) {
        if (n === null) { seen.clear(); continue; }
        const t = n.nodeValue, f = document.createDocumentFragment();
        let last = 0, hit = false, m;
        re.lastIndex = 0;
        while ((m = re.exec(t))) {
          const i = S.termOf.get(m[0]);
          if (seen.has(i)) continue;
          seen.add(i); hit = true;
          if (m.index > last) f.append(t.slice(last, m.index));
          f.append(el("span", { class: "term", tabindex: "0", role: "button", "data-term": i, "aria-label": `${m[0]}（查看解释）` }, m[0]));
          last = m.index + m[0].length;
        }
        if (!hit) continue;
        if (last < t.length) f.append(t.slice(last));
        n.replaceWith(f);
      }
    }
  }
  const POP = { el: null, for: null, pinned: false };
  function showTerm(span, pinned) {
    const t = (S.idx.glossary || [])[+span.dataset.term];
    if (!t) return;
    if (!POP.el) {
      POP.el = el("div", { class: "term-pop", role: "tooltip", id: "term-pop", hidden: true });
      document.querySelector(".viz-root").append(POP.el);
    }
    const pop = POP.el;
    if (POP.for && POP.for !== span) POP.for.removeAttribute("aria-describedby");
    pop.replaceChildren(el("strong", {}, t.term), el("p", {}, t.what), el("p", {}, el("span", { class: "lbl" }, "怎么用："), t.use));
    // 放在术语下方，放不下就放上方；左右不出屏（用 clientWidth：页面横向溢出时 innerWidth 会比可见宽度大）
    const vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight, m = 8;
    pop.style.maxWidth = `${Math.min(360, vw - 2 * m)}px`;
    pop.hidden = false;
    Object.assign(POP, { for: span, pinned });
    span.setAttribute("aria-describedby", "term-pop");
    const r = span.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    let top = r.bottom + 6;
    if (top + h > vh - m && r.top - 6 - h > m) top = r.top - 6 - h;
    pop.style.left = `${Math.min(Math.max(m, r.left), vw - w - m)}px`;
    pop.style.top = `${top}px`;
  }
  function hideTerm() {
    if (!POP.el || POP.el.hidden) return;
    POP.el.hidden = true;
    if (POP.for) POP.for.removeAttribute("aria-describedby");
    Object.assign(POP, { for: null, pinned: false });
  }
  function bindTerms() {
    const inPop = (x) => x && POP.el && POP.el.contains(x);
    document.addEventListener("mouseover", (e) => {
      const s = e.target.closest && e.target.closest(".term");
      if (s && !POP.pinned) showTerm(s, false);
    });
    document.addEventListener("mouseout", (e) => {
      if (POP.pinned || !POP.for) return;
      const from = e.target.closest && (e.target.closest(".term") || (inPop(e.target) ? POP.el : null));
      const to = e.relatedTarget;
      if (from && !(to && (POP.for.contains(to) || inPop(to)))) hideTerm();
    });
    document.addEventListener("click", (e) => {
      const s = e.target.closest && e.target.closest(".term");
      if (s) {
        if (POP.for === s && POP.pinned) hideTerm(); else showTerm(s, true);
        e.preventDefault();
      } else if (!inPop(e.target)) hideTerm();
    });
    document.addEventListener("focusin", (e) => { if (e.target.classList && e.target.classList.contains("term") && !POP.pinned) showTerm(e.target, false); });
    document.addEventListener("focusout", (e) => { if (e.target === POP.for && !POP.pinned) hideTerm(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") hideTerm();
      else if ((e.key === "Enter" || e.key === " ") && e.target.classList && e.target.classList.contains("term")) {
        if (POP.for === e.target && POP.pinned) hideTerm(); else showTerm(e.target, true);
        e.preventDefault();
      }
    });
    window.addEventListener("scroll", hideTerm, { passive: true, capture: true });
    window.addEventListener("resize", hideTerm);
  }

  // ---------- 子项详情 ----------
  // 点「强烈偏多」等标签弹出：怎么判定、为什么、对总分的影响、回测可信度。说明和回测结论来自 index.json 的 explain
  //（scoring/explain.py），逐日原始值来自 detail.json。有存档日报的日子以存档的值为准，其余按 detail.json 重算。
  const DET = { el: null, back: null, for: null };
  const layerName = (k) => (S.idx.layers.find((l) => l.key === k) || {}).name || k;
  // 与 indicators/meta.py 的 fmt 一致
  function fmtRaw(kind, v) {
    if (!fin(v)) return "—";
    if (kind === "price") return `$${fmtP(v)}`;
    if (kind === "pct") return `${v.toFixed(2)}%`;
    if (kind === "frac") return `${(v * 100).toFixed(2)}%`;
    if (kind === "frac4") return `${(v * 100).toFixed(4)}%`;
    if (kind === "int") return v.toFixed(0);
    return v.toFixed(3);
  }
  const dv = (group, key, d) => { const a = S.detail && S.detail[group][key], v = a && a[d - S.detail.off]; return fin(v) ? v : null; };
  function zoneIndex(x, score, raw) { // 以分数为准；同一分数对应多个区间时（减半周期位置）再看原始值
    const hit = x.zones.map((z, i) => (z.score === score ? i : -1)).filter((i) => i >= 0);
    if (hit.length < 2) return hit.length ? hit[0] : -1;
    const i = x.edges.filter((e) => raw * x.scale >= e).length;
    return hit.includes(i) ? i : hit[0];
  }
  // 没有存档日报的日子：按重算的原始值拼出与日报相同的「当前值」和「所处区间」（与 report._raw_text、components.zone_text 一致）
  function recomputed(key, d) {
    const x = S.idx.explain && S.idx.explain.components[key], score = S.hist.components[key] && S.hist.components[key][d];
    if (!x || !S.detail || !fin(score)) return null;
    const v = dv("raw", key, d), tone = toneOf(score), st = S.detail.struct[key], e1 = (l) => pct(Math.expm1(l), true, 1);
    let text = "—";
    if (st) { const i = st.i[d - S.detail.off]; text = i == null ? "—" : st.words[i]; }
    else if (!fin(v)) text = "—";
    else if (key.startsWith("pct_")) text = `${fmtRaw(S.idx.explain.formats[key], v)}（近 4 年分位 ${pct(dv("aux", key, d), false)}）`;
    else if (key === "cost_lines") text = `价格 / 已实现价格 ${v.toFixed(2)}`;
    else if (key === "halving_phase") text = `减半后第 ${v.toFixed(0)} 天`;
    else if (key === "mvrv_overlay") text = `当前 / 以往各轮同月 ${v.toFixed(2)}`;
    else if (key === "mvrv_path") text = `同位置差距 ${e1(dv("raw", "mvrv_path_gap", d))}，往轮后续 ${pct(Math.expm1(dv("raw", "mvrv_path_move", d)))}，合计 ${pct(Math.expm1(v))}`;
    else if (key === "ma200") text = `价格 / 200 日均线 ${v.toFixed(2)}`;
    else if (key === "bull_band") text = { 1: "带上方", 0: "带内", "-1": "带下方" }[v] || "—";
    else text = fmtRaw(S.idx.explain.formats[key], v);
    const z = x.zones && x.zones[zoneIndex(x, score, v)];
    return { text, tone, score, zone: z ? `${z.name}（${z.range}）` : (x.names && x.names[score]) || TONE_NAMES[tone] };
  }
  const recomputedAll = (d) => Object.fromEntries(S.idx.components.map((c) => [c.key, recomputed(c.key, d)]).filter(([, v]) => v));
  // 能点开详情的标签；旧的网页数据里没有 explain 时退回普通标签
  const whyTag = (key, attrs, ...kids) => (S.idx.explain && S.idx.explain.components[key]
    ? el("button", { ...attrs, type: "button", class: `${attrs.class} why`, "data-comp": key, "aria-haspopup": "dialog", title: attrs.title || "点击查看判定依据" }, ...kids)
    : el("span", attrs, ...kids));
  const zoneMark = (t) => (t ? el("span", { class: "zm", "aria-hidden": "true" }, (t > 0 ? "▲" : "▼").repeat(Math.abs(t))) : null);
  const zoneCls = (t) => `zone z${t < 0 ? "n" : ""}${Math.abs(t)}`;

  // 按条件打分的子项：把每个条件代入当天的数。[文字, true / false / null（缺数据）]
  function checks(key, d) {
    const a = (k) => dv("aux", k, d), p = a("price"), ok = (x, f) => (fin(p) && fin(x) ? f(x) : null), P = (x) => (fin(x) ? `$${fmtP(x)}` : "缺数据");
    if (key === "cost_lines") {
      const rp = a("realized_price");
      return [["cvdd", "CVDD"], ["balanced_price", "Balanced 价格"]].map(([k, name]) => { const v = a(k), t = fin(v) ? v * 1.1 : null; return [`价格 ≤ ${name} × 1.1（${P(t)}）`, ok(t, (x) => p <= x)]; })
        .concat([[`价格 < 已实现价格（${P(rp)}）`, ok(rp, (x) => p < x)], [`价格 > 已实现价格 × 3（${P(fin(rp) ? rp * 3 : null)}）`, ok(rp, (x) => p > x * 3)]]);
    }
    if (key === "ma200") {
      const m = a("ma_200d"), m0 = a("ma_200d_prev");
      return [[`价格 > 200 日均线（${P(m)}）`, ok(m, (x) => p > x)], [`均线高于 20 天前（${P(m0)}）`, fin(m) && fin(m0) ? m > m0 : null]];
    }
    if (key === "bull_band") {
      const x = a("sma_20w"), y = a("ema_21w"), lo = fin(x) && fin(y) ? Math.min(x, y) : null, hi = fin(x) && fin(y) ? Math.max(x, y) : null;
      return [[`价格 > 支撑带上沿（${P(hi)}）`, ok(hi, (v) => p > v)], [`价格 < 支撑带下沿（${P(lo)}）`, ok(lo, (v) => p < v)]];
    }
    return null;
  }
  function pathSteps(d, score) {
    const now = dv("aux", "mvrv", d), ref = dv("aux", "path_ref", d), next = dv("aux", "path_ref_next", d), rms = dv("aux", "path_rms", d), tot = dv("raw", "mvrv_path", d);
    if (![now, ref, next, rms, tot].every(fin)) return [];
    const r = tot / rms, g = (l) => pct(Math.expm1(l), true, 1), n2 = (x) => x.toFixed(2), n3 = (x) => `${x > 0 ? "+" : ""}${x.toFixed(3)}`;
    return [`同位置差距：本轮 MVRV ${n2(now)}，往轮同一天均值 ${n2(ref)}，靠拢需要 ${g(Math.log(ref / now))}`,
      `往轮后续：再过 ${S.idx.explain.ahead} 天往轮均值到 ${n2(next)}，又走了 ${g(Math.log(next / ref))}`,
      `两段合计 ${g(tot)}，取对数是 ${n3(tot)}；近 4 年的常见幅度（均方根）是 ${rms.toFixed(3)}`,
      `${n3(tot)} ÷ ${rms.toFixed(3)} = ${sc(r)}${Math.abs(r) > 1 ? "，超出 ±1 的部分不算" : ""}，再 × 2，得 ${sc(score)} 分`];
  }

  function detailBody(key, d) {
    const E = S.idx.explain, x = E.components[key], c = S.idx.components.find((k) => k.key === key), H = S.hist;
    const re = recomputed(key, d), vc = S.archived && S.archived[key], hv = H.components[key] && H.components[key][d];
    const cur = { ...(re || {}), ...Object.fromEntries(Object.entries(vc || {}).filter(([, v]) => v != null)) };
    const score = fin(cur.score) ? cur.score : fin(hv) ? hv : null, tone = cur.tone !== undefined ? cur.tone : toneOf(score);
    const sec = (title, ...kids) => el("section", {}, el("h4", {}, title), ...kids.flat());
    const out = [];

    // 怎么判定的
    const how = [];
    if (tone === null) how.push(el("p", {}, "当天没有这个数据，所以不打分，也不参与计算。"));
    else {
      const am = vc && /分位 (\d+)%/.exec(vc.text || ""); // 存档里写了分位就用存档的
      const pc = !key.startsWith("pct_") ? null : am ? am[1] / 100 : dv("aux", key, d);
      how.push(el("p", {}, "当天：", el("strong", {}, cur.text && cur.text !== "—" ? cur.text : cur.zone || TONE_NAMES[tone]),
        fin(pc) ? `，比近 4 年里${pc < 0.01 || pc > 0.99 ? "几乎所有" : `约 ${pct(pc <= 0.5 ? 1 - pc : pc, false)} 的`}日子都${pc <= 0.5 ? "低" : "高"}` : null));
      const ck = checks(key, d);
      if (ck) how.push(el("p", { class: "muted" }, `当天价格 $${fmtP(dv("aux", "price", d))}`),
        el("ul", { class: "ck" }, ck.map(([t, ok]) => el("li", {}, el("span", { class: "m", "aria-label": ok === null ? "缺数据" : ok ? "满足" : "不满足" }, ok === null ? "—" : ok ? "✓" : "✗"), t))));
      if (key === "mvrv_path") how.push(el("ol", {}, pathSteps(d, score).map((t) => el("li", {}, t))));
    }
    const row = (on, a, b, s) => el("tr", { class: on ? "current" : "", "aria-current": on ? "true" : null }, el("td", {}, a, on ? el("span", { class: "here" }, "当天") : null), b === null ? null : el("td", {}, b), el("td", { class: "num" }, s));
    if (x.zones) {
      // 存档日报按当时的区间文字定位，其余按分数定位
      let at = vc && vc.zone ? x.zones.findIndex((z) => vc.zone === `${z.name}（${z.range}）`) : -1;
      if (at < 0 && score !== null) at = zoneIndex(x, score, dv("raw", key, d));
      how.push(el("table", { class: "rules" }, el("tbody", {}, x.zones.map((z, i) => row(i === at, z.range, z.name, z.score ? sc(z.score).replace(/\.00$/, "") : "0")))));
    } else if (x.rules) {
      const half = key.startsWith("dow_") && Math.abs(score) === 1;
      how.push(el("table", { class: "rules" }, el("tbody", {}, x.rules.map(([t, s]) => row(score !== null && (half ? s === "分数减半" || Number(s) === 2 * score : Number(s) === score), t, null, s)))));
    }
    if (vc && fin(vc.score) && fin(hv) && Math.abs(hv - vc.score) > 0.011) how.push(el("p", { class: "warn" }, `这里是当天日报存档的结果。之后数据或算法有变化，现在重算是 ${sc(hv)}，页面上的层得分用的是重算值。`));
    out.push(sec("怎么判定的", how));

    // 为什么
    const zi = x.zones && score !== null ? zoneIndex(x, score, dv("raw", key, d)) : -1;
    const why = tone === null ? null : x.why[`z${zi}`] || x.why[String(tone)] || x.why[tone > 0 ? "up" : tone < 0 ? "down" : "flat"];
    const mg = E.migration, date = dstr(d);
    out.push(sec(tone === null ? "这是什么" : tone > 0 ? "为什么算偏多" : tone < 0 ? "为什么算偏空" : "为什么算中性", el("p", { class: "muted" }, x.what), why ? el("p", {}, why) : null,
      x.note ? el("p", { class: "muted" }, `注意：${x.note}`) : null,
      mg.keys.includes(key) && date >= mg.start && date <= mg.end ? el("p", { class: "warn" }, "⚠ 当天处在交易所钱包迁移期间，这个指标会失真，不要单独拿来判断。") : null));

    // 对总分的影响
    const L = S.idx.layers.find((l) => l.key === c.layer), peers = S.idx.components.filter((k) => k.layer === c.layer && k.weight > 0 && H.components[k.key] && fin(H.components[k.key][d]));
    let inf;
    if (c.weight === 0) inf = c.off ? `不计分（${c.off}），不影响任何分数。` : "不计分：回测显示它对之后 90 天的涨跌没有帮助，只作参考，不影响任何分数。";
    else if (!fin(hv)) inf = score === null ? "当天没有数据，不影响分数。" : "历史重算不包含 4 小时级别，所以它没有计入本页的层得分。";
    else {
      const share = c.weight / peers.reduce((a, k) => a + k.weight, 0), ls = H.layers[c.layer][d], all = contributions(d), me = all.find((l) => l.key === c.layer);
      const lw = me && ls ? me.contrib / ls : L.weight;
      inf = [`${L.name}当天有 ${peers.length} 个计分子项，本项占 ${pct(share, false)}，贡献 `, el("strong", {}, sc(share * hv)), `（${L.name}合计 ${sc(ls)}）。${L.name}占综合分 ${pct(lw, false)}，折合 `, el("strong", {}, sc(share * hv * lw)), `（综合分 ${sc(H.layers.composite[d])}）。`];
    }
    out.push(sec("对总分的影响", el("p", {}, inf)));

    // 可信度
    const ev = x.ev, meta = E.evidence, tr = [];
    if (!ev || !fin(ev.ic)) tr.push(el("p", {}, ev && ev.days ? `只有 ${ev.days} 天数据，不足 ${Math.round(meta.min_days / 365)} 年，还没法检验。` : "没有历史数据，还没法检验。"));
    else {
      const [name, txt] = ev.verdict === "有效" ? ["有效", "分数越高，之后越容易涨，不同时期大体一致，是这些子项里证据较强的一类。"]
        : ev.verdict === "反向" ? ["反向", "分数越高，之后反而越容易跌。"]
          : ev.verdict.startsWith("弱") ? ["较弱", "不同时期方向一致，但还不能排除巧合。"] : ["不显著", "分不清是规律还是巧合，单独看参考价值有限。"];
      tr.push(el("p", {}, el("strong", {}, `${name}：`), txt));
      const ex = tone > 0 ? ev.bull : tone < 0 ? ev.bear : null;
      if (fin(ex)) tr.push(el("p", {}, `历史上它给出${tone > 0 ? "偏多" : "偏空"}的日子，之后 ${meta.h} 天的平均收益比全部日子${ex >= 0 ? "高" : "低"} ${pct(Math.abs(ex), false, 1)}（对数收益）${ex * tone < 0 ? "，与它的方向相反" : ""}。`));
      tr.push(el("p", { class: "muted" }, `${meta.h} 天 IC ${sc(ev.ic)}，90% 区间 ${sc(ev.lo)}～${sc(ev.hi)}；回测 ${ev.since} 至 ${meta.end}。`));
    }
    out.push(sec("回测可信度", tr));

    const title = el("div", { class: "dh" }, el("h3", { id: "detail-title" }, c.label),
      tone === null ? null : el("span", { class: zoneCls(tone) }, zoneMark(tone), `${TONE_NAMES[tone]} ${sc(score).replace(/\.00$/, "")}`),
      el("span", { class: "muted" }, `${layerName(c.layer)} · ${date}`), el("button", { type: "button", class: "x", "aria-label": "关闭", onclick: () => hideDetail(true) }, "×"));
    return [title, el("div", { class: "detail-body" }, out)];
  }

  async function showDetail(btn) {
    hideTerm();
    if (!DET.el) {
      DET.el = el("div", { class: "detail-pop", role: "dialog", "aria-labelledby": "detail-title", tabindex: "-1", hidden: true });
      DET.back = el("div", { class: "detail-back", hidden: true });
      document.querySelector(".viz-root").append(DET.back, DET.el);
    }
    if (DET.for) DET.for.removeAttribute("aria-expanded");
    DET.for = btn;
    btn.setAttribute("aria-expanded", "true");
    const d = S.sel;
    if (!S.detail) {
      DET.el.replaceChildren(el("p", { class: "muted" }, "加载中…"));
      placeDetail();
      await loadDetail();
      if (DET.for !== btn || S.sel !== d) return; // 等待时已关闭或换了日期
    }
    DET.el.replaceChildren(...detailBody(btn.dataset.comp, d));
    if (!S.detail) DET.el.append(el("p", { class: "warn" }, "没有读到逐日明细，当天的数值可能不全。请运行 python -m btc_analyze export 后刷新页面。"));
    annotateTerms(DET.el);
    placeDetail();
    DET.el.scrollTop = 0;
    DET.el.focus({ preventScroll: true });
  }
  // 贴着标签放，随页面一起滚动：下方放得下就放下方，否则放上方，都不够就在可见区域里尽量靠近。窄屏由 CSS 改成底部弹出
  function placeDetail() {
    const pop = DET.el, btn = DET.for;
    if (!btn) return;
    pop.hidden = DET.back.hidden = false;
    pop.style.left = pop.style.top = "";
    if (getComputedStyle(pop).position === "fixed") return;
    const m = 8, vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight, top0 = navLine() + m;
    pop.style.maxHeight = `${Math.max(240, vh - top0 - m)}px`;
    const r = btn.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    const y = r.bottom + 6 + h <= vh - m ? r.bottom + 6 : r.top - 6 - h >= top0 ? r.top - 6 - h : Math.max(top0, vh - m - h);
    // 上下都放不下时会盖住标签，改放到标签的左侧或右侧
    let x = Math.min(Math.max(m, r.left), vw - w - m);
    if (y < r.bottom && y + h > r.top) x = r.right + m + w <= vw - m ? r.right + m : r.left - m - w >= m ? r.left - m - w : x;
    pop.style.left = `${x + window.scrollX}px`;
    pop.style.top = `${y + window.scrollY}px`;
  }
  function hideDetail(refocus = false) {
    if (!DET.for) return;
    const btn = DET.for;
    DET.el.hidden = DET.back.hidden = true;
    btn.removeAttribute("aria-expanded");
    DET.for = null;
    if (refocus && btn.isConnected) btn.focus({ preventScroll: true });
  }
  function bindDetail() { // 要在 bindTerms 之前绑定：Esc 先关术语气泡，再关详情
    document.addEventListener("click", (e) => {
      const b = e.target.closest && e.target.closest(".why");
      if (b) { if (DET.for === b) hideDetail(); else showDetail(b); }
      else if (DET.for && !DET.el.contains(e.target) && !(POP.el && POP.el.contains(e.target))) hideDetail();
    });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !(POP.el && !POP.el.hidden)) hideDetail(true); });
    window.addEventListener("resize", () => { if (DET.for) placeDetail(); });
  }

  // ---------- 预计算 ----------
  // 前向验证：只用所选日期当天已经揭晓的预测（与 forward.evaluate 同口径）
  function forwardStats(d) {
    const F = S.idx.forward;
    if (!F || !F.records.length) return null;
    const recs = F.records.map(([date, h, p, base, onTime, ver]) => ({ i: didx(date), date, h, p, base, onTime, ver })).filter((r) => r.i <= d);
    if (!recs.length) return null;
    const days = new Set(recs.map((r) => r.date));
    const late = new Set(recs.filter((r) => !r.onTime).map((r) => r.date));
    const hs = S.idx.prob.horizons.slice().sort((a, b) => b - a).map((h) => {
      const g = recs.filter((r) => r.h === h && r.onTime);
      const done = g.filter((r) => r.i + h <= d && fin(S.hist.price[r.i]) && fin(S.hist.price[r.i + h]));
      const wait = g.filter((r) => r.i + h > d);
      const row = { h, recorded: g.length, resolved: done.length, eff: done.length / h,
        nextDue: wait.length ? dstr(Math.min(...wait.map((r) => r.i)) + h) : null, bt: S.idx.prob.backtest[String(h)] };
      row.enough = row.eff >= F.min_eff;
      if (done.length) {
        const y = done.map((r) => (S.hist.price[r.i + h] > S.hist.price[r.i] ? 1 : 0));
        const bs = mean(done.map((r, k) => (r.p - y[k]) ** 2)), bb = mean(done.map((r, k) => (r.base - y[k]) ** 2));
        const e = S.idx.prob.edge;
        const hi = done.map((r, k) => [r.p - r.base >= e, y[k]]).filter((x) => x[0]);
        const lo = done.map((r, k) => [r.p - r.base <= -e, y[k]]).filter((x) => x[0]);
        Object.assign(row, { bss: bb > 0 ? 1 - bs / bb : null, up: mean(y), pMean: mean(done.map((r) => r.p)),
          hiN: hi.length, hiUp: hi.length ? mean(hi.map((x) => x[1])) : null, loN: lo.length, loUp: lo.length ? mean(lo.map((x) => x[1])) : null });
      }
      return row;
    });
    // 讲解用的例子：最长期限里最早一条按时的预测（与 forward.evaluate 的 example 一致）
    const hx = Math.max(...S.idx.prob.horizons), ex0 = recs.find((r) => r.h === hx && r.onTime);
    const example = ex0 && fin(S.hist.price[ex0.i]) ? { h: hx, date: ex0.date, p: ex0.p, close: S.hist.price[ex0.i], due: dstr(ex0.i + hx),
      closeDue: ex0.i + hx <= d && fin(S.hist.price[ex0.i + hx]) ? S.hist.price[ex0.i + hx] : null } : null;
    return { first: recs[0].date, days: days.size, late: late.size, hs, example };
  }

  // 深跌概率的前向成绩（与 forward.evaluate_dd 一致）：发生 = 之后 h 天收盘最低点比当天低 thr 以上
  function ddForwardStats(d) {
    const recs = ((S.idx.forward && S.idx.forward.dd_records) || [])
      .map(([date, h, thr, p, base, onTime]) => ({ i: didx(date), date, h, thr, p, base, onTime })).filter((r) => r.i <= d);
    if (!recs.length) return null;
    const keys = [...new Set(recs.map((r) => `${r.h}|${r.thr}`))];
    const rows = keys.map((k) => {
      const [h, thr] = k.split("|").map(Number);
      const g = recs.filter((r) => r.h === h && r.thr === thr && r.onTime);
      const done = g.filter((r) => r.i + h <= d && fin(S.dd90[r.i]));
      const wait = g.filter((r) => r.i + h > d);
      const row = { h, thr, recorded: g.length, resolved: done.length, eff: done.length / h,
        nextDue: wait.length ? dstr(Math.min(...wait.map((r) => r.i)) + h) : null, bt: S.idx.drawdown.backtest[String(thr)] };
      row.enough = row.eff >= S.idx.forward.min_eff;
      if (done.length) {
        const y = done.map((r) => (S.dd90[r.i] < -thr ? 1 : 0)), e = S.idx.prob.edge;
        const bs = mean(done.map((r, k2) => (r.p - y[k2]) ** 2)), bb = mean(done.map((r, k2) => (r.base - y[k2]) ** 2));
        const hi = done.map((r, k2) => [r.p - r.base >= e, y[k2]]).filter((x) => x[0]);
        const lo = done.map((r, k2) => [r.p - r.base <= -e, y[k2]]).filter((x) => x[0]);
        Object.assign(row, { bss: bb > 0 ? 1 - bs / bb : null, rate: mean(y), pMean: mean(done.map((r) => r.p)),
          hiN: hi.length, hiRate: hi.length ? mean(hi.map((x) => x[1])) : null, loN: lo.length, loRate: lo.length ? mean(lo.map((x) => x[1])) : null });
      }
      return row;
    });
    return { first: recs[0].date, rows };
  }

  function prepare() {
    const H = S.hist, n = H.price.length;
    S.n = n;
    S.t0 = Date.parse(H.start + "T00:00:00Z");
    S.e0 = Math.max(0, didx(S.idx.eval_start));
    const C = H.layers.C, T = H.layers.T;
    S.sf = stateSeries(C, T);
    S.state = S.sf.state;
    const lp = H.price.map((p) => (fin(p) && p > 0 ? Math.log(p) : NaN));
    S.lp = lp;
    S.fwd = {};
    for (const h of [7, 30, 90, 180, 365]) S.fwd[h] = lp.map((v, i) => (i + h < n ? lp[i + h] - v : NaN));
    // 未来 90 天最大回撤（≤ 0）
    S.dd90 = new Array(n).fill(NaN);
    for (let i = 0; i + 90 < n; i++) {
      let m = Infinity;
      for (let j = i + 1; j <= i + 90; j++) if (H.price[j] < m) m = H.price[j];
      S.dd90[i] = Math.min(0, m / H.price[i] - 1);
    }
    // 90 天实现波动（年化，样本标准差）
    const r = lp.map((v, i) => (i ? v - lp[i - 1] : NaN));
    S.rv90 = new Array(n).fill(NaN);
    S.rv30 = new Array(n).fill(NaN);
    for (const [w, out] of [[90, S.rv90], [30, S.rv30]]) {
      for (let i = w; i < n; i++) {
        let s = 0, s2 = 0, k = 0;
        for (let j = i - w + 1; j <= i; j++) if (fin(r[j])) { s += r[j]; s2 += r[j] * r[j]; k++; }
        if (k === w) out[i] = Math.sqrt(Math.max(0, (s2 - (s * s) / k) / (k - 1)) * 365);
      }
    }
  }

  // ---------- 截至所选日期的统计 ----------
  // 置信度档位（与 scoring.confidence_level 一致）：周期层与趋势层明显冲突 → 低；|得分| ≥ 0.3 的层有两层以上且方向一致 → 高
  function confLevel(c, t, s) {
    if (fin(c) && fin(t) && c * t < 0 && Math.abs(c) >= 0.5 && Math.abs(t) >= 0.5) return "低";
    const xs = [c, t, s].filter((x) => fin(x) && Math.abs(x) >= 0.3);
    return xs.length >= 2 && new Set(xs.map(Math.sign)).size === 1 ? "高" : "中";
  }
  // 与所选日综合分方向相同（≥ +0.3 / 以下）的历史日子，按置信度统计 h 天后上涨比例（与 report.conf_stats 一致）
  function confStats(d, bullish, h = 90) {
    const L = S.hist.layers, side = S.idx.confidence.side, idx = { 高: [], 中: [], 低: [] }, up = { 高: 0, 中: 0, 低: 0 };
    for (let i = S.e0; i + h <= d; i++) {
      const c = L.C[i], t = L.T[i], comp = L.composite[i], f = S.fwd[h][i];
      if (!fin(c) || !fin(t) || !fin(comp) || !fin(f) || (comp >= side) !== bullish) continue;
      const lv = confLevel(c, t, L.S ? L.S[i] : null);
      idx[lv].push(i);
      if (f > 0) up[lv]++;
    }
    return ["高", "中", "低"].map((lv) => ({ lv, days: idx[lv].length, episodes: episodes(idx[lv]), up: idx[lv].length ? up[lv] / idx[lv].length : NaN }));
  }
  // 各层对综合分的贡献 = 层得分 × 层权重（缺层时按剩余权重归一），加总即综合分
  function contributions(d) {
    const L = S.hist.layers, avail = S.idx.layers.filter((l) => fin(L[l.key] && L[l.key][d]));
    const wsum = avail.reduce((a, l) => a + (l.weight || 0), 0);
    return avail.map((l) => ({ ...l, score: L[l.key][d], contrib: wsum ? (L[l.key][d] * (l.weight || 0)) / wsum : NaN }));
  }

  function stateStats(d) {
    const rows = {};
    const keys = S.idx.states.map((s) => s.key);
    const groups = Object.fromEntries(keys.map((k) => [k, []]));
    const all = [];
    for (let i = S.e0; i < d; i++) { const k = S.state[i]; if (k) { groups[k].push(i); all.push(i); } }
    const one = (list) => {
      const r = { days: list.length, episodes: episodes(list) };
      for (const h of [90, 180, 365]) {
        const ok = list.filter((i) => i + h <= d && fin(S.fwd[h][i]));
        const f = ok.map((i) => S.fwd[h][i]);
        r[`n${h}`] = f.length;
        r[`up${h}`] = f.length ? f.filter((x) => x > 0).length / f.length : NaN;
        r[`mean${h}`] = f.length ? Math.exp(mean(f)) - 1 : NaN;
        r[`ep${h}`] = episodes(ok);
      }
      const dd = list.filter((i) => i + 90 <= d && fin(S.dd90[i])).map((i) => S.dd90[i]);
      r.dd_median = quantile([...dd].sort((a, b) => a - b), 0.5);
      r.dd_gt30 = dd.length ? dd.filter((x) => x < -0.3).length / dd.length : NaN;
      return r;
    };
    for (const k of keys) rows[k] = one(groups[k]);
    rows.all = one(all);
    return rows;
  }
  function drawdownRisk(d) {
    const C = S.hist.layers.C, nb = S.idx.risk_labels.length;
    const g = Array.from({ length: nb }, () => []);
    for (let i = S.e0; i < d; i++) {
      const b = riskBucket(C[i]);
      if (b != null && i + 90 <= d && fin(S.dd90[i])) g[b].push(S.dd90[i]);
    }
    let allDd = [];
    for (let i = S.e0; i < d; i++) if (S.state[i] && i + 90 <= d && fin(S.dd90[i])) allDd.push(S.dd90[i]);
    return {
      rows: g.map((a, k) => {
        const s = [...a].sort((x, y) => x - y);
        return { label: S.idx.risk_labels[k], days: a.length, median: quantile(s, 0.5), p10: quantile(s, 0.1),
                 gt20: a.length ? a.filter((x) => x < -0.2).length / a.length : NaN,
                 gt30: a.length ? a.filter((x) => x < -0.3).length / a.length : NaN };
      }),
      allGt30: allDd.length ? allDd.filter((x) => x < -0.3).length / allDd.length : NaN,
    };
  }
  function volRanges(d, close) {
    const dv = S.hist.dvol, useD = fin(dv[d]);
    const sig = useD ? dv : S.rv90;
    const sigma = sig[d];
    const out = { source: useD ? "DVOL（Deribit 30 天隐含波动）" : "90 天实现波动", sigma, rv30: S.rv30[d], ranges: [] };
    if (!fin(sigma)) return out;
    for (const h of [7, 30]) {
      const s = sigma * Math.sqrt(h / 365);
      let n = 0, h1 = 0, h2 = 0;
      for (let i = 0; i < d; i++) {
        if (i + h > d || !fin(sig[i]) || !fin(S.fwd[h][i])) continue;
        const z = Math.abs(S.fwd[h][i] / (sig[i] * Math.sqrt(h / 365)));
        n++; if (z <= 1) h1++; if (z <= 2) h2++;
      }
      out.ranges.push({ days: h, sigma: s, lo1: close * Math.exp(-s), hi1: close * Math.exp(s),
                        lo2: close * Math.exp(-2 * s), hi2: close * Math.exp(2 * s),
                        hit1: n ? h1 / n : NaN, hit2: n ? h2 / n : NaN, n });
    }
    return out;
  }
  function stateName(k) { return k ? S.idx.states.find((s) => s.key === k).name : "—"; }
  function transitions(d) { // 与 report._transitions 一致
    const th = S.idx.thresholds, b = th.band, zc = S.sf.zc[d], zt = S.sf.zt[d], out = [];
    const nm = (a, t) => stateName(ZONE_STATE[`${a},${t}`]);
    const f = (x, k) => (+x.toFixed(k)).toFixed(k);
    if (zc === 1) out.push(`周期层降到 ${f(th.c_cheap - b, 2)} 以下（价格回升或估值指标回到中性）→ ${nm(0, zt)}`);
    else if (zc === -1) out.push(`周期层回到 ${f(th.c_expensive + b, 2)} 以上 → ${nm(0, zt)}`);
    else out.push(`周期层升到 ${th.c_cheap} 以上 → ${nm(1, zt)}；降到 ${th.c_expensive} 以下 → ${nm(-1, zt)}`);
    if (zt === -1) out.push(`趋势层回到 ${f(th.t_down + b, 1)} 以上（如收复 200 日均线、道氏结构转为震荡或上升）→ ${nm(zc, 0)}`);
    else if (zt === 1) out.push(`趋势层跌破 ${f(th.t_up - b, 1)} → ${nm(zc, 0)}`);
    else out.push(`趋势层升到 ${th.t_up} 以上 → ${nm(zc, 1)}；降到 ${th.t_down} 以下 → ${nm(zc, -1)}`);
    out.push(`新状态要连续 ${th.confirm_days} 天成立才会切换。`);
    if (S.sf.raw[d] !== S.sf.state[d])
      out.push(`按今天的档位已是「${stateName(S.sf.raw[d])}」（连续 ${S.sf.pending[d]} 天），再持续 ${th.confirm_days - S.sf.pending[d]} 天就会切换。`);
    return out;
  }

  // ---------- 数据加载 ----------
  async function getJSON(url) {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${url}：HTTP ${r.status}`);
    return r.json();
  }
  async function loadReport(date) {
    if (!S.idx.report_dates.includes(date)) return null;
    if (!S.reports.has(date)) S.reports.set(date, getJSON(`/data/reports/${date}.json`).catch(() => null));
    return S.reports.get(date);
  }
  function loadDetail() {
    if (!S.detailLoad) {
      const hist = S.hist;
      S.detailLoad = getJSON("/data/detail.json").then((x) => {
        if (S.hist !== hist || x.end !== hist.end) throw new Error("数据已更新");
        S.detail = { ...x, off: didx(x.start) };
      }).catch(() => { if (S.hist === hist) S.detailLoad = null; }); // 失败后下次再试
    }
    return S.detailLoad;
  }
  async function load() {
    S.detail = S.detailLoad = null;
    S.idx = await getJSON("/data/index.json");
    S.hist = await getJSON("/data/history.json");
    S.reports.clear();
    prepare();
  }

  // ---------- 渲染 ----------
  function tile(label, value, detail, { hero = false, swatch = null } = {}) {
    return el("div", { class: "tile" },
      el("div", { class: "label" }, label),
      el("div", { class: `value${hero ? " hero-figure" : ""}` }, swatch ? el("span", { class: "swatch", style: `background:${swatch}` }) : null, value),
      detail ? el("div", { class: "detail" }, detail) : null);
  }

  // 综合分拆解：每层一根条（层得分 × 权重），正绿负红，最后一根是综合分；背景按结论阈值分档
  function scoreCard(d, comp, p90) {
    const rows = contributions(d), conc = conclusionOf(comp);
    const W = 640, LW = 150, RW = 54, rowH = 26, top = 24, X0 = LW, X1 = W - RW;
    const H = top + (rows.length + 1) * rowH + 14;
    const x = (v) => X0 + ((Math.max(-2, Math.min(2, v)) + 2) / 4) * (X1 - X0);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "decomp", role: "img",
      "aria-label": `综合分 ${sc(comp)} 由各层贡献组成：` + rows.map((r) => `${r.name} ${sc(r.contrib)}`).join("，") });
    // 分档背景与标注
    const cuts = S.idx.conclusions.map(([th]) => th).filter((th) => th > -2).sort((a, b) => a - b); // -1, -0.3, 0.3, 1
    const edges = [-2, ...cuts, 2];
    const names = ["偏空", "略偏空", "中性", "略偏多", "偏多"];
    for (let k = 0; k < edges.length - 1; k++) {
      const a = x(edges[k]), b = x(edges[k + 1]);
      if (k % 2 === 0) svg.append(sv("rect", { x: a, y: top - 4, width: b - a, height: H - top - 6, class: "band" }));
      svg.append(sv("text", { x: (a + b) / 2, y: 14, class: "zone-lbl", "text-anchor": "middle" }, names[k]));
    }
    for (const th of cuts) svg.append(sv("line", { x1: x(th), x2: x(th), y1: top - 4, y2: H - 10, class: "cut" }));
    svg.append(sv("line", { x1: x(0), x2: x(0), y1: top - 4, y2: H - 10, class: "zero" }));
    const bar = (i, v, label, sub, strong) => {
      const y = top + i * rowH, a = x(0), b = x(v);
      svg.append(sv("text", { x: 0, y: y + 13, class: strong ? "row-lbl strong" : "row-lbl" }, label));
      if (sub) svg.append(sv("text", { x: LW - 8, y: y + 13, class: "row-sub", "text-anchor": "end" }, sub));
      if (fin(v)) {
        svg.append(sv("rect", { x: Math.min(a, b), y: y + (strong ? 2 : 4), width: Math.max(1, Math.abs(b - a)), height: strong ? 14 : 10,
          rx: 2, class: v >= 0 ? "bar-pos" : "bar-neg" }));
        svg.append(sv("text", { x: X1 + 6, y: y + 13, class: strong ? "row-val strong" : "row-val" }, sc(v)));
      }
    };
    rows.forEach((r, i) => bar(i, r.contrib, r.name, `${sc(r.score)} × ${Math.round((r.weight || 0) * 100)}%`, false));
    svg.append(sv("line", { x1: 0, x2: W, y1: top + rows.length * rowH - 3, y2: top + rows.length * rowH - 3, class: "sep" }));
    bar(rows.length, comp, `综合分（${conc}）`, null, true);

    // 置信度与同类历史
    const C = S.hist.layers.C[d], T = S.hist.layers.T[d], Sl = S.hist.layers.S ? S.hist.layers.S[d] : null;
    const lv = confLevel(C, T, Sl), side = S.idx.confidence.side, bullish = comp >= side;
    const cs = confStats(d, bullish).filter((x) => x.days);
    const items = cs.map((x) => `${x.lv === lv ? "**" : ""}${x.lv} ${pct(x.up, false)}（${x.episodes} 段）${x.lv === lv ? "**" : ""}`);
    let txt = `置信度 **${lv}**（${S.idx.confidence.reasons[lv]}）。截至该日，综合分${bullish ? " ≥ " : " < "}+${side} 的日子 90 天后上涨占比按置信度：${items.join(" / ")}。`;
    const mine = cs.find((x) => x.lv === lv);
    if (p90 && mine && fin(mine.up) && Math.abs(mine.up - p90.p) >= S.idx.prob.edge) {
      const gap = mine.up - p90.p;
      txt += `同类日子的实际上涨占比比该日的概率（${pct(p90.p, false)}）${gap < 0 ? "低" : "高"} ${Math.abs(gap * 100).toFixed(0)} 个百分点，概率可能偏${gap < 0 ? "乐观" : "悲观"}。`;
    }
    return el("div", { class: "card", "data-nav": "综合分" },
      el("h2", {}, "综合分拆解"),
      el("div", { class: "chart-wrap" }, svg),
      el("p", {}, rich(txt)),
      el("p", { class: "hint" }, "每根条 = 层得分 × 层权重，加起来就是综合分；90 天上涨概率由综合分换算。条越长，这一层对结论的影响越大。"));
  }

  function table(head, rows, { numCols = [] } = {}) {
    const t = el("table", {},
      el("thead", {}, el("tr", {}, head.map((h, j) => el("th", { class: numCols.includes(j) ? "num" : null }, h)))),
      el("tbody", {}, rows));
    return el("div", { class: "table-wrap" }, t);
  }

  // 档位、箭头、偏向都由日报（scoring/shortpos.py）算好放进 view.shortpos；箭头表示信号高低，颜色表示偏多 / 偏空。
  // 2026-12-19 之前的存档日报是三档（1/3、2/3），没有 tier / arrow 字段，按三档补箭头。
  const SHORTPOS_HOW = {
    5: { mom: "分位 ≥ 80% 很强↑↑ 偏多；其余四档都接近基准，无明显倾向",
      crowd: "分位 < 20% 很不拥挤↓↓ 偏多；≥ 60% 拥挤↑ / 很拥挤↑↑ 偏空；中间无明显倾向" },
    3: { mom: "≥ 67% 强↑ 偏多；< 33% 弱↓、中间为中，都无明显倾向", crowd: "≥ 67% 拥挤↑ 偏空；< 33% 不拥挤↓ 偏多；中间为中性" },
  };
  const shortposArrow = (x) => (x.arrow != null ? x.arrow : !fin(x.value) ? "" : x.value >= 2 / 3 ? "↑" : x.value < 1 / 3 ? "↓" : "");
  // 短线位置（试用）：当天两个信号的档位 + 7 / 14 天前存档档位的到期回看（数据来自存档日报 view.shortpos）
  function shortposCard(sp) {
    const zoneOf = (x) => {
      if (x.tone == null || !fin(x.value)) return el("span", { class: "muted" }, "—");
      return el("span", { class: `zone z${x.tone < 0 ? "n" : ""}${Math.abs(x.tone)}`, title: `分位 ${Math.floor(+(x.value * 100).toFixed(6))}%；${x.tone ? TONE_NAMES[x.tone] : "无明显倾向"}` },
        x.label + shortposArrow(x));
    };
    const rows = sp.signals.map((x) => {
      const bt = (h) => {
        const b = (x.backtest || []).find((y) => y.h === h);
        return b ? `${pct(b.up, false)}（全部日子 ${pct(b.base, false)}）` : "—";
      };
      return el("tr", {}, el("td", { class: "nowrap" }, x.name), el("td", { class: "num" }, fin(x.value) ? `${Math.floor(+(x.value * 100).toFixed(6))}%` : "—"), el("td", { class: "nowrap" }, zoneOf(x)),
        el("td", { class: "muted" }, SHORTPOS_HOW[sp.tiers === 5 ? 5 : 3][x.key] || ""), el("td", { class: "num" }, bt(7)), el("td", { class: "num" }, bt(14)));
    });
    const kids = [el("h2", {}, "短线位置 ", el("span", { class: "tag", title: "回测有效，前向验证进行中" }, "试用，未经前向验证")),
      table(["信号", "当前分位", "档位", "怎么看", "回测：该档 7 天后上涨占比", "该档 14 天后上涨占比"], rows, { numCols: [1, 4, 5] })];
    if (sp.lookback.length) {
      // 当时的偏向说对没有（与 report._verdict 一致）；老存档没有 verdict 字段时在这里补
      const verdict = (x, ret) => x.verdict != null ? x.verdict
        : x.tone == null ? "" : x.tone === 0 ? "无倾向，不判断" : `${x.tone > 0 ? "偏多" : "偏空"}，${x.tone * ret > 0 ? "✓ 说对" : "✗ 说错"}`;
      const back = sp.lookback.map((b) => {
        const i0 = didx(b.date), c0 = fin(b.close0) ? b.close0 : S.hist.price[i0], c1 = fin(b.close1) ? b.close1 : S.hist.price[i0 + b.h];
        return el("tr", {},
          el("td", { class: "nowrap" }, `${b.h} 天前`),
          el("td", { class: "nowrap num" }, `${b.date.slice(5)}：${fmtP(c0)}`),
          el("td", { class: "nowrap num" }, `${dstr(i0 + b.h).slice(5)}：${fmtP(c1)}`),
          el("td", { class: `num ${signCls(b.ret)}` }, pct(b.ret, true, 1)),
          ...b.signals.map((x) => el("td", { class: "nowrap" }, zoneOf(x), el("div", { class: "muted small" }, verdict(x, b.ret)))),
          el("td", { class: "muted" }, { on_time: "存档", late: "补记，不计分", recomputed: "回算，不计分" }[b.source] || ""));
      });
      kids.push(el("h3", {}, "到期回看：以前的判断说对没有"),
        el("p", { class: "hint", style: "margin:0 0 8px" }, "拿 7 / 14 天前那天收盘时的档位，对照从那天收盘到所选日收盘的实际涨跌：偏多（绿）就看涨、偏空（红）就看跌，无倾向（灰）不判断。"
          + "单次对错接近抛硬币，长期累计的成绩看日报全文第 9 节。"),
        table(["", "当时收盘", "到所选日收盘", "实际涨跌", ...sp.signals.map((x) => `当时的${x.name}`), "来源"], back, { numCols: [1, 2, 3] }),
        sp.lookback.some((b) => b.source === "recomputed")
          ? el("p", { class: "hint" }, "回算：那天还没有存档，用截至那天的数据重算，与当天实时算的一致，但不计入前向成绩。") : null);
    } else {
      kids.push(el("p", { class: "muted" }, "7 / 14 天前的数据不足，无法回看。"));
    }
    kids.push(el("p", { class: "hint" },
      "短线动能：日线 RSI、30 天区间位置、近 14 天涨跌、偏离 50 日 EMA 在最近 3 年里的分位均值，越强之后越容易涨（动量，不是超买），效果集中在很强档；2022-10 以来效果减半。"
      + "多空拥挤：全市场多空人数比、大户多空持仓比在最近 1 年里的分位均值，越拥挤之后越容易跌。"
      + (sp.tiers === 5 ? "档位分五档：↓↓ 很低、↓ 低、中、↑ 高、↑↑ 很高（分位 20% / 40% / 60% / 80% 划分）；" : "档位后的 ↑ / ↓ 表示信号处在高档 / 低档；")
      + "颜色是回测里该档之后的偏向：偏多（绿）/ 偏空（红）/ 无明显倾向（灰）。"
      + "只是短线时机参考，不进综合分；两端档位与基准只差 5～15 个百分点，单次判断接近抛硬币。累计前向成绩见日报全文第 9 节。"));
    return el("div", { class: "card", "data-nav": "短线" }, ...kids);
  }

  // 链上数据受钱包迁移影响（内容来自 migration.py，与日报第 1 节一致）
  // 周期层总览：每个指标一张小卡，分四组。明细（成本线、往轮 MVRV 等）来自存档日报的 view.cycle；
  // 旧存档没有这份明细，只列子项；没有存档日报的日子没有原始值，用分数代替。
  const VALUATION = ["pct_mvrv_z", "pct_nupl", "pct_puell_multiple", "pct_two_year_ma_ratio", "ahr999", "supply_in_profit"];
  function cycleCard(d, view) {
    const H = S.hist, cyc = view && view.cycle;
    const meta = Object.fromEntries(S.idx.components.filter((c) => c.layer === "C" && H.components[c.key]).map((c) => [c.key, c]));
    const vcs = S.comps;
    // "极低估（分位 <10%）" → ["极低估", "分位 <10%"]
    const split = (s) => [s.split("（")[0].trim(), [...s.matchAll(/（([^）]*)）/g)].map((m) => m[1]).join(" · ")];
    const item = (key) => {
      const c = meta[key];
      if (!c) return null;
      const v = H.components[key][d], vc = vcs[key];
      const tone = vc && vc.tone !== undefined ? vc.tone : toneOf(v);
      let [zone, rule] = vc && vc.zone ? split(vc.zone) : [tone === null ? "" : TONE_NAMES[tone], ""];
      if (/^[<≥\d]/.test(rule)) rule = `区间 ${rule}`;
      const [text, extra] = vc && vc.text !== "—" ? split(vc.text) : ["", ""];
      // "价格 / 已实现价格 1.00"、"减半后第 980 天" 这类带说明的，把末尾的数拆出来当数值
      const m = /^(.*[\u4e00-\u9fff])\s*([+-]?[\d.,]+(?:%| 天)?)$/.exec(text), pre = m && !m[1].endsWith("第") ? m[1].replace(/，合计$/, "") : "";
      return { c, v, tone, zone, value: m ? m[2] : text,
        note: extra.includes("分位") ? extra.replace("近 4 年", "") : [pre || rule, extra].filter(Boolean).join(" · ") };
    };
    const tag = (x) => {
      if (!x) return null;
      if (x.c.weight === 0) return whyTag(x.c.key, { class: "tag", title: x.c.off || "回测无效，只作参考展示" }, "不计分");
      if (x.tone === null) return el("span", { class: "zone z0" }, "缺数据");
      return whyTag(x.c.key, { class: zoneCls(x.tone) }, zoneMark(x.tone),
        x.value ? `${x.zone} ${sc(x.v).replace(/\.00$/, "")}` : x.zone);
    };
    const cell = (label, value, note, { bar = null, x = null, title = null } = {}) => el("div", { class: "ind", title },
      el("div", { class: "k" }, label), el("div", { class: "v" }, value), note ? el("div", { class: "n" }, note) : null, bar, tag(x));
    const comp = (key) => { // 没有存下原始值的，用分数代替
      const x = item(key);
      return x && cell(x.c.label, x.value || sc(x.v), x.value ? x.note : view && fin(x.v) ? "分数，当日未存数值" : null, { x, title: x.c.rule });
    };
    const group = (name, right, cells, hint) => {
      const cs = cells.filter(Boolean);
      return cs.length ? [el("div", { class: "ind-head" }, el("h3", {}, name), right ? el("div", { class: "r" }, right) : null),
        el("div", { class: "inds", style: `--n:${Math.max(5, Math.min(6, cs.length))}` }, cs), hint ? el("p", { class: "hint" }, hint) : null] : [];
    };

    const count = { 1: 0, 0: 0, "-1": 0 };
    Object.keys(meta).map(item).forEach((x) => { if (x.tone !== null && x.c.weight !== 0) count[Math.sign(x.tone)] += 1; });
    const parts = group("估值", view || S.detail ? "分位为近 4 年" : "该日没有存档日报，数字是各子项的分数（-2～+2）", VALUATION.map((k) => comp(k)));

    const cost = cyc && cyc.cost.length ? [...cyc.cost].sort((a, b) => b.value - a.value) : null;
    if (cost) {
      const lo = Math.min(0, ...cost.map((x) => x.dist)), hi = Math.max(0, ...cost.map((x) => x.dist)), w = hi - lo || 1;
      const at = (v) => ((v - lo) / w) * 100;
      const cl = item("cost_lines");
      parts.push(...group(`成本线（现价 ${fmtP(view.close)}）`, cl ? [`${cl.c.label} `, tag(cl)] : null,
        cost.map((x) => cell(x.label, fmtP(x.value), [`现价${x.dist < 0 ? "低" : "高"} ${pct(Math.abs(x.dist), false, 1)}`, x.stale ? el("span", { class: "nb" }, ` · 截至 ${x.stale}`) : null], {
          x: x.key === "wma_200" ? item("pct_price_vs_wma_200") : null,
          bar: el("div", { class: "bar", "aria-hidden": "true" },
            el("span", { class: "f", style: `left:${at(Math.min(0, x.dist))}%;width:max(2px, ${(Math.abs(x.dist) / w) * 100}%)` }),
            el("span", { class: "z", style: `left:${at(0)}%` })) })),
        "小条以竖线为界：向左 = 现价低于这条成本线，向右 = 高于，越长离得越远。"));
    }

    const m = cyc && cyc.mvrv, n2 = (x) => (fin(x) ? x.toFixed(2) : "—");
    if (m) {
      const p = item("mvrv_path"), next = (x) => `${m.ahead} 天后 ${n2(x)}`;
      parts.push(...group(`MVRV 与往轮同一位置（减半后第 ${m.day} 天）`,
        [`差距 ${pct(m.gap, true, 1)} · 往轮后续 ${pct(m.move)} · 路径引力 ${pct(m.total)} `, tag(p)],
        [cell("本轮", n2(m.now), "当前"), cell("往轮均值", n2(m.ref), next(m.ref_next)),
          ...m.cycles.map((c) => cell(`${c.year} 轮`, n2(c.at), next(c.next)))],
        `往轮只有 ${m.cycles.length} 轮，均值是参照，不是目标价。`));
    }

    const o = cyc && cyc.pos, ch = cyc && cyc.chips, hx = item("halving_phase");
    const rest = [...(cost ? [] : ["cost_lines", "pct_price_vs_wma_200"]), ...(m ? [] : ["mvrv_path"])];
    parts.push(...group(rest.length === 3 ? "成本线、路径与位置" : "位置与参考", null, [...rest.map(comp),
      o && hx ? cell(hx.c.label, `${fmtP(o.days_since_halving)} 天`, `${o.halving_cycle} 年减半后第 ${o.months_since_halving} 个月`, { x: hx, title: hx.c.rule }) : comp("halving_phase"),
      comp("pi_cycle"),
      o && fin(o.ath) ? cell("距历史高点", pct(o.drawdown_from_ath, true, 1), `${fmtP(o.ath)}，已 ${fmtP(o.days_since_ath)} 天`) : null,
      comp("pct_mayer_multiple"),
      ch ? cell("筹码集中度 ±5%", `${ch.now.toFixed(2)}%`, `7 日均 ${ch.avg7.toFixed(2)}%${ch.days < 7 ? "（不足 7 天）" : ""}`) : null]));

    return el("div", { class: "card", "data-nav": "周期层" },
      el("div", { class: "ind-head" }, el("h2", {}, "周期层 ", el("span", { class: signCls(H.layers.C[d]) }, sc(H.layers.C[d]))),
        el("div", { class: "r" }, `计分子项：偏多 ${count[1]} · 中性 ${count[0]} · 偏空 ${count[-1]}${S.idx.explain ? " · 点标签看判定依据" : ""}`)),
      parts);
  }

  function migrationCard(m) {
    return el("div", { class: "card", "data-nav": "钱包迁移" }, el("h2", {}, "⚠ 链上数据受钱包迁移影响"),
      el("p", {}, "交易所和大户正把币搬到新地址。币在自己的钱包之间移动，也会把「最后移动价格 / 时间」重置为移动当天，下面这些指标因此失真，迁移期间不要单独拿来判断。"),
      el("ul", { class: "bul" },
        el("li", {}, rich(m.impact)),
        el("li", {}, `受影响的计分子项：${m.affected}。`), el("li", {}, `受影响的参考指标：${m.affected_other}。`),
        m.traces ? el("li", {}, m.traces) : null),
      el("h3", {}, "查到的迁移数量"),
      table(["数量", "截至", "来源"], m.facts.map((f) => el("tr", {}, el("td", {}, rich(f.text)), el("td", { class: "nowrap" }, f.asof),
        el("td", {}, el("a", { href: f.url, target: "_blank", rel: "noopener noreferrer" }, f.source))))),
      el("p", { class: "hint" }, `${m.checked} 人工查证，口径不同且互相重叠，不能相加。${m.stale ? "数字已超过两周未更新，请重新查证。" : ""}${m.next}`));
  }

  async function render() {
    const d = S.sel, H = S.hist, date = dstr(d);
    const app = $("#app");
    const rep = await loadReport(date);
    if (S.sel !== d) return; // 已切换到别的日期
    const view = rep && rep.view;
    if (!view && S.idx.explain) await loadDetail(); // 没有存档日报：子项原始值从逐日明细取
    if (S.sel !== d) return;
    // 当天各子项的当前值和区间：有存档用存档，否则用重算的
    S.archived = view ? Object.fromEntries(view.components.map((c) => [c.key, c])) : null;
    S.comps = S.archived || recomputedAll(d);
    const C = H.layers.C[d], T = H.layers.T[d], comp = H.layers.composite[d];
    const key = S.state[d];
    const close = rep && fin(rep.close) ? rep.close : H.price[d];
    const st = stateStats(d), dr = drawdownRisk(d), vol = volRanges(d, close);
    const bucket = riskBucket(C);
    const ddp = ddProb(d), d20 = ddp ? ddp.find((x) => x.thr === 0.2) : null;
    const level = ddLevel(d20 ? d20.p : NaN);
    const ddText = ddp ? ddp.map((x) => `跌超 ${pct(x.thr, false)} 的概率 ${pct(x.p, false)}（历史平均 ${pct(x.base, false)}）`).join("；") : null;
    const ddCtx = (view && view.dd_context) || [];
    const ddIv = ((view && view.dd) || []).find((x) => x.thr === 0.2);
    const levelColor = { 高: "var(--risk-high)", 中: "var(--risk-mid)", 低: "var(--risk-low)" }[level];
    const v30 = vol.ranges.find((x) => x.days === 30);
    const probs = Object.fromEntries(S.idx.prob.horizons.map((h) => [h, upProb(d, h)]));
    const p90 = probs[90], p30 = probs[30];

    $("#date").value = date;
    $("#prev").disabled = d <= S.e0;
    $("#next").disabled = d >= S.n - 1;
    $("#archived").value = rep ? date : "";
    if (location.hash.slice(1) !== date) history.replaceState(null, "", `#${date}`);
    document.title = `BTC 周期日报 ${date}`;

    const parts = [];
    parts.push(el("div", { class: "banner" },
      el("strong", {}, `${date}（UTC 收盘）`), `　收盘 ${fmtP(close)}　`,
      rep ? `存档日报，生成于 ${rep.generated_at}` :
        `该日没有存档日报：周期状态、分数、风险、波动${S.detail ? "和子项数值" : ""}按当时可得的数据重算；关键位${S.detail ? "和情景" : "、情景和子项原始值"}只有存档日报才有。`,
      el("div", { class: "reading" }, READING)));

    // 一句话结论
    const stInfo = key ? S.idx.states.find((s) => s.key === key) : null;
    parts.push(el("div", { class: "hero", "data-nav": "结论" },
      tile("周期状态", stInfo ? stInfo.name : "数据不足", stInfo ? stInfo.desc : null, { hero: true, swatch: key ? stVar(key) : null }),
      tile("90 天深跌风险", level, ddText ? `90 天内最大跌幅的概率，${ddText}。由周期层和趋势层估计。${ddIv && fin(ddIv.lo) ? `样本少，跌超 20% 的概率 90% 区间 ${pct(ddIv.lo, false)}～${pct(ddIv.hi, false)}。` : ""}` : null,
        { swatch: levelColor || null }),
      tile("30 天波动（1σ）", v30 ? `±${((Math.exp(v30.sigma) - 1) * 100).toFixed(0)}%` : "—",
        v30 ? `${fmtP(v30.lo1)} ～ ${fmtP(v30.hi1)}（${vol.source.startsWith("DVOL") ? "DVOL" : "实现波动"}）` : null),
      tile("90 天上涨概率（参考）", p90 ? pct(p90.p, false) : "—",
        `90 天后收盘高于当日的可能性，不是涨幅。${p90 ? `历史基准 ${pct(p90.base, false)}；` : ""}${p30 ? `30 天 ${pct(p30.p, false)}（基准 ${pct(p30.base, false)}，只作参考）；` : ""}`
        + `短期倾向 ${view ? view.conclusion : conclusionOf(comp)}（综合分 ${sc(comp)}）`)));

    // 周期层总览
    if (fin(C)) parts.push(cycleCard(d, view));

    // 打分拆解
    if (fin(comp)) parts.push(scoreCard(d, comp, p90));

    // 要点
    const bl = [];
    if (key) {
      const s = st[key], a = st.all;
      bl.push(`截至该日，历史上处于「${stName(key)}」的 ${s.days} 天（${s.episodes} 段）：之后 180 天上涨占比 ${pct(s.up180, false)}、平均 ${pct(s.mean180)}；365 天上涨占比 ${pct(s.up365, false)}、平均 ${pct(s.mean365)}（${s.ep365} 段）。全部日子分别为 ${pct(a.up180, false)} / ${pct(a.up365, false)}。`);
      if (s.ep365 < S.idx.thresholds.min_episodes) bl.push(`⚠ 该状态在此之前只有 ${s.ep365} 段完整的一年后数据，统计参考价值有限。`);
      else bl.push(`天数多不等于独立样本多，${s.ep365} 段行情才是实际的样本量；周期规律在 ETF 时代可能变化。`);
    }
    if (p90) bl.push(probTilt(p90) + "概率由综合分经逻辑回归换算，只用该日已知结果的历史（回测第 12 节：2019 年起逐日样本外，90 天明显好于基准，30 天只略好）。");
    if (view) view.notes.forEach((n) => bl.push(n));
    parts.push(el("div", { class: "card", "data-nav": "要点" }, el("h2", {}, "要点"), el("ul", { class: "bul" }, bl.map((x) => el("li", {}, rich(x))))));

    // 钱包迁移提示：只有迁移期间的存档日报才有
    if (view && view.migration) parts.push(migrationCard(view.migration));

    // 短线位置（试用）：只有存档日报才有
    if (view && view.shortpos) parts.push(shortposCard(view.shortpos));

    // 实盘记录
    const fw = forwardStats(d);
    {
      const kids = [el("h2", {}, "实盘记录（前向验证）"),
        el("p", {}, "回测是事后拿历史算的，难免高估。实盘记录是把每天日报里的概率在当天原样存下来，等期限走完再用真实价格对答案，这才是真实成绩。"),
        el("h3", {}, `${S.idx.prob.horizons.slice().sort((a, b) => b - a).join(" / ")} 天上涨概率`)];
      if (!fw) {
        kids.push(el("p", {}, "该日之前还没有存档的预测。每份日报第一次生成时会把上涨概率原样存下来，到期后用真实价格打分。"));
      } else {
        const ex = fw.example;
        kids.push(el("ul", { class: "bul" },
          el("li", {}, rich(ex
            ? `**对答案**：每条预测各自跟它那天的收盘比。例：${ex.date} 收盘 ${fmtP(ex.close)}，当天记下「${ex.h} 天上涨概率 ${pct(ex.p, false)}」，要等到 ${ex.due}，看那天收盘是否高于 ${fmtP(ex.close)}`
              + (ex.closeDue != null ? `（实际 ${fmtP(ex.closeDue)}，${ex.closeDue > ex.close ? "高于，算上涨" : "没有高于，算没涨"}）` : "") + "。之后每过一天，就多一条到期的记录。"
            : "**对答案**：每条预测各自跟它那天的收盘比，期满那天收盘更高就算上涨。")),
          el("li", {}, `自 ${fw.first} 起已存 ${fw.days} 天的预测（只记每天第一次生成的日报，之后重算不覆盖）`
            + (fw.late ? `；其中 ${fw.late} 天是补跑的，不参与打分` : "") + "。统计截至所选日期。"),
          el("li", {}, rich("**怎么看表**：已记录 = 存了多少天的预测；已到期 = 其中期限已走完、能对答案的天数；结果 = 已到期的那些天里实际上涨的占比，对比当时预测概率的平均（越接近越准）；"
            + "技能分 = 和「每天都报历史基准概率」比谁更准，> 0 更准、< 0 更差；最后一列是回测时的技能分，实盘接近它说明回测可信。"))));
        const rows = fw.hs.map((x) => {
          const bt = x.bt ? sc(x.bt.bss) : "—";
          if (!x.resolved) {
            return el("tr", {}, el("td", {}, `${x.h} 天`), el("td", { class: "num" }, x.recorded), el("td", { class: "num" }, 0),
              el("td", {}, dueText(x)), el("td", { class: "num" }, "—"), el("td", { class: "num" }, bt));
          }
          const tilt = [];
          if (x.hiN) tilt.push(`偏多的 ${x.hiN} 天里上涨占比 ${pct(x.hiUp, false)}`);
          if (x.loN) tilt.push(`偏空的 ${x.loN} 天里上涨占比 ${pct(x.loUp, false)}`);
          const note = `实际上涨占比 ${pct(x.up, false)}，平均预测概率 ${pct(x.pMean, false)}` + (tilt.length ? "；" + tilt.join("，") : "");
          return el("tr", {}, el("td", {}, `${x.h} 天`), el("td", { class: "num" }, x.recorded), el("td", { class: "num" }, x.resolved),
            el("td", {}, note),
            el("td", { class: `num ${x.enough ? signCls(x.bss) : ""}` }, `${sc(x.bss)}${x.enough ? "" : `（约 ${x.eff.toFixed(1)} 段，样本不足）`}`),
            el("td", { class: "num" }, bt));
        });
        kids.push(table(["期限", "已记录（天）", "已到期（天）", "结果", "技能分（实盘）", "技能分（回测，对照）"], rows, { numCols: [1, 2, 4, 5] }));
        kids.push(el("p", { class: "hint" }, `相邻日子的预测高度重叠（今天和明天的 90 天窗口有 89 天相同），有效样本约为 已到期天数 ÷ 期限，少于 ${S.idx.forward.min_eff} 段时只作观察，不能说明好坏。`));
      }
      const dfw = ddForwardStats(d);
      if (dfw) {
        kids.push(el("h3", {}, `90 天深跌概率（自 ${dfw.first} 起存档）`));
        const rows = dfw.rows.map((x) => {
          const bt = x.bt ? sc(x.bt.bss) : "—", name = `跌超 ${pct(x.thr, false)}`;
          if (!x.resolved) {
            return el("tr", {}, el("td", {}, name), el("td", { class: "num" }, x.recorded), el("td", { class: "num" }, 0),
              el("td", {}, dueText(x)), el("td", { class: "num" }, "—"), el("td", { class: "num" }, bt));
          }
          const tilt = [];
          if (x.hiN) tilt.push(`概率高于基准的 ${x.hiN} 天里发生占比 ${pct(x.hiRate, false)}`);
          if (x.loN) tilt.push(`低于基准的 ${x.loN} 天里发生占比 ${pct(x.loRate, false)}`);
          const note = `实际发生占比 ${pct(x.rate, false)}，平均预测概率 ${pct(x.pMean, false)}` + (tilt.length ? "；" + tilt.join("，") : "");
          return el("tr", {}, el("td", {}, name), el("td", { class: "num" }, x.recorded), el("td", { class: "num" }, x.resolved),
            el("td", {}, note),
            el("td", { class: `num ${x.enough ? signCls(x.bss) : ""}` }, `${sc(x.bss)}${x.enough ? "" : `（约 ${x.eff.toFixed(1)} 段，样本不足）`}`),
            el("td", { class: "num" }, bt));
        });
        kids.push(table(["事件", "已记录（天）", "已到期（天）", "结果", "技能分（实盘）", "技能分（回测，对照）"], rows, { numCols: [1, 2, 4, 5] }));
        kids.push(el("p", { class: "hint" }, "做法同上。对答案：每条预测各自跟它那天的收盘比，之后 90 天里只要有一天收盘比那天低 20%（或 30%）以上，就算「发生」，与回测口径一致。"));
      }
      parts.push(el("div", { class: "card", "data-nav": "实盘记录" }, ...kids));
    }

    // 事后回看
    const hs = [];
    for (const h of [30, 90, 180, 365]) {
      if (d + h < S.n) hs.push([`${h} 天后`, `${fmtP(H.price[d + h])}`, pct(H.price[d + h] / close - 1, true, 1)]);
    }
    if (hs.length) {
      const rows = hs.map(([a, b, c]) => el("tr", {}, el("td", {}, a), el("td", { class: "num" }, b), el("td", { class: `num ${c.startsWith("+") ? "pos" : c.startsWith("-") ? "neg" : ""}` }, c)));
      const extra = [];
      if (fin(S.dd90[d]) && d + 90 < S.n) extra.push(`之后 90 天最大回撤 ${pct(S.dd90[d], true, 1)}。`);
      if (v30 && d + 30 < S.n) {
        const p = H.price[d + 30];
        extra.push(`30 天后价格 ${fmtP(p)}，${p >= v30.lo1 && p <= v30.hi1 ? "落在 ±1σ 区间内" : p >= v30.lo2 && p <= v30.hi2 ? "落在 ±1σ 之外、±2σ 之内" : "落在 ±2σ 之外"}。`);
      }
      parts.push(el("div", { class: "card", "data-nav": "回看" }, el("h2", {}, "事后回看（当天无法知道，仅用于复盘）"),
        table(["期限", "价格", "相对当日"], rows, { numCols: [1, 2] }),
        extra.length ? el("p", { class: "hint" }, extra.join(" ")) : null));
    }

    // 图表
    parts.push(chartCard());

    // 周期状态表
    const since = (() => {
      if (!key) return null;
      let j = d - 1;
      while (j >= S.e0 && S.state[j] === key) j--;
      if (j < S.e0) return null;
      return { since: j + 1, prev: S.state[j] };
    })();
    const th = S.idx.thresholds;
    const stRows = [...S.idx.states.map((s) => s.key), "all"].map((k) => {
      const x = st[k];
      const nm = k === "all" ? "全部日子" : stateName(k);
      return el("tr", { class: k === key ? "current" : null },
        el("td", {}, el("span", { class: "pill" }, k === "all" ? null : el("span", { class: "swatch", style: `background:${stVar(k)}` }), nm)),
        el("td", { class: "num" }, k === "all" ? "" : x.episodes),
        el("td", { class: "num" }, pct(x.up180, false)), el("td", { class: `num ${signCls(x.mean180)}` }, pct(x.mean180)),
        el("td", { class: "num" }, pct(x.up365, false)), el("td", { class: `num ${signCls(x.mean365)}` }, pct(x.mean365)),
        el("td", { class: "num" }, k === "all" ? "" : x.ep365),
        el("td", { class: "num" }, pct(x.dd_gt30, false)));
    });
    parts.push(el("div", { class: "card", "data-nav": "状态" }, el("h2", {}, "周期状态"),
      el("p", {}, `周期层 `, el("strong", {}, sc(C)), `（≥ ${th.c_cheap} 低估，≤ ${th.c_expensive} 偏贵）× 趋势层 `, el("strong", {}, sc(T)),
        `（≥ ${th.t_up} 向上，≤ ${th.t_down} 向下）。进入某一档后，要回到阈值内 ${th.band} 以上才退出，新状态连续 ${th.confirm_days} 天成立才切换。`,
        since ? `当前状态自 ${dstr(since.since)} 起已持续 ${d - since.since + 1} 天，之前是「${stateName(since.prev)}」。` : ""),
      key ? el("h3", {}, "状态如何变化") : null,
      key ? el("ul", { class: "bul" }, transitions(d).map((x) => el("li", {}, x))) : null,
      el("h3", {}, "各状态在此之前的历史表现（2015-07 起）"),
      table(["状态", "段数", "180 天后上涨占比", "180 天平均涨跌", "365 天后上涨占比", "365 天平均涨跌", "365 天段数", "90 天内跌超 30% 的占比"], stRows, { numCols: [1, 2, 3, 4, 5, 6, 7] }),
      el("p", { class: "hint" }, "段数：相隔 60 天以上算新的一段，同一段里的日子高度相关，段数才接近独立样本数。")));

    // 风险与波动
    const drRows = dr.rows.map((x, k) => el("tr", { class: k === bucket ? "current" : null },
      el("td", {}, x.label), el("td", { class: "num" }, x.days), el("td", { class: "num" }, pct(x.median)),
      el("td", { class: "num" }, pct(x.p10)), el("td", { class: "num" }, pct(x.gt20, false)), el("td", { class: "num" }, pct(x.gt30, false))));
    const vRows = vol.ranges.map((x) => el("tr", {},
      el("td", {}, `${x.days} 天`), el("td", { class: "num" }, `${fmtP(x.lo1)} ～ ${fmtP(x.hi1)}`),
      el("td", { class: "num" }, `${fmtP(x.lo2)} ～ ${fmtP(x.hi2)}`), el("td", { class: "num" }, pct(x.hit1, false)), el("td", { class: "num" }, pct(x.hit2, false))));
    const kl = view ? view.key_levels : null;
    let inside = null;
    if (kl && v30) {
      const lv = [...kl.resistances, ...kl.supports].filter((c) => c.price >= v30.lo1 && c.price <= v30.hi1).sort((a, b) => a.price - b.price);
      if (lv.length) inside = "30 天 ±1σ 区间内的关键位：" + lv.map((c) => `${fmtP(c.price)}（${c.sources[0]}）`).join("、");
    }
    parts.push(el("div", { class: "grid2", "data-nav": "回撤与波动" },
      el("div", { class: "card" }, el("h2", {}, "未来 90 天最大回撤"),
        ddText ? el("p", {}, `周期层 + 趋势层 → 逻辑回归（只用所选日期已知结果的历史）：${ddText}。`
          + `深跌风险按跌超 20% 的概率分档：≥ ${pct(S.idx.drawdown.levels[0][0], false)} 高，≥ ${pct(S.idx.drawdown.levels[1][0], false)} 中，其余低。`
          + `回测技能分：跌超 20% ${sc(S.idx.drawdown.backtest["0.2"].bss)}，跌超 30% ${sc(S.idx.drawdown.backtest["0.3"].bss)}（不显著）。`) : null,
        ddCtx.length ? el("ul", { class: "bul" }, ddCtx.map((x) => el("li", {}, rich(x)))) : null,
        el("h3", {}, "参考：按周期层分档的历史统计（不含趋势层；90 天内最大跌幅）"),
        table(["周期层分档", "天数", "最大跌幅中位数", "最差一成的日子", "跌超 20% 的占比", "跌超 30% 的占比"], drRows, { numCols: [1, 2, 3, 4, 5] }),
        el("p", { class: "hint" }, "只统计所选日期之前、已走完 90 天的日子。")),
      el("div", { class: "card" }, el("h2", {}, "波动区间"),
        el("p", { class: "hint", style: "margin:0 0 8px" }, `${vol.source}，年化 ${pct(vol.sigma, false)}；近 30 天实现波动 ${pct(vol.rv30, false)}`),
        vRows.length ? table(["期限", "±1σ 区间", "±2σ 区间", "历史落在 ±1σ 内的占比", "±2σ 内的占比"], vRows, { numCols: [1, 2, 3, 4] }) : el("p", { class: "muted" }, "缺少波动数据"),
        inside ? el("p", { class: "hint" }, inside) : null,
        el("p", { class: "hint" }, "BTC 有肥尾，±2σ 之外的大波动比正态分布更常见；DVOL 区间历史上校准良好，实现波动区间偏窄。"))));

    // 各层与子项
    const layerRows = S.idx.layers.map((l) => el("tr", {},
      el("td", {}, `${l.name} ${l.key}`), el("td", { class: `num ${signCls(H.layers[l.key][d])}` }, sc(H.layers[l.key][d])),
      el("td", { class: "num" }, pct(l.weight, false))));
    layerRows.push(el("tr", { class: "current" }, el("td", {}, "综合分"), el("td", { class: "num" }, sc(comp)), el("td", { class: "num" }, conclusionOf(comp))));
    const compByKey = S.comps;
    const layerCards = S.idx.layers.map((l) => {
      const count = { 1: 0, 0: 0, "-1": 0 };
      const rows = S.idx.components.filter((c) => c.layer === l.key && H.components[c.key]).map((c) => {
        const v = H.components[c.key][d], vc = compByKey[c.key];
        const t = vc && vc.tone !== undefined ? vc.tone : toneOf(v);
        if (t !== null && c.weight !== 0) count[Math.sign(t)] += 1;
        const zone = t === null ? el("span", { class: "muted" }, "—")
          : whyTag(c.key, { class: zoneCls(t) }, zoneMark(t), vc && vc.zone ? vc.zone : TONE_NAMES[t]);
        return el("tr", { class: c.weight === 0 ? "off" : "" },
          el("td", { title: c.rule }, c.label),
          el("td", {}, vc ? vc.text : el("span", { class: "muted" }, "—")),
          el("td", {}, zone),
          el("td", { class: `num ${signCls(v)}` }, fin(v) ? sc(v) : "缺数据"),
          el("td", { class: "num" }, c.weight === 0 ? el("span", { class: "tag", title: c.off || "回测无效，只作参考展示" }, "不计分") : c.weight));
      });
      // 周期层的文字明细已在顶部总览里，不重复
      const bullets = view && view.bullets && !(l.key === "C" && view.cycle) && view.bullets[l.key];
      return el("div", { class: "card", "data-nav": l.key === "C" ? "周期层明细" : l.name }, el("h2", {}, `${l.name}（${sc(H.layers[l.key][d])}）`),
        el("p", { class: "hint", style: "margin:0 0 8px" }, `计分子项：偏多 ${count[1]} · 中性 ${count[0]} · 偏空 ${count[-1]}`),
        bullets && bullets.length ? el("ul", { class: "bul" }, bullets.map((b) => el("li", {}, rich(b)))) : null,
        table(["子项", "当前值", "所处区间", "分数", "权重"], rows, { numCols: [3, 4] }));
    });
    parts.push(el("div", { class: "card", "data-nav": "各层得分" }, el("h2", {}, "各层得分"),
      table(["层", "得分", "权重"], layerRows, { numCols: [1, 2] }),
      view && view.track_record.length ? el("ul", { class: "bul", style: "margin-top:10px" }, view.track_record.map((x) => el("li", {}, rich(x.replace(/^- /, ""))))) : null,
      el("p", { class: "hint" }, `颜色只表示该子项自身的偏向（绿 = 偏多 / 低估，红 = 偏空 / 高估，逆向指标已换算好方向），不是买卖建议；点「所处区间」里的标签可看判定依据和回测可信度。权重版本 ${S.idx.weights_version}。综合分与未来涨跌的相关性：7 天约 0.05（无效），90 天约 0.4，365 天约 0.6——它本质上是周期定位，不是短线信号。`)));
    parts.push(el("div", { class: "grid2" }, layerCards));

    // 关键位与情景（仅存档日报）
    if (view) {
      const lvRows = [
        ...view.key_levels.resistances.map((c, i) => [`R${i + 1}`, c]),
        ...view.key_levels.supports.map((c, i) => [`S${i + 1}`, c]),
      ].map(([n, c]) => el("tr", {}, el("td", {}, n), el("td", { class: "num" }, fmtP(c.price)),
        el("td", { class: `num ${signCls(c.distance_pct)}` }, `${c.distance_pct > 0 ? "+" : ""}${c.distance_pct.toFixed(1)}%`),
        el("td", { class: "num" }, c.score), el("td", {}, c.sources.slice(0, 4).join("、"))));
      parts.push(el("div", { class: "grid2", "data-nav": "关键位" },
        el("div", { class: "card levels" }, el("h2", {}, "关键位"), table(["", "价位", "距现价", "分数", "来源"], lvRows, { numCols: [1, 2, 3] })),
        el("div", { class: "card" }, el("h2", {}, "情景"), el("ul", { class: "bul" }, view.scenarios.map((x) => el("li", {}, rich(x)))),
          view.stale.length ? el("p", { class: "hint" }, "数据滞后（已沿用最近值）：" + view.stale.map((s) => `${s.name}（${s.date.slice(5)}）`).join("、")) : null)));
      parts.push(el("div", { class: "card", "data-nav": "日报全文" }, el("details", {}, el("summary", {}, "日报全文"), renderMd(rep.markdown),
        el("details", { style: "margin-top:12px" }, el("summary", {}, "Markdown 源码"), el("pre", { class: "md" }, rep.markdown)))));
    }

    hideTerm();
    hideDetail();
    app.replaceChildren(...parts);
    annotateTerms(app);
    drawChart();
    buildNav();
  }

  // ---------- 章节导航 ----------
  // 各章节在渲染时用 data-nav 标名字，这里按页面顺序生成按钮。网址的 # 已用来存日期，所以用滚动而不是锚点。
  // 点击后锁定高亮，直到用户自己滚动：并排的卡片在同一高度，光看滚动位置分不出点的是哪一个。
  const NAV = { secs: [], lock: null, cur: null };
  const navLine = () => { // 吸顶的日期栏和导航栏占掉的高度
    const toc = $("#toc");
    return (parseFloat(getComputedStyle(toc).top) || 0) + toc.offsetHeight;
  };
  function buildNav() {
    const toc = $("#toc"), left = toc.scrollLeft;
    NAV.secs = [...$("#app").querySelectorAll("[data-nav]")];
    NAV.lock = NAV.cur = null;
    toc.replaceChildren(...NAV.secs.map((s) => el("button", { type: "button", onclick: () => jump(s) }, s.dataset.nav)));
    toc.hidden = !NAV.secs.length;
    toc.scrollLeft = left;
    markNav();
  }
  function jump(s) {
    const det = s.querySelector(":scope > details");
    if (det) det.open = true;
    NAV.lock = s;
    markNav();
    window.scrollTo(0, Math.max(0, s.getBoundingClientRect().top + window.scrollY - navLine() - 10));
    s.setAttribute("tabindex", "-1");
    s.focus({ preventScroll: true });
  }
  function markNav() {
    if (!NAV.secs.length) return;
    let cur = NAV.lock;
    if (!cur) {
      const line = navLine() + 40, doc = document.documentElement;
      let best = -Infinity;
      cur = NAV.secs[0];
      for (const s of NAV.secs) {
        const t = s.getBoundingClientRect().top;
        if (t <= line && t > best + 1) { best = t; cur = s; }
      }
      if (window.scrollY > 0 && window.scrollY + window.innerHeight >= doc.scrollHeight - 2) cur = NAV.secs[NAV.secs.length - 1];
    }
    if (cur === NAV.cur) return;
    NAV.cur = cur;
    const toc = $("#toc");
    [...toc.children].forEach((b, i) => {
      if (NAV.secs[i] !== cur) { b.removeAttribute("aria-current"); return; }
      b.setAttribute("aria-current", "true");
      // 只横向滚动导航栏本身，不带动页面
      const l = b.offsetLeft - toc.offsetLeft;
      if (l < toc.scrollLeft + 24) toc.scrollLeft = l - 24;
      else if (l + b.offsetWidth > toc.scrollLeft + toc.clientWidth - 24) toc.scrollLeft = l + b.offsetWidth - toc.clientWidth + 24;
    });
  }
  function bindNav() {
    window.addEventListener("scroll", markNav, { passive: true });
    const unlock = (e) => { if (!(e.target.closest && e.target.closest("#toc"))) NAV.lock = null; };
    ["wheel", "touchmove", "pointerdown", "keydown"].forEach((t) => window.addEventListener(t, unlock, { passive: true }));
    const top = document.querySelector(".top"), root = document.querySelector(".viz-root");
    new ResizeObserver(() => { root.style.setProperty("--top-h", `${top.offsetHeight}px`); markNav(); }).observe(top);
  }
  const stName = stateName;

  // ---------- 图表 ----------
  const RANGES = [["all", "全部"], ["4y", "4 年"], ["1y", "1 年"], ["180d", "180 天"]];
  function chartCard() {
    const seg = el("div", { class: "seg", role: "group", "aria-label": "时间范围" },
      RANGES.map(([k, label]) => el("button", { type: "button", "aria-pressed": String(S.range === k), onclick: () => { S.range = k; render(); } }, label)));
    // 点击图例：隐藏 / 显示色带上该状态的色块（只影响显示，刷新页面后恢复）
    const toggleState = (key, btn) => {
      const show = S.hiddenStates.delete(key);
      if (!show) S.hiddenStates.add(key);
      btn.setAttribute("aria-pressed", String(show));
      drawChart();
    };
    const legend = el("div", { class: "legend", role: "group", "aria-label": "显示或隐藏周期状态" },
      S.idx.states.map((s) => el("button", { type: "button", "aria-pressed": String(!S.hiddenStates.has(s.key)), onclick: (e) => toggleState(s.key, e.currentTarget) },
        el("span", { class: "swatch", style: `--c:${stVar(s.key)}` }), s.name)));
    return el("div", { class: "card", "data-nav": "走势图" },
      el("div", { class: "chart-head" }, el("h2", { style: "margin:0" }, "价格、周期状态与两层得分"), seg),
      legend,
      el("div", { class: "chart-wrap" }, sv("svg", { id: "chart", role: "img", "aria-label": "BTC 价格（对数坐标）、每日周期状态、周期层与趋势层得分" })),
      el("p", { class: "hint" }, "点击图表选择日期；← / → 逐日切换。价格为对数坐标；色带为当天的周期状态，点击图例可隐藏 / 显示对应色块。"));
  }

  function windowRange() {
    const spans = { all: Infinity, "4y": 4 * 365, "1y": 365, "180d": 180 };
    const span = spans[S.range];
    const lo0 = S.e0, hi0 = S.n - 1;
    if (!Number.isFinite(span) || span >= hi0 - lo0) return [lo0, hi0];
    let hi = Math.min(hi0, Math.max(S.sel + Math.round(span * 0.25), lo0 + span));
    let lo = Math.max(lo0, hi - span);
    return [lo, hi];
  }

  function niceLogTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo && v <= hi) out.push(v); }
    }
    if (out.length > 8) return out.filter((v) => String(v)[0] === "1");
    if (out.length < 3) {
      const step = niceStep((hi - lo) / 4), res = [];
      for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) res.push(v);
      return res;
    }
    return out;
  }
  function niceStep(x) {
    const e = 10 ** Math.floor(Math.log10(x)), f = x / e;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e;
  }
  const fmtTick = (v) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e4 ? `${v / 1e3}K` : v.toLocaleString("en-US"));

  function drawChart() {
    const svg = document.getElementById("chart");
    if (!svg) return;
    const W = Math.max(320, svg.parentNode.clientWidth);
    const H = S.hist, [i0, i1] = windowRange();
    const narrow = W < 600;
    const ml = 52, mr = narrow ? 40 : 76;
    const P = { y: 24, h: narrow ? 180 : 240 };
    const ST = { y: P.y + P.h + 8, h: 12 };
    const CC = { y: ST.y + ST.h + 22, h: 96 };
    const TT = { y: CC.y + CC.h + 22, h: 96 };
    const AX = TT.y + TT.h;
    const Ht = AX + 22;
    svg.setAttribute("viewBox", `0 0 ${W} ${Ht}`);
    svg.setAttribute("height", Ht);
    svg.replaceChildren();
    const pw = W - ml - mr;
    const x = (i) => ml + ((i - i0) / Math.max(1, i1 - i0)) * pw;
    const inv = (px) => Math.round(i0 + ((px - ml) / pw) * (i1 - i0));

    // 价格（对数）
    let lo = Infinity, hi = -Infinity;
    for (let i = i0; i <= i1; i++) { const p = H.price[i]; if (fin(p)) { lo = Math.min(lo, p); hi = Math.max(hi, p); } }
    const pad = (Math.log(hi) - Math.log(lo)) * 0.06 || 0.1;
    const llo = Math.log(lo) - pad, lhi = Math.log(hi) + pad;
    const yP = (p) => P.y + P.h - ((Math.log(p) - llo) / (lhi - llo)) * P.h;
    const g = sv("g");
    svg.append(g);
    for (const v of niceLogTicks(Math.exp(llo), Math.exp(lhi))) {
      const y = yP(v);
      g.append(sv("line", { x1: ml, x2: W - mr, y1: y, y2: y, stroke: "var(--grid)", "stroke-width": 1 }));
      g.append(sv("text", { x: ml - 6, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, fmtTick(v)));
    }
    g.append(sv("text", { x: ml + 4, y: P.y - 10, "font-size": 11, fill: "var(--text-secondary)" }, "价格（USD，对数坐标）"));
    const step = Math.max(1, Math.floor((i1 - i0) / (pw * 1.5)));
    let dpath = "";
    for (let i = i0; i <= i1; i += step) if (fin(H.price[i])) dpath += `${dpath ? "L" : "M"}${x(i).toFixed(1)},${yP(H.price[i]).toFixed(1)}`;
    if (fin(H.price[i1])) dpath += `L${x(i1).toFixed(1)},${yP(H.price[i1]).toFixed(1)}`;
    g.append(sv("path", { d: dpath, fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));

    // 状态色带
    g.append(sv("text", { x: ml - 6, y: ST.y + 10, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, "状态"));
    let runStart = i0;
    for (let i = i0 + 1; i <= i1 + 1; i++) {
      if (i <= i1 && S.state[i] === S.state[runStart]) continue;
      const k = S.state[runStart];
      if (k && !S.hiddenStates.has(k)) {
        const xa = x(runStart - 0.5 < i0 ? i0 : runStart - 0.5), xb = x(i - 0.5 > i1 ? i1 : i - 0.5);
        const wv = xb - xa, gap = wv > 4 ? 1 : 0;
        g.append(sv("rect", { x: (xa + gap).toFixed(1), y: ST.y, width: Math.max(0.8, wv - 2 * gap).toFixed(1), height: ST.h, rx: 2, fill: stVar(k) }));
      }
      runStart = i;
    }

    // 周期层、趋势层
    const th = S.idx.thresholds;
    const panel = (pp, key, title, lines) => {
      const y = (v) => pp.y + pp.h - ((Math.max(-2.2, Math.min(2.2, v)) + 2.2) / 4.4) * pp.h;
      for (const v of [-2, -1, 0, 1, 2]) {
        g.append(sv("line", { x1: ml, x2: W - mr, y1: y(v), y2: y(v), stroke: "var(--grid)", "stroke-width": 1 }));
        g.append(sv("text", { x: ml - 6, y: y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--text-secondary)" }, v > 0 ? `+${v}` : `${v}`));
      }
      for (const [v, label] of lines) {
        g.append(sv("line", { x1: ml, x2: W - mr, y1: y(v), y2: y(v), stroke: "var(--axis)", "stroke-width": 1 }));
        g.append(sv("text", { x: W - mr + 6, y: y(v) + 4, "text-anchor": "start", "font-size": 10, fill: "var(--text-secondary)" }, narrow ? (v > 0 ? `+${v}` : `${v}`) : label));
      }
      g.append(sv("text", { x: ml + 4, y: pp.y - 6, "font-size": 11, fill: "var(--text-secondary)" }, title));
      let p = "", pen = false;
      const s = H.layers[key];
      for (let i = i0; i <= i1; i += step) {
        if (!fin(s[i])) { pen = false; continue; }
        p += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(s[i]).toFixed(1)}`; pen = true;
      }
      g.append(sv("path", { d: p, fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      return y;
    };
    panel(CC, "C", "周期层 C（估值）", [[th.c_cheap, `低估 ${th.c_cheap}`], [th.c_expensive, `偏贵 ${th.c_expensive}`]]);
    panel(TT, "T", "趋势层 T", [[th.t_up, `向上 ${th.t_up}`], [th.t_down, `向下 ${th.t_down}`]]);

    // x 轴
    g.append(sv("line", { x1: ml, x2: W - mr, y1: AX, y2: AX, stroke: "var(--axis)", "stroke-width": 1 }));
    const spanDays = i1 - i0;
    const d0 = new Date(S.t0 + i0 * DAY), d1 = new Date(S.t0 + i1 * DAY);
    const ticks = [];
    if (spanDays > 730) {
      const every = spanDays > 3650 ? 2 : 1;
      for (let y = d0.getUTCFullYear() + 1; y <= d1.getUTCFullYear(); y++) if (y % every === 0) ticks.push([Date.UTC(y, 0, 1), `${y}`]);
    } else {
      const every = spanDays > 300 ? 3 : spanDays > 120 ? 1 : 1;
      for (let t = Date.UTC(d0.getUTCFullYear(), d0.getUTCMonth() + 1, 1); t <= d1.getTime(); ) {
        const dt = new Date(t);
        if (dt.getUTCMonth() % every === 0) ticks.push([t, dt.getUTCMonth() === 0 ? `${dt.getUTCFullYear()}` : `${dt.getUTCMonth() + 1} 月`]);
        t = Date.UTC(dt.getUTCFullYear(), dt.getUTCMonth() + 1, 1);
      }
    }
    for (const [t, label] of ticks) {
      const xx = x((t - S.t0) / DAY);
      g.append(sv("line", { x1: xx, x2: xx, y1: AX, y2: AX + 4, stroke: "var(--axis)" }));
      g.append(sv("text", { x: xx, y: AX + 16, "text-anchor": "middle", "font-size": 11, fill: "var(--text-secondary)" }, label));
    }

    // 所选日期
    if (S.sel >= i0 && S.sel <= i1) {
      const xs = x(S.sel);
      g.append(sv("line", { x1: xs, x2: xs, y1: P.y, y2: AX, stroke: "var(--text-primary)", "stroke-width": 1 }));
      if (fin(H.price[S.sel])) g.append(sv("circle", { cx: xs, cy: yP(H.price[S.sel]), r: 4.5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    }

    // 悬停层
    const hover = sv("g", { "pointer-events": "none" });
    const hl = sv("line", { y1: P.y, y2: AX, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
    const hd = sv("circle", { r: 4.5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" });
    hover.append(hl, hd);
    svg.append(hover);
    const hit = sv("rect", { x: ml, y: P.y, width: pw, height: AX - P.y, fill: "transparent", style: "cursor:crosshair", tabindex: 0, "aria-label": "在图上选择日期" });
    svg.append(hit);
    const tip = $("#tooltip");
    const show = (ev) => {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const i = Math.max(i0, Math.min(i1, inv(px)));
      const xx = x(i);
      hl.setAttribute("x1", xx); hl.setAttribute("x2", xx); hl.setAttribute("visibility", "visible");
      if (fin(H.price[i])) { hd.setAttribute("cx", xx); hd.setAttribute("cy", yP(H.price[i])); hd.setAttribute("visibility", "visible"); }
      const k = S.state[i];
      const row = (kEl, label, v) => el("div", { class: "row" }, el("span", { class: "k" }, kEl, label), el("span", { class: "v" }, v));
      tip.replaceChildren(
        el("div", { class: "t-date" }, dstr(i)),
        row(el("span", { class: "key", style: "background:var(--series-1)" }), "价格", fmtP(H.price[i])),
        row(k ? el("span", { class: "swatch", style: `background:${stVar(k)};width:10px;height:10px` }) : null, "状态", stateName(k)),
        row(null, "周期层 C", sc(H.layers.C[i])),
        row(null, "趋势层 T", sc(H.layers.T[i])),
        row(null, "综合分", sc(H.layers.composite[i])));
      tip.hidden = false;
      const tw = tip.offsetWidth, th2 = tip.offsetHeight;
      let left = ev.clientX + 14, top = ev.clientY + 14;
      if (left + tw > window.innerWidth - 8) left = ev.clientX - tw - 14;
      if (top + th2 > window.innerHeight - 8) top = ev.clientY - th2 - 14;
      tip.style.left = `${left}px`; tip.style.top = `${top}px`;
      return i;
    };
    hit.addEventListener("pointermove", show);
    hit.addEventListener("pointerleave", () => { tip.hidden = true; hl.setAttribute("visibility", "hidden"); hd.setAttribute("visibility", "hidden"); });
    hit.addEventListener("click", (ev) => { const i = show(ev); tip.hidden = true; select(i); });
  }

  // ---------- 交互 ----------
  function select(i) {
    i = Math.max(S.e0, Math.min(S.n - 1, i));
    if (i === S.sel && document.getElementById("chart")) return;
    S.sel = i;
    render();
  }
  function setupControls() {
    const inp = $("#date");
    inp.min = dstr(S.e0); inp.max = dstr(S.n - 1);
    const arch = $("#archived");
    arch.replaceChildren(el("option", { value: "" }, `存档日报（${S.idx.report_dates.length}）`),
      ...[...S.idx.report_dates].reverse().map((d) => el("option", { value: d }, d)));
    $("#updated").textContent = `数据截至 ${S.idx.end}（UTC）· 导出于 ${S.idx.generated_at}`;
  }
  function bindOnce() {
    bindDetail();
    bindTerms();
    $("#date").addEventListener("change", (e) => { if (e.target.value) select(didx(e.target.value)); });
    $("#prev").addEventListener("click", () => select(S.sel - 1));
    $("#next").addEventListener("click", () => select(S.sel + 1));
    $("#latest").addEventListener("click", () => select(S.n - 1));
    $("#archived").addEventListener("change", (e) => { if (e.target.value) select(didx(e.target.value)); });
    document.addEventListener("keydown", (e) => {
      if (e.target.closest && e.target.closest("input,select,textarea")) return;
      if (e.key === "ArrowLeft") { select(S.sel - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { select(S.sel + 1); e.preventDefault(); }
    });
    window.addEventListener("hashchange", () => {
      const h = location.hash.slice(1);
      if (/^\d{4}-\d{2}-\d{2}$/.test(h) && didx(h) !== S.sel) select(didx(h));
    });
    bindNav();
    let rt;
    window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(drawChart, 120); });
    // 回到页面时检查是否有新数据
    document.addEventListener("visibilitychange", async () => {
      if (document.visibilityState !== "visible") return;
      try {
        const idx = await getJSON("/data/index.json");
        if (idx.generated_at !== S.idx.generated_at) {
          const atLatest = S.sel === S.n - 1;
          await load(); setupControls();
          S.sel = atLatest ? S.n - 1 : Math.min(S.sel, S.n - 1);
          render();
        }
      } catch (_) { /* 忽略 */ }
    });
    // 主题
    const btn = $("#theme"), modes = ["auto", "light", "dark"], names = { auto: "自动", light: "浅色", dark: "深色" };
    const apply = (m) => {
      if (m === "auto") document.documentElement.removeAttribute("data-theme");
      else document.documentElement.setAttribute("data-theme", m);
      btn.textContent = `主题：${names[m]}`;
    };
    let mode = localStorage.getItem("btc-theme") || "auto";
    apply(mode);
    btn.addEventListener("click", () => {
      mode = modes[(modes.indexOf(mode) + 1) % 3];
      localStorage.setItem("btc-theme", mode);
      apply(mode);
    });
  }

  async function main() {
    try {
      await load();
    } catch (e) {
      $("#app").replaceChildren(el("p", { class: "error" }, `数据加载失败：${e.message}。请先运行 python -m btc_analyze report。`));
      return;
    }
    setupControls();
    bindOnce();
    const h = location.hash.slice(1);
    S.sel = /^\d{4}-\d{2}-\d{2}$/.test(h) ? Math.max(S.e0, Math.min(S.n - 1, didx(h))) : S.n - 1;
    render();
  }
  main();
})();
