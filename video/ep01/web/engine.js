/* 第 01 集动画引擎：帧号 → 画面（纯函数，无随机、无实时时钟）。
 * 每一帧由场景函数重新生成 SVG 与公式叠层，因此任意帧可独立渲染、并行渲染。
 * 依赖：KaTeX（vendor/katex），window.TIMELINE（gen/timeline.js），window.EXP（gen/data.js）。
 */
(function () {
  'use strict';
  const W = 1920, H = 1080;
  const COL = {
    bg: '#090A0C', bg2: '#111318', fg: '#F5F6F8', sub: '#A2A9B4', axis: '#454B56',
    grid: '#20242C', blue: '#4D8DFF', orange: '#FF8045', red: '#FF5252',
  };
  const FONT = {
    cjk: "'NotoSC', 'Noto Sans SC', 'Source Han Sans SC', sans-serif",
    latin: "'InterV', 'Inter', 'NotoSC', sans-serif",
    mono: "'JBMono', 'JetBrains Mono', 'NotoSC', monospace",   // 等宽里混入中文时用 Noto，不回退到系统字体
  };
  // 字号（1080p 基准）
  const SZ = { chapter: 72, formula: 58, formulaS: 50, body: 42, small: 34, tick: 32, sub: 44 };
  // 安全区：左右 120，顶部避开弹幕，底部 150 留给字幕
  const SAFE = { l: 120, r: W - 120, t: 96, b: H - 150 };

  // ---------------------------------------------------------------- 数学小工具
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, p) => a + (b - a) * p;
  const E = {
    lin: p => p,
    inOut: p => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2),
    out: p => 1 - Math.pow(1 - p, 3),
    in: p => p * p * p,
    sine: p => -(Math.cos(Math.PI * p) - 1) / 2,
  };
  /** 0→1 的进度：t0 开始，持续 d 秒 */
  function ramp(t, t0, d = 0.5, e = E.inOut) {
    if (d <= 0) return t >= t0 ? 1 : 0;
    return e(clamp((t - t0) / d));
  }
  /** 淡入后淡出 */
  function win(t, tin, tout = Infinity, din = 0.45, dout = 0.45) {
    return ramp(t, tin, din) * (1 - ramp(t, tout, dout));
  }
  /** 关键帧插值：keys = [[t, value], ...]，value 可为数或数组 */
  function keys(t, ks, e = E.inOut, dur = null) {
    if (t <= ks[0][0]) return ks[0][1];
    for (let i = 1; i < ks.length; i++) {
      const [t1, v1] = ks[i];
      const [t0, v0] = ks[i - 1];
      if (t < t1) {
        const d = dur == null ? t1 - t0 : Math.min(dur, t1 - t0);
        const p = e(clamp((t - t0) / d));
        return Array.isArray(v0) ? v0.map((v, j) => lerp(v, v1[j], p)) : lerp(v0, v1, p);
      }
    }
    return ks[ks.length - 1][1];
  }
  const R = x => Math.max(0, x);
  const fmt = (v, n = 2) => {
    let s = v.toFixed(n);
    if (s.indexOf('.') >= 0) s = s.replace(/0+$/, '').replace(/\.$/, '');
    if (s === '-0') s = '0';
    return s.replace('-', '−');
  };
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  // ---------------------------------------------------------------- 时间线与锚点
  const TL = window.TIMELINE;
  const SCENES = {};
  const LINES = {};
  TL.scenes.forEach(sc => { SCENES[sc.id] = sc; sc.lines.forEach(l => { LINES[l.id] = Object.assign({ scene: sc.id }, l); }); });

  function wgt(ch) {
    if (/[\u4e00-\u9fff]/.test(ch)) return 1;
    if ('，、；：'.includes(ch)) return 0.7;
    if ('。？！'.includes(ch)) return 1;
    if (/[A-Za-z0-9]/.test(ch)) return 0.45;
    return 0;
  }
  function unitsOf(s) { let u = 0; for (const c of s) u += wgt(c); return u; }

  /** 场景内的锚点函数：K(id) = 句首（场景内秒），K.e(id) = 句末，K.at(id, 短语, after) = 短语开始/结束 */
  function cuesFor(sceneId) {
    const sc = SCENES[sceneId];
    const s0 = sc.start;
    const L = id => { const l = LINES[id]; if (!l) throw new Error('未知锚点 ' + id); return l; };
    const K = id => L(id).start - s0;
    K.e = id => L(id).end - s0;
    K.at = (id, phrase, after = false) => {
      const l = L(id);
      const i = l.text.indexOf(phrase);
      if (i < 0) throw new Error(`锚点 ${id} 中找不到「${phrase}」`);
      if (l.words) { // 若有逐字对齐，优先使用
        const w = l.words[after ? i + phrase.length - 1 : i];
        if (w) return (after ? w.end : w.start) - s0;
      }
      const u0 = unitsOf(l.text.slice(0, after ? i + phrase.length : i));
      return l.start - s0 + (l.end - l.start) * u0 / unitsOf(l.text);
    };
    /** 在整段口播中按短语定位（短语必须在本段唯一） */
    K.f = (phrase, after = false) => {
      const hits = sc.lines.filter(l => l.text.includes(phrase));
      if (hits.length !== 1) throw new Error(`段 ${sceneId}：短语「${phrase}」出现 ${hits.length} 次`);
      const l = hits[0];
      if (l.text.indexOf(phrase) !== l.text.lastIndexOf(phrase)) throw new Error(`段 ${sceneId}：短语「${phrase}」在句内重复`);
      return K.at(l.id, phrase, after);
    };
    /** 包含短语的整句的开始 / 结束 */
    K.s = phrase => { const l = sc.lines.find(l => l.text.includes(phrase)); if (!l) throw new Error('找不到 ' + phrase); return l.start - s0; };
    K.se = phrase => { const l = sc.lines.find(l => l.text.includes(phrase)); if (!l) throw new Error('找不到 ' + phrase); return l.end - s0; };
    K.dur = sc.end - sc.start;
    return K;
  }

  // ---------------------------------------------------------------- 公式测量（KaTeX）
  let measurer = null;
  const texCache = new Map();
  function texHTML(tex) {
    return katex.renderToString(tex, { throwOnError: false, strict: 'ignore', output: 'html' });
  }
  /** 返回 {w, asc, h, html}，单位 px；asc = 顶部到基线的距离 */
  function measureTex(tex, size) {
    const key = size + '|' + tex;
    let m = texCache.get(key);
    if (m) return m;
    if (!measurer) {
      measurer = document.createElement('div');
      measurer.style.cssText = 'position:absolute;left:-10000px;top:0;visibility:hidden;';
      document.body.appendChild(measurer);
    }
    const html = texHTML(tex);
    const box = document.createElement('div');
    box.className = 'texbox';
    box.style.fontSize = size + 'px';
    box.innerHTML = html + '<span class="bl"></span>';
    measurer.appendChild(box);
    const r = box.getBoundingClientRect();
    const k = box.querySelector('.katex').getBoundingClientRect();
    const bl = box.querySelector('.bl').getBoundingClientRect();
    m = { w: k.width, asc: bl.top - r.top, h: r.height, html };
    measurer.removeChild(box);
    texCache.set(key, m);
    return m;
  }

  /** 文字宽度测量（SVG 文本对齐用） */
  let ctx2d = null;
  function textWidth(str, size, font = 'cjk', weight = 400) {
    if (!ctx2d) ctx2d = document.createElement('canvas').getContext('2d');
    ctx2d.font = `${weight} ${size}px ${FONT[font]}`;
    return ctx2d.measureText(str).width;
  }

  // ---------------------------------------------------------------- 帧上下文
  class Frame {
    constructor(t) {
      this.t = t;
      this.svg = [];
      this.defs = [];
      this.html = [];
      this.layers = { under: [], main: [], over: [] };
    }
    _a(o) {
      let s = '';
      for (const k in o) if (o[k] != null && o[k] !== false) s += ` ${k}="${o[k]}"`;
      return s;
    }
    raw(s) { this.svg.push(s); }
    line(x1, y1, x2, y2, o = {}) {
      if ((o.opacity ?? 1) <= 0.002) return;
      this.svg.push(`<line${this._a({ x1: x1.toFixed(2), y1: y1.toFixed(2), x2: x2.toFixed(2), y2: y2.toFixed(2),
        stroke: o.color || COL.axis, 'stroke-width': o.width || 2, 'stroke-dasharray': o.dash,
        'stroke-linecap': o.cap || 'round', opacity: o.opacity, 'clip-path': o.clip ? `url(#${o.clip})` : null })}/>`);
    }
    path(d, o = {}) {
      if ((o.opacity ?? 1) <= 0.002) return;
      this.svg.push(`<path${this._a({ d, fill: o.fill || 'none', stroke: o.color || (o.fill ? 'none' : COL.fg),
        'stroke-width': o.width || 3, 'stroke-dasharray': o.dash, 'stroke-linejoin': o.join || 'round',
        'stroke-linecap': o.cap || 'round', opacity: o.opacity, 'fill-opacity': o.fillOpacity,
        'clip-path': o.clip ? `url(#${o.clip})` : null })}/>`);
    }
    circle(cx, cy, r, o = {}) {
      if ((o.opacity ?? 1) <= 0.002 || r <= 0) return;
      this.svg.push(`<circle${this._a({ cx: cx.toFixed(2), cy: cy.toFixed(2), r: r.toFixed(2), fill: o.fill || 'none',
        stroke: o.color, 'stroke-width': o.width, opacity: o.opacity, 'stroke-dasharray': o.dash })}/>`);
    }
    rect(x, y, w, h, o = {}) {
      if ((o.opacity ?? 1) <= 0.002) return;
      this.svg.push(`<rect${this._a({ x: x.toFixed(2), y: y.toFixed(2), width: Math.max(0, w).toFixed(2), height: Math.max(0, h).toFixed(2),
        rx: o.r || 0, fill: o.fill || 'none', stroke: o.color, 'stroke-width': o.width, opacity: o.opacity,
        'stroke-dasharray': o.dash })}/>`);
    }
    /** SVG 文本。anchor: start | middle | end */
    text(str, x, y, o = {}) {
      if ((o.opacity ?? 1) <= 0.002) return;
      const size = o.size || SZ.body;
      this.svg.push(`<text${this._a({ x: x.toFixed(2), y: y.toFixed(2), fill: o.color || COL.fg, 'font-size': size,
        'font-family': FONT[o.font || 'cjk'], 'font-weight': o.weight || 400, 'text-anchor': o.anchor || 'start',
        opacity: o.opacity, 'letter-spacing': o.ls, 'dominant-baseline': o.baseline })}>${esc(str)}</text>`);
    }
    /** KaTeX 公式。(x,y) 为基线位置；anchor: l | c | r */
    tex(tex, x, y, o = {}) {
      const op = o.opacity ?? 1;
      if (op <= 0.002) return null;
      const size = o.size || SZ.formula;
      const m = measureTex(tex, size);
      const ax = o.anchor === 'c' ? 0.5 : o.anchor === 'r' ? 1 : 0;
      const left = x - m.w * ax;
      const top = y - m.asc;
      const sc = o.scale ?? 1;
      this.html.push(`<div class="tex" style="left:${left.toFixed(2)}px;top:${top.toFixed(2)}px;font-size:${size}px;` +
        `color:${o.color || COL.fg};opacity:${op.toFixed(3)};` +
        (sc !== 1 ? `transform:scale(${sc});transform-origin:${(m.w * ax).toFixed(1)}px ${m.asc.toFixed(1)}px;` : '') +
        `" data-kind="${o.kind || 'formula'}">${m.html}</div>`);
      return { x: left, y: top, w: m.w, h: m.h, asc: m.asc };
    }
    /** HTML 文字（需要与公式混排时使用） */
    note(str, x, y, o = {}) {
      const op = o.opacity ?? 1;
      if (op <= 0.002) return;
      const size = o.size || SZ.body;
      const ax = o.anchor === 'c' ? '-50%' : o.anchor === 'r' ? '-100%' : '0';
      this.html.push(`<div class="note" style="left:${x.toFixed(1)}px;top:${(y - size * 0.86).toFixed(1)}px;font-size:${size}px;` +
        `color:${o.color || COL.fg};opacity:${op.toFixed(3)};font-weight:${o.weight || 400};transform:translateX(${ax});` +
        `font-family:${FONT[o.font || 'cjk']};" data-kind="${o.kind || 'note'}">${esc(str)}</div>`);
    }
    clipRect(id, x, y, w, h) {
      this.defs.push(`<clipPath id="${id}"><rect x="${x}" y="${y}" width="${w}" height="${h}"/></clipPath>`);
    }
  }

  // ---------------------------------------------------------------- 公式行与对象匹配变换
  /** 公式行：tokens = [[key, tex, opts?], ...]；返回每个 token 的绝对位置 */
  function eqLayout(tokens, size, x, y, o = {}) {
    const gap = (o.gap ?? 0.2) * size;
    const items = tokens.map(t => {
      const [k, tex, op] = t;
      const m = measureTex(tex, size);
      return { k, tex, m, g: op && op.g != null ? op.g * size : gap, color: op && op.color, dy: (op && op.dy) || 0 };
    });
    let cx = 0;
    items.forEach((it, i) => { it.x = cx; cx += it.m.w + (i < items.length - 1 ? it.g : 0); });
    const width = cx;
    let shift = 0;
    if (o.anchorKey) {
      const a = items.find(it => it.k === o.anchorKey);
      shift = x - (a ? a.x : 0);
    } else shift = x - width * (o.anchor === 'c' ? 0.5 : o.anchor === 'r' ? 1 : 0);
    items.forEach(it => { it.x += shift; it.y = y + it.dy; });
    return { items, width, left: shift, size };
  }
  /** 画一行公式 */
  function eq(F, tokens, x, y, o = {}) {
    const size = o.size || SZ.formula;
    const L = eqLayout(tokens, size, x, y, o);
    const op = o.opacity ?? 1;
    for (const it of L.items) F.tex(it.tex, it.x, it.y, { size, color: it.color || o.color, opacity: op, kind: o.kind });
    return L;
  }
  /** 对象匹配变换：同 key 的 token 平移（若 tex 不同则原位交叉淡化），其余淡出/淡入 */
  function eqMorph(F, A, B, p, o = {}) {
    const size = o.size || SZ.formula;
    const LA = eqLayout(A.tokens, A.size || size, A.x, A.y, A);
    const LB = eqLayout(B.tokens, B.size || size, B.x, B.y, B);
    const op = o.opacity ?? 1;
    const pe = E.inOut(clamp(p));
    const mapB = new Map(LB.items.map(it => [it.k, it]));
    const mapA = new Map(LA.items.map(it => [it.k, it]));
    const sz = lerp(A.size || size, B.size || size, pe);
    for (const a of LA.items) {
      const b = mapB.get(a.k);
      if (b) {
        const x = lerp(a.x, b.x, pe), y = lerp(a.y, b.y, pe);
        const ca = a.color || A.color || COL.fg, cb = b.color || B.color || COL.fg;
        if (a.tex === b.tex) {
          F.tex(a.tex, x, y, { size: sz, color: pe < 0.5 ? ca : cb, opacity: op });
        } else {
          F.tex(a.tex, x, y, { size: sz, color: ca, opacity: op * (1 - clamp(pe * 1.6)) });
          F.tex(b.tex, x, y, { size: sz, color: cb, opacity: op * clamp(pe * 1.6 - 0.6) });
        }
      } else {
        F.tex(a.tex, a.x, a.y - 14 * pe, { size: A.size || size, color: a.color || A.color, opacity: op * (1 - clamp(p * 2.2)) });
      }
    }
    for (const b of LB.items) {
      if (!mapA.has(b.k)) {
        F.tex(b.tex, b.x, b.y + 14 * (1 - pe), { size: B.size || size, color: b.color || B.color, opacity: op * clamp(p * 2.2 - 1.2) });
      }
    }
    return LB;
  }
  /** 一串公式状态：states = [[t, eqSpec], ...]，在 t 处开始变到下一状态，变换时长 d */
  function eqSeq(F, t, states, d = 0.9, o = {}) {
    let i = -1;
    while (i + 1 < states.length && t >= states[i + 1][0]) i++;
    if (i < 0) return null;
    const dd = states[i][2] ?? d;
    if (i > 0 && t < states[i][0] + dd) {
      return eqMorph(F, states[i - 1][1], states[i][1], (t - states[i][0]) / dd, o);
    }
    const s = states[i][1];
    return eq(F, s.tokens, s.x, s.y, Object.assign({}, s, { opacity: o.opacity ?? 1 }));
  }

  // ---------------------------------------------------------------- 坐标图
  /** 横纵单位等长；cam = {ox, oy, s}；x ∈ [-2.6, 2.6]，y ∈ [-0.6, 2.8] 之外裁剪 */
  class Plot {
    constructor(id, cam, o = {}) {
      this.id = id;
      this.ox = cam.ox; this.oy = cam.oy; this.s = cam.s;
      this.xr = o.xr || [-2.6, 2.6];
      this.yr = o.yr || [-0.6, 2.8];
    }
    X(x) { return this.ox + this.s * x; }
    Y(y) { return this.oy - this.s * y; }
    box() {
      const x0 = this.X(this.xr[0]), x1 = this.X(this.xr[1]), y0 = this.Y(this.yr[1]), y1 = this.Y(this.yr[0]);
      return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    }
    defineClip(F) {
      const b = this.box();
      F.clipRect('clip-' + this.id, b.x.toFixed(1), b.y.toFixed(1), b.w.toFixed(1), b.h.toFixed(1));
    }
    axes(F, o = {}) {
      const op = o.opacity ?? 1;
      if (op <= 0.002) return;
      const [xa, xb] = this.xr, [ya, yb] = this.yr;
      const go = (o.grid ?? 1) * op;
      for (let k = Math.ceil(xa); k <= Math.floor(xb); k++) if (k) F.line(this.X(k), this.Y(ya), this.X(k), this.Y(yb), { color: COL.grid, width: 1.5, opacity: go });
      for (let k = Math.ceil(ya); k <= Math.floor(yb); k++) if (k) F.line(this.X(xa), this.Y(k), this.X(xb), this.Y(k), { color: COL.grid, width: 1.5, opacity: go });
      F.line(this.X(xa), this.Y(0), this.X(xb), this.Y(0), { color: COL.axis, width: 2.5, opacity: op });
      F.line(this.X(0), this.Y(ya), this.X(0), this.Y(yb), { color: COL.axis, width: 2.5, opacity: op });
      // 箭头
      const ah = 11;
      F.path(`M${this.X(xb) - ah},${this.Y(0) - ah * 0.6} L${this.X(xb)},${this.Y(0)} L${this.X(xb) - ah},${this.Y(0) + ah * 0.6}`, { color: COL.axis, width: 2.5, opacity: op });
      F.path(`M${this.X(0) - ah * 0.6},${this.Y(yb) + ah} L${this.X(0)},${this.Y(yb)} L${this.X(0) + ah * 0.6},${this.Y(yb) + ah}`, { color: COL.axis, width: 2.5, opacity: op });
      const lo = (o.labels ?? 1) * op;
      const ts = o.tick || SZ.tick;
      if (lo > 0) {
        for (let k = Math.ceil(xa); k <= Math.floor(xb); k++) if (k) {
          if (o.xticks && !o.xticks.includes(k)) continue;
          F.line(this.X(k), this.Y(0) - 6, this.X(k), this.Y(0) + 6, { color: COL.axis, width: 2, opacity: lo });
          F.text(k < 0 ? '−' + -k : String(k), this.X(k), this.Y(0) + ts + 12, { size: ts, font: 'mono', color: COL.sub, anchor: 'middle', opacity: lo });
        }
        for (let k = Math.ceil(ya); k <= Math.floor(yb); k++) if (k > 0) {
          F.line(this.X(0) - 6, this.Y(k), this.X(0) + 6, this.Y(k), { color: COL.axis, width: 2, opacity: lo });
          F.text(String(k), this.X(0) - 16, this.Y(k) + ts * 0.35, { size: ts, font: 'mono', color: COL.sub, anchor: 'end', opacity: lo });
        }
        if (o.names !== false) {
          F.tex(o.xname || 'x', this.X(xb) - 4, this.Y(0) - 18, { size: 42, color: COL.sub, anchor: 'r', opacity: lo, kind: 'label' });
          if (o.ynameLeft) F.tex(o.yname || 'y', this.X(0) - 16, this.Y(yb) + 30, { size: 42, color: COL.sub, anchor: 'r', opacity: lo, kind: 'label' });
          else F.tex(o.yname || 'y', this.X(0) + 18, this.Y(yb) + 30, { size: 42, color: COL.sub, opacity: lo, kind: 'label' });
        }
      }
    }
    /** 函数曲线。breaks：折点，保证尖角精确 */
    curve(F, fn, o = {}) {
      const op = o.opacity ?? 1;
      if (op <= 0.002) return;
      const x0 = o.x0 ?? this.xr[0], x1 = o.x1 ?? this.xr[1];
      if (x1 <= x0) return;
      const n = o.n || 240;
      const xs = [];
      for (let i = 0; i <= n; i++) xs.push(x0 + (x1 - x0) * i / n);
      (o.breaks || []).forEach(b => { if (b > x0 && b < x1) xs.push(b); });
      xs.sort((a, b) => a - b);
      let d = '';
      xs.forEach((x, i) => { d += (i ? 'L' : 'M') + this.X(x).toFixed(2) + ',' + this.Y(fn(x)).toFixed(2); });
      F.path(d, { color: o.color || COL.blue, width: o.width || 4, dash: o.dash, opacity: op, clip: 'clip-' + this.id });
    }
    seg(F, x1, y1, x2, y2, o = {}) {
      F.line(this.X(x1), this.Y(y1), this.X(x2), this.Y(y2), Object.assign({ clip: 'clip-' + this.id }, o));
    }
    /** 真实样本：白色实心点 */
    point(F, x, y, o = {}) {
      const r = o.r || 10;
      F.circle(this.X(x), this.Y(y), r, { fill: o.fill || COL.fg, opacity: o.opacity ?? 1 });
    }
    hollow(F, x, y, o = {}) {
      F.circle(this.X(x), this.Y(y), o.r || 13, { fill: COL.bg, color: o.color || COL.fg, width: o.width || 3.5, opacity: o.opacity ?? 1 });
    }
    samples(F, o = {}) {
      const op = o.opacity ?? 1;
      window.EXP.samples.forEach(([x, y], i) => {
        const oi = Array.isArray(op) ? op[i] : op;
        this.point(F, x, y, { opacity: oi, r: o.r });
      });
    }
  }
  /** 插值两个机位 */
  function camLerp(a, b, p) { return { ox: lerp(a.ox, b.ox, p), oy: lerp(a.oy, b.oy, p), s: lerp(a.s, b.s, p) }; }

  // 机位：HOME 为片头与片尾共用
  const CAM = {
    HOME: { ox: 960, oy: 800, s: 200 },
    RIGHT: { ox: 1335, oy: 790, s: 168 },
    LEFT7: { ox: 470, oy: 600, s: 128 },
  };

  // ---------------------------------------------------------------- 网络图元
  function node(F, x, y, r, o = {}) {
    F.circle(x, y, r, { fill: o.fill || COL.bg2, color: o.color || COL.sub, width: o.width || 3, opacity: o.opacity ?? 1 });
  }
  function arrow(F, x1, y1, x2, y2, o = {}) {
    const op = o.opacity ?? 1;
    if (op <= 0.002) return;
    const p = o.p ?? 1;
    const xe = lerp(x1, x2, p), ye = lerp(y1, y2, p);
    F.line(x1, y1, xe, ye, { color: o.color || COL.sub, width: o.width || 3, opacity: op, dash: o.dash });
    if (o.head !== false && p > 0.02) {
      const a = Math.atan2(ye - y1, xe - x1), h = o.hs || 14;
      F.path(`M${xe - h * Math.cos(a - 0.42)},${ye - h * Math.sin(a - 0.42)} L${xe},${ye} L${xe - h * Math.cos(a + 0.42)},${ye - h * Math.sin(a + 0.42)}`,
        { color: o.color || COL.sub, width: o.width || 3, opacity: op });
    }
  }

  // ---------------------------------------------------------------- 场景注册与渲染
  const REG = {};
  function scene(id, fn) { REG[id] = fn; }

  function sceneAt(t) {
    const list = TL.scenes;
    for (let i = 0; i < list.length; i++) if (t < list[i].end || i === list.length - 1) return list[i];
    return list[list.length - 1];
  }

  let stage = null, svgEl = null, htmlEl = null, subEl = null;
  const OPTS = { subs: true };
  function mount(el, opts = {}) {
    Object.assign(OPTS, opts);
    stage = el;
    stage.innerHTML = '<svg class="svg" xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080"></svg>' +
      '<div class="html"></div><div class="subs"></div>';
    svgEl = stage.querySelector('.svg');
    htmlEl = stage.querySelector('.html');
    subEl = stage.querySelector('.subs');
  }

  function drawSubs(t) {
    if (!OPTS.subs) { subEl.innerHTML = ''; return; }
    const s = TL.subs.find(s => t >= s.start && t < s.end);
    subEl.innerHTML = s ? `<div class="sub">${esc(s.text).replace(/\n/g, '<br>')}</div>` : '';
  }

  /** 旁白为合成语音时，片头 8 秒与片尾 6 秒显式标注（《人工智能生成合成内容标识办法》）。真人录音时不显示。 */
  function aiVoiceLabel(F, t) {
    if (TL.voice !== 'synthetic') return;
    const D = TL.duration;
    const o = t < 8 ? Math.min(1, (8 - t) / 0.6) : t > D - 6 ? Math.min(1, (t - (D - 6)) / 0.6) : 0;
    // 右下、字幕区上方（顶部是弹幕最密的区域）
    if (o > 0) F.text('旁白为 AI 合成语音', 1800, 900, { size: 34, color: COL.sub, anchor: 'end', opacity: o });
  }

  /** 渲染时间 t（秒）。返回当前场景 id */
  function renderTime(t) {
    const sc = sceneAt(t);
    const F = new Frame(t);
    const T = t - sc.start;
    const fn = REG[sc.id];
    if (fn) fn(F, T, cuesFor(sc.id), sc);
    aiVoiceLabel(F, t);
    svgEl.innerHTML = `<rect width="1920" height="1080" fill="${COL.bg}"/><defs>${F.defs.join('')}</defs>` + F.svg.join('');
    htmlEl.innerHTML = F.html.join('');
    drawSubs(t);
    return sc.id;
  }
  function renderFrame(i) { return renderTime(i / TL.fps); }

  /** 预热：测量所有字体与公式，确保渲染时不发生字体回退 */
  async function warmup() {
    const fams = [`400 40px ${FONT.cjk}`, `500 40px ${FONT.cjk}`, `700 40px ${FONT.cjk}`,
      `400 40px ${FONT.mono}`, `500 40px ${FONT.mono}`, `400 40px ${FONT.latin}`, `500 40px ${FONT.latin}`,
      '400 40px KaTeX_Main', 'italic 400 40px KaTeX_Math', '700 40px KaTeX_Main', '400 40px KaTeX_AMS', '400 40px KaTeX_Size1'];
    await Promise.all(fams.map(f => document.fonts.load(f, '构造示例0123abc+=')));
    // 稀疏走一遍全片，触发所有 KaTeX 字体加载
    for (let t = 0; t < TL.duration; t += 0.5) renderTime(t);
    await document.fonts.ready;
    // 字体就绪后清空测量缓存：否则会沿用回退字体的字宽
    texCache.clear();
    ctx2d = null;
    for (let t = 0; t < TL.duration; t += 0.5) renderTime(t);
    await document.fonts.ready;
    texCache.clear();
    renderTime(0);
  }

  /** 静态画面（封面）：fn(F) 绘制后写入舞台 */
  function drawStatic(fn, bg) {
    const F = new Frame(0);
    fn(F);
    svgEl.innerHTML = `<rect width="1920" height="1080" fill="${bg || COL.bg}"/><defs>${F.defs.join('')}</defs>` + F.svg.join('');
    htmlEl.innerHTML = F.html.join('');
    subEl.innerHTML = '';
  }

  window.EP = {
    Frame, drawStatic,
    W, H, COL, FONT, SZ, SAFE, CAM, E, clamp, lerp, ramp, win, keys, R, fmt, esc,
    Plot, camLerp, eq, eqLayout, eqMorph, eqSeq, node, arrow, measureTex, textWidth,
    scene, mount, renderTime, renderFrame, warmup, TL, SCENES, LINES, cuesFor, OPTS,
  };
})();
