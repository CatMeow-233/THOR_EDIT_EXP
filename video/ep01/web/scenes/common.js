/* 跨段复用的图形：三道加法与数轴、圈加号、单个线性神经元、参数平面、段落标题。
 * 颜色约定：白 = 数据与答案；蓝 = 第一个输入位置（x₁、a）；橙 = 第二个输入位置（x₂、b）；红 = 误差 e。 */
(function () {
  const { COL, E, ramp, win, lerp, clamp, fmt } = EP;
  const C = {};

  // ---------------------------------------------------------------- 段落标题（不念）
  C.chapter = function (F, T, K, sc, o = {}) {
    const op = 1 - ramp(T, o.until ?? 3.6, 0.6);   // 从段首第一帧即可见，避免空画面
    if (op <= 0) return;
    // 放在左下、字幕区上方：顶部是弹幕最密的区域
    F.text(sc.id, 120, 896, { font: 'mono', size: 40, color: COL.sub, opacity: op });
    F.text(sc.name, 196, 898, { size: 56, weight: 500, opacity: op });
  };

  // ---------------------------------------------------------------- 「先猜一下」：问句说完后留白，底边一条线倒计时
  // t0 = 问句结束，t1 = 答案句开始；卡片在答案出口前淡出
  C.guess = function (F, T, t0, t1, q, x, y) {
    const op = win(T, t0, t1 - 0.3, 0.35, 0.3);
    if (op <= 0.002) return;
    const w = Math.max(EP.textWidth(q, 42) + 72, 340), h = 140;
    F.rect(x, y, w, h, { r: 12, fill: COL.bg2, color: COL.axis, width: 2, opacity: op });
    F.text('先猜一下', x + 36, y + 50, { size: 34, color: COL.sub, opacity: op });
    F.text(q, x + 36, y + 104, { size: 42, weight: 500, opacity: op });
    const k = clamp((T - t0) / Math.max(0.1, t1 - 0.3 - t0));
    F.line(x + 36, y + h - 14, x + 36 + (w - 72) * (1 - k), y + h - 14, { color: COL.sub, width: 4, opacity: op });
  };

  // ---------------------------------------------------------------- 彩色公式小工具：在白与目标色之间过渡
  C.tint = function (F, tex, x, y, color, p, o = {}) {
    const op = o.opacity ?? 1;
    if (p < 1) F.tex(tex, x, y, Object.assign({}, o, { color: o.base || COL.fg, opacity: op * (1 - p) }));
    if (p > 0) F.tex(tex, x, y, Object.assign({}, o, { color, opacity: op * p }));
  };

  // ---------------------------------------------------------------- 三道加法（位置固定，片尾复用）
  const ROWS = [[1, 1, 2], [1, 0, 1], [1, 2, 3]];
  const ROWY = [370, 560, 750];
  const EQX = 200, EQS = 66;
  const NL = { x0: 800, unit: 210, lo: -0.3, hi: 4.4 };
  const NLX = v => NL.x0 + NL.unit * v;
  C.ROWS = ROWS; C.ROWY = ROWY; C.NLX = NLX; C.EQX = EQX;

  /** 一行算式的 token 位置（用于对齐和变换） */
  C.rowTokens = function (i, circled = false) {
    const [p, q, r] = ROWS[i];
    return [['p', String(p)], ['op', circled ? '\\oplus' : '+'], ['q', String(q)], ['eq', '='], ['r', String(r)]];
  };
  /**
   * st: { eq, first, second, line, start, shift, ring, label, op }
   * first/second：首数蓝色、次数橙色的程度；line：数轴出现；start：起点；shift：位移进度；ring：零位移闪烁的时刻
   */
  C.row = function (F, T, i, st) {
    const op = st.op ?? 1;
    if (op <= 0.002) return;
    const [p, q, r] = ROWS[i];
    const y = st.y ?? ROWY[i];
    const L = EP.eqLayout(C.rowTokens(i), EQS, EQX, y);
    const eo = (st.eq ?? 1) * op;
    for (const it of L.items) {
      if (it.k === 'p') C.tint(F, it.tex, it.x, it.y, COL.blue, st.first || 0, { size: EQS, opacity: eo });
      else if (it.k === 'q') C.tint(F, it.tex, it.x, it.y, COL.orange, st.second || 0, { size: EQS, opacity: eo });
      else F.tex(it.tex, it.x, it.y, { size: EQS, opacity: eo, color: st.dimRest ? COL.sub : COL.fg });
    }
    // 数轴
    const lo = (st.line ?? 0) * op;
    if (lo > 0.002) {
      const ly = y - 22;
      F.line(NLX(NL.lo), ly, NLX(NL.hi), ly, { color: COL.axis, width: 3, opacity: lo });
      for (let k = 0; k <= 4; k++) {
        F.line(NLX(k), ly - 9, NLX(k), ly + 9, { color: COL.axis, width: 3, opacity: lo });
        F.text(String(k), NLX(k), ly + 48, { font: 'mono', size: 34, color: COL.sub, anchor: 'middle', opacity: lo });
      }
      const so = (st.start ?? 0) * op;
      // 位移箭头（橙色，从 1 出发）
      const sh = st.shift ?? 0;
      if (q > 0 && sh > 0) {
        const x0 = NLX(p), x1 = NLX(p + q * E.inOut(sh));
        const ay = ly - 34;
        const h = 18 + 8 * q;
        const xm = (x0 + x1) / 2;
        F.path(`M${x0},${ly - 12} Q${xm},${ay - h} ${x1},${ly - 12}`, { color: COL.orange, width: 3.5, opacity: op });
        if (sh > 0.15) {
          const ang = Math.atan2((ly - 12) - (ay - h), x1 - xm);
          const hs = 14;
          F.path(`M${x1 - hs * Math.cos(ang - 0.45)},${ly - 12 - hs * Math.sin(ang - 0.45)} L${x1},${ly - 12} L${x1 - hs * Math.cos(ang + 0.45)},${ly - 12 - hs * Math.sin(ang + 0.45)}`,
            { color: COL.orange, width: 3.5, opacity: op });
        }
        const lb = (st.label ?? 0) * op;
        F.text('+' + q, xm, ay - h, { font: 'mono', size: 36, color: COL.orange, anchor: 'middle', opacity: lb });
        if (sh >= 1) F.circle(NLX(p + q), ly, 9, { fill: COL.fg, opacity: op });
      }
      // 零位移：原地闪一次的小圆圈
      if (q === 0 && st.ring != null) {
        const k = clamp((T - st.ring) / 0.9);
        if (k > 0 && k < 1) F.circle(NLX(p), ly, 14 + 26 * E.out(k), { color: COL.orange, width: 3, opacity: op * (1 - k) });
        F.text('+0', NLX(p), ly - 42, { font: 'mono', size: 36, color: COL.orange, anchor: 'middle', opacity: (st.label ?? 0) * op });
      }
      F.circle(NLX(p), ly, 10, { fill: COL.blue, opacity: so });
    }
    return L;
  };

  // ---------------------------------------------------------------- 单个线性神经元
  const NE = { x1: [470, 440], x2: [470, 700], sum: [960, 570], out: [1150, 570], r: 50 };
  C.NE = NE;
  /**
   * st: { op, edges(0..1), x1, x2 (显示值), a, b (显示文本), aCol, bCol, sum, out, yhat, dimB, swap(0..1), names }
   */
  C.neuron = function (F, T, st) {
    const op = st.op ?? 1;
    if (op <= 0.002) return;
    const ep = st.edges ?? 1;
    const r = NE.r;
    const edge = (P, col, dim) => {
      const [x0, y0] = P, [x1, y1] = NE.sum;
      const ang = Math.atan2(y1 - y0, x1 - x0);
      const sx = x0 + r * Math.cos(ang), sy = y0 + r * Math.sin(ang);
      const ex = x1 - r * Math.cos(ang), ey = y1 - r * Math.sin(ang);
      EP.arrow(F, sx, sy, lerp(sx, ex, ep), lerp(sy, ey, ep), { color: col, width: 4, opacity: op * (dim ? 0.35 : 1), dash: dim ? '8 10' : null, hs: 16 });
    };
    edge(NE.x1, COL.blue, false);
    edge(NE.x2, COL.orange, st.dimB);
    // 输入节点
    EP.node(F, NE.x1[0], NE.x1[1], r, { color: COL.blue, opacity: op });
    EP.node(F, NE.x2[0], NE.x2[1], r, { color: COL.orange, opacity: op });
    const no = (st.names ?? 1) * op;
    F.tex('x_1', NE.x1[0] - r - 22, NE.x1[1] + 14, { size: 52, color: COL.blue, anchor: 'r', opacity: no, kind: 'label' });
    F.tex('x_2', NE.x2[0] - r - 22, NE.x2[1] + 14, { size: 52, color: COL.orange, anchor: 'r', opacity: no, kind: 'label' });
    const po = (st.pos ?? 1) * no;   // “位置 1/2”在 04、05 已讲过，06 起可收起
    F.text('位置 1', NE.x1[0], NE.x1[1] - r - 20, { size: 34, color: COL.sub, anchor: 'middle', opacity: po });
    F.text('位置 2', NE.x2[0], NE.x2[1] + r + 46, { size: 34, color: COL.sub, anchor: 'middle', opacity: po });
    // 输入值（交换时数值沿弧线互换，位置与权重不动）
    if (st.x1 != null) {
      const sw = E.inOut(clamp(st.swap ?? 0));
      const v1 = String(st.x1), v2 = String(st.x2);
      const p1 = [lerp(NE.x1[0], NE.x2[0], sw) + 60 * Math.sin(Math.PI * sw), lerp(NE.x1[1], NE.x2[1], sw)];
      const p2 = [lerp(NE.x2[0], NE.x1[0], sw) - 60 * Math.sin(Math.PI * sw), lerp(NE.x2[1], NE.x1[1], sw)];
      const vo = (st.vals ?? 1) * op;
      F.text(v1, p1[0], p1[1] + 15, { font: 'mono', size: 42, weight: 500, anchor: 'middle', opacity: vo });
      F.text(v2, p2[0], p2[1] + 15, { font: 'mono', size: 42, weight: 500, anchor: 'middle', opacity: vo });
    }
    // 权重标签
    const wl = (P, txt, col, dy, o2) => {
      if (txt == null || o2 <= 0.002) return;
      const mx = lerp(P[0], NE.sum[0], 0.5), my = lerp(P[1], NE.sum[1], 0.5) + dy;
      const bw = Math.max(136, EP.measureTex(txt, 46).w + 48);
      F.rect(mx - bw / 2, my - 38, bw, 68, { r: 8, fill: COL.bg2, color: col, width: 3, opacity: o2 });
      F.tex(txt, mx, my + 15, { size: 46, color: col, anchor: 'c', opacity: o2, kind: 'label' });
    };
    wl(NE.x1, st.a, COL.blue, -30, (st.aOp ?? 1) * op);
    wl(NE.x2, st.b, COL.orange, 30, (st.bOp ?? 1) * op);
    // 权重框的强调圈
    if (st.aRing) { const mx = lerp(NE.x1[0], NE.sum[0], 0.5), my = lerp(NE.x1[1], NE.sum[1], 0.5) - 30; F.rect(mx - 118, my - 54, 236, 100, { r: 12, color: COL.blue, width: 3, opacity: st.aRing * op }); }
    if (st.bRing) { const mx = lerp(NE.x2[0], NE.sum[0], 0.5), my = lerp(NE.x2[1], NE.sum[1], 0.5) + 30; F.rect(mx - 118, my - 54, 236, 100, { r: 12, color: COL.orange, width: 3, opacity: st.bRing * op }); }
    // 汇总节点与输出
    const so = (st.sum ?? 1) * op;
    EP.node(F, NE.sum[0], NE.sum[1], r, { color: COL.fg, opacity: so });
    F.tex('\\Sigma', NE.sum[0], NE.sum[1] + 18, { size: 52, anchor: 'c', opacity: so, kind: 'label' });
    const oo = (st.out ?? 1) * op;
    EP.arrow(F, NE.sum[0] + r, NE.sum[1], NE.out[0], NE.out[1], { color: COL.fg, width: 4, opacity: oo, hs: 16 });
    if (st.yhat != null) F.tex(st.yhat, NE.out[0] + 18, NE.out[1] + 18, { size: 54, opacity: oo });
  };

  // ---------------------------------------------------------------- 参数平面（横轴 a、纵轴 b；不与输入坐标混用）
  const PCAM = { ox: 940, oy: 770, s: 232 };
  C.PCAM = PCAM;
  const PCAM_Z = { ox: 1000, oy: 790, s: 300 };   // 07/08：放大，只看 (0.6,1.2) 与 (1,1) 附近
  C.plane = function (F, o = {}) {
    const P = o.zoom ? new EP.Plot('pl', PCAM_Z, { xr: [-0.2, 2.0], yr: [-0.2, 1.8] })
      : new EP.Plot('pl', PCAM, { xr: [-0.3, 3.4], yr: [-0.3, 1.9] });
    P.zoom = !!o.zoom;
    P.defineClip(F);
    const op = o.opacity ?? 1;
    P.axes(F, { opacity: op, xname: 'a', yname: 'b', ynameLeft: true });   // b 放在轴左侧，给训练点标注让位
    F.text('参数平面：横轴 a，纵轴 b', P.X(P.xr[1]), P.Y(P.yr[0]) + 56, { size: 34, color: COL.sub, anchor: 'end', opacity: op * (o.caption ?? 1) });
    return P;
  };
  /** 直线 a + 2b = 3 */
  C.line1 = (P, F, p, o = {}) => {
    if (p <= 0) return;
    const a0 = P.xr[0], a1 = lerp(P.xr[0], P.xr[1], p);
    P.curve(F, a => (3 - a) / 2, { x0: a0, x1: a1, color: o.color || COL.fg, width: 4, opacity: o.opacity ?? 1, n: 2 });
  };
  /** 直线 a = 1 */
  C.line2 = (P, F, p, o = {}) => {
    if (p <= 0) return;
    P.seg(F, 1, P.yr[0], 1, lerp(P.yr[0], P.yr[1], p), { color: o.color || COL.fg, width: 4, opacity: o.opacity ?? 1, dash: o.dash });
  };
  C.plabel = (P, F, a, b, txt, o = {}) => {
    const dx = o.dx ?? 22, dy = o.dy ?? -22;
    F.text(txt, P.X(a) + dx, P.Y(b) + dy, { font: o.font || 'mono', size: o.size || 34, color: o.color || COL.fg, anchor: o.anchor || 'start', opacity: o.opacity ?? 1 });
  };

  /** 逐 token 控制透明度与颜色的公式行：fn(key) → {op, color} */
  C.eqParts = function (F, tokens, x, y, size, fn, o = {}) {
    const L = EP.eqLayout(tokens, size, x, y, o);
    for (const it of L.items) {
      const r = fn(it.k) || {};
      const op = (r.op ?? 1) * (o.opacity ?? 1);
      if (op > 0.002) F.tex(it.tex, it.x, it.y + (r.dy || 0), { size, color: r.color || it.color || COL.fg, opacity: op });
    }
    return L;
  };
  /** token 的中心（用于画圈） */
  C.tokCenter = (L, k) => { const it = L.items.find(i => i.k === k); return [it.x + it.m.w / 2, it.y - L.size * 0.27, it.m.w]; };

  /** 训练点 (0.6, 1.2) 的标注。放大视图用引线标到左上方空白处，避免压到 a = 1 与 a + 2b = 3 两条线 */
  C.markTrain = (P, F, op, sub, subOp = op) => {
    P.point(F, 0.6, 1.2, { r: 11, opacity: op });
    if (P.zoom) {
      const tx = P.X(0.6) - 150, ty = P.Y(1.2) - 96;
      F.line(P.X(0.6) - 6, P.Y(1.2) - 14, tx + 120, ty + 12, { color: COL.sub, width: 2, opacity: op });
      F.text('(0.6, 1.2)', tx, ty, { font: 'mono', size: 34, opacity: op });
      if (sub) F.text(sub, tx, ty - 46, { size: 34, color: COL.sub, opacity: subOp });
    } else {
      // 直线左上方的空白处，避开 b 轴刻度
      const tx = P.X(0.6) - 118, ty = P.Y(1.2) - 88;
      F.line(P.X(0.6) - 6, P.Y(1.2) - 14, P.X(0.6) - 26, ty + 10, { color: COL.sub, width: 2, opacity: op });
      F.text('(0.6, 1.2)', tx, ty, { font: 'mono', size: 34, opacity: op });
      if (sub) F.text(sub, tx, ty - 46, { size: 34, color: COL.sub, opacity: subOp });
    }
  };
  /** (1, 1) 的标注：在 a = 1 右侧、直线上方 */
  C.markSolved = (P, F, op, sub, subOp = op) => {
    P.hollow(F, 1, 1, { r: 14, opacity: op });
    if (P.zoom) {
      const tx = P.X(1) + 60, ty = P.Y(1) - 92;
      F.line(P.X(1) + 12, P.Y(1) - 14, tx - 6, ty + 10, { color: COL.sub, width: 2, opacity: op });
      F.text('(1, 1)', tx, ty, { font: 'mono', size: 34, opacity: op });
      if (sub) F.text(sub, tx, ty - 46, { size: 34, color: COL.sub, opacity: subOp });
    } else {
      F.text('(1, 1)', P.X(1) + 24, P.Y(1) - 26, { font: 'mono', size: 34, opacity: op });
      if (sub) F.text(sub, P.X(1) + 24, P.Y(1) - 72, { size: 34, color: COL.sub, opacity: subOp });
    }
  };

  EP.C = C;
})();
