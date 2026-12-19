/* 03 先试一次最直观的办法 · 04 把每道题都要用的东西留下来 */
(function () {
  const { COL, E, ramp, win, lerp, clamp, fmt } = EP;
  const C = EP.C;

  // ======================================================================== 03 计数表
  const TB = { lab: 300, col0: 640, dc: 190, head: 410, rows: [540, 680], cw: 150, ch: 100 };
  const CX = k => TB.col0 + TB.dc * k;
  C.TB = TB; C.CX = CX;

  /** 行标签：1⊕2 / 2⊕1，位置颜色固定（位置 1 蓝、位置 2 橙） */
  function pairLabel(F, a, b, y, op, size = 58) {
    return C.eqParts(F, [['p', String(a)], ['op', '\\oplus'], ['q', String(b)]], TB.lab, y, size,
      k => ({ op, color: k === 'p' ? COL.blue : k === 'q' ? COL.orange : COL.fg }), { anchor: 'c', gap: 0.22 });
  }
  C.pairLabel = pairLabel;

  EP.scene('03', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    const tEnd = K.dur;
    // 候选答案表头
    const hl = ramp(T, K.f('把可能的答案都排开'), 0.6);
    F.text('候选答案', CX(2), TB.head - 96, { size: 38, color: COL.sub, anchor: 'middle', opacity: hl });
    F.text('输入对', TB.lab, TB.head - 96, { size: 38, color: COL.sub, anchor: 'middle', opacity: hl });
    const colT = [K.f('零、'), K.f('、一'), K.f('、二'), K.f('、三'), K.f('、四')];
    const tPick = K.f('应该选三');
    for (let k = 0; k < 5; k++) {
      const o = ramp(T, colT[k], 0.35);
      const pick = k === 3 ? win(T, tPick, K.s('下一次又碰到'), 0.3, 0.5) : 0;
      F.text(String(k), CX(k), TB.head, { font: 'mono', size: 46, weight: 500, anchor: 'middle', opacity: o });
      if (pick > 0) F.rect(CX(k) - 42, TB.head - 52, 84, 72, { r: 6, color: COL.fg, width: 3, opacity: pick });
    }
    F.text('…', CX(5) - 20, TB.head, { font: 'latin', size: 46, anchor: 'middle', color: COL.sub, opacity: ramp(T, K.f('一直排下去'), 0.4) });
    F.line(TB.lab - 120, TB.head + 34, CX(5) + 10, TB.head + 34, { color: COL.axis, width: 2.5, opacity: hl });
    F.line(TB.lab + 130, TB.head - 130, TB.lab + 130, TB.rows[1] + 60, { color: COL.axis, width: 2.5, opacity: hl });

    // 第一行：1⊕2
    const r1 = ramp(T, K.f('看见一和二'), 0.5);
    pairLabel(F, 1, 2, TB.rows[0], r1);
    const cells = ramp(T, K.f('一个分数'), 0.6);
    // 计数：命中一次 +1；做一万遍 → 10000
    const tHit1 = K.f('调高一点'), tHit2 = K.f('更容易被选中'), tMany = K.f('一万遍');
    let n3 = 0;
    if (T >= tHit1) n3 = 1;
    if (T >= tHit2) n3 = 2;
    const pm = clamp((T - tMany) / 1.6);
    if (pm > 0) n3 = Math.round(2 + 9998 * E.in(pm));
    for (let k = 0; k < 5; k++) {
      const x = CX(k), y = TB.rows[0];
      F.rect(x - TB.cw / 2, y - 62, TB.cw, TB.ch, { r: 8, fill: COL.bg2, color: COL.axis, width: 2, opacity: cells });
      const v = k === 3 ? n3 : 0;
      F.text(String(v), x, y + 2, { font: 'mono', size: v >= 10000 ? 36 : 44, anchor: 'middle', color: v ? COL.fg : COL.sub, opacity: cells });
    }
    // 命中闪烁（白框）
    [tHit1, tHit2].forEach(th => {
      const f = win(T, th, th + 0.6, 0.15, 0.6);
      if (f > 0) F.rect(CX(3) - TB.cw / 2, TB.rows[0] - 62, TB.cw, TB.ch, { r: 6, color: COL.fg, width: 3, opacity: f });
    });
    F.text('+1', CX(3) + 92, TB.rows[0] - 42, { font: 'mono', size: 36, color: COL.fg, opacity: win(T, tHit1, tHit1 + 1.0, 0.2, 0.4) + win(T, tHit2, tHit2 + 1.0, 0.2, 0.4) });
    const stay = win(T, K.f('留在上一行'), tMany - 0.1, 0.3, 0.4) + win(T, tMany, tEnd, 0.3, 0.4) * 0.8;
    if (stay > 0) F.rect(CX(3) - TB.cw / 2 - 6, TB.rows[0] - 68, TB.cw + 12, TB.ch + 12, { r: 10, color: COL.fg, width: 3, opacity: Math.min(1, stay) });

    // 第二行：2⊕1，无记录
    const tSwap = K.f('换成二和一');
    const r2 = ramp(T, tSwap, 0.6);
    pairLabel(F, 2, 1, TB.rows[1], r2);
    for (let k = 0; k < 5; k++) {
      const x = CX(k), y = TB.rows[1];
      F.rect(x - TB.cw / 2, y - 62, TB.cw, TB.ch, { r: 8, fill: COL.bg2, color: COL.axis, width: 2, dash: '6 8', opacity: r2 });
      F.text('–', x, y + 2, { font: 'mono', size: 44, anchor: 'middle', color: COL.axis, opacity: r2 });
    }
    const none = ramp(T, tSwap + 0.4, 0.5);
    const noneHi = win(T, K.f('一次都没有'), tEnd, 0.3, 0.5);
    F.text('无记录', CX(5) + 10, TB.rows[1] + 2, { size: 36, color: noneHi > 0 ? COL.fg : COL.sub, opacity: none });
    // “另一行”
    const other = win(T, K.f('对应的是另一行'), K.f('留在上一行'), 0.3, 0.4) + win(T, K.f('什么变化'), tEnd, 0.3, 0.4);
    if (other > 0) F.rect(TB.lab - 110, TB.rows[1] - 70, CX(4) + TB.cw / 2 + 20 - (TB.lab - 110), TB.ch + 16, { r: 10, color: COL.sub, width: 3, opacity: Math.min(1, other) });
    // 计数，不是概率；示例设定
    // 同一位置每次只留一条说明：先说明格中数字，换行之后改为示例设定
    F.text('格中数字：命中次数（计数，不是概率）', TB.lab - 110, 860, { size: 36, color: COL.sub, opacity: win(T, K.f('一个分数') + 0.6, tSwap, 0.6, 0.5) });
    F.text('示例设定：每对输入单独占一行，行与行之间不共享', TB.lab - 110, 860, { size: 36, color: COL.sub, opacity: ramp(T, tSwap + 0.8, 0.6) });

    // 先猜一下：二加一那行会变吗
    C.guess(F, T, K.se('一万遍'), K.s('一次都没有'), '二加一那一行，会变吗？', 1180, 748);

    // 两道题共用点什么？
    const sh = ramp(T, K.f('共用点什么'), 0.7);
    if (sh > 0) {
      const x = TB.lab - 118, y0 = TB.rows[0] - 40, y1 = TB.rows[1] - 10;
      F.path(`M${x + 24},${y0} Q${x},${y0} ${x},${y0 + 24} L${x},${y1 - 24} Q${x},${y1} ${x + 24},${y1}`, { color: COL.fg, width: 4, opacity: sh });
      F.text('?', x - 44, (y0 + y1) / 2 + 18, { font: 'latin', size: 56, weight: 500, opacity: sh });
    }
  });

  // ======================================================================== 04 单个线性神经元
  const FY = 600, FS = 72;
  const formulaTokens = (blankA, blankB) => [
    ['yh', '\\hat y'], ['eq', '='],
    ['a', blankA ? '\\boxed{\\,?\\,}' : 'a', { g: 0.06, color: COL.blue }], ['x1', 'x_1', { color: COL.blue }],
    ['plus', '+'],
    ['b', blankB ? '\\boxed{\\,?\\,}' : 'b', { g: 0.06, color: COL.orange }], ['x2', 'x_2', { color: COL.orange }],
  ];
  C.formulaTokens = formulaTokens;

  EP.scene('04', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    const tDraw = K.f('画出来');
    const partA = 1 - ramp(T, tDraw, 0.8);
    // 数轴：从哪里出发，移动多少
    const nl = ramp(T, 0.3, 0.8) * partA;
    C.row(F, T, 2, { y: 360, first: 1, second: 1, line: 1, start: 1, shift: 1, label: 1, op: nl });
    const ly = 360 - 22;
    F.text('出发点', C.NLX(1), ly + 96, { size: 36, color: COL.blue, anchor: 'middle', opacity: ramp(T, K.f('从哪里出发'), 0.5) * partA });
    F.text('移动量', C.NLX(3) + 40, ly - 40, { size: 36, color: COL.orange, anchor: 'start', opacity: ramp(T, K.f('移动多少'), 0.5) * partA });
    // 每个位置各放一个数
    const L0 = EP.eqLayout(C.rowTokens(2), 66, C.EQX, 360);
    const pos = ramp(T, K.f('各放一个数'), 0.5) * partA;
    F.text('位置 1', L0.items[0].x + L0.items[0].m.w / 2, 360 + 60, { size: 34, color: COL.blue, anchor: 'middle', opacity: pos });
    F.text('位置 2', L0.items[2].x + L0.items[2].m.w / 2, 360 + 60, { size: 34, color: COL.orange, anchor: 'middle', opacity: pos });

    // 公式逐项搭建
    const tA = K.f('叫它 a'), tB = K.f('叫它 b'), tSum = K.f('加起来');
    const tBlank = K.f('留空');
    const blank = T >= tBlank;
    const up = ramp(T, tDraw, 1.0);
    const fy = lerp(FY, 272, up), fs = lerp(FS, 58, up);
    const opA = ramp(T, K.s('第一个位置上的输入'), 0.6), opB = ramp(T, K.s('第二个位置上的输入'), 0.6);
    const FA = { tokens: formulaTokens(false, false), x: 960, y: FY, size: FS, anchor: 'c', gap: 0.16 };
    const FB = { tokens: formulaTokens(true, true), x: 960, y: FY, size: FS, anchor: 'c', gap: 0.16 };
    const FT = { tokens: formulaTokens(false, false), x: 960, y: 272, size: 58, anchor: 'c', gap: 0.16 };
    let Lf;
    if (T < tBlank) {
      Lf = C.eqParts(F, FA.tokens, 960, FY, FS, k => {
        if (k === 'a' || k === 'x1') return { op: opA };
        if (k === 'b' || k === 'x2') return { op: opB };
        return { op: ramp(T, tSum, 0.6) };
      }, { anchor: 'c', gap: 0.16 });
    } else {
      Lf = EP.eqSeq(F, T, [[tBlank, FA], [tBlank + 0.01, FB, 0.7], [tDraw, FT, 1.0]]);
    }
    // a、b 的名字出现时轻微强调
    [[tA, 'a', COL.blue], [tB, 'b', COL.orange]].forEach(([t0, k, col]) => {
      const f = win(T, t0, t0 + 0.9, 0.2, 0.5);
      if (f > 0) { const [cx, cy] = C.tokCenter(Lf, k); F.circle(cx, cy, 40, { color: col, width: 3, opacity: f }); }
    });
    // 加号写回来了（用方框，避免与圈加号混淆）
    const pr = win(T, K.f('加号写回来'), K.s('更准确地说'), 0.4, 0.6);
    if (pr > 0) { const [cx, cy] = C.tokCenter(Lf, 'plus'); F.rect(cx - 34, cy - 40, 68, 80, { r: 6, color: COL.fg, width: 3, opacity: pr }); }
    // 规则族说明
    const fam = ramp(T, K.f('规定了一类'), 0.6) * partA;
    F.text('我规定的：只允许乘法和加法，这是一类规则', 960, 700, { size: 34, color: COL.sub, anchor: 'middle', opacity: fam });
    // 三个例子
    const exs = [
      [K.f('放大两倍'), 'a=2,\\ b=1:', '\\hat y = 2x_1 + x_2'],
      [K.f('忽略第二个输入'), 'a=1,\\ b=0:', '\\hat y = x_1'],
      [K.f('反过来减掉'), 'a=1,\\ b=-1:', '\\hat y = x_1 - x_2'],
    ];
    const exOut = K.f('取决于') + 0.8;
    exs.forEach(([t0, pa, ex], i) => {
      const o = win(T, t0, exOut, 0.5, 0.6) * partA;
      const y = 774 + 64 * i;
      F.tex(pa, 900, y, { size: 50, color: COL.sub, anchor: 'r', opacity: o });
      F.tex(ex, 940, y, { size: 50, opacity: o });
    });
    // 取决于 a 和 b
    const dep = win(T, K.f('取决于'), tBlank, 0.3, 0.3);
    if (dep > 0) {
      const [ax, ay] = C.tokCenter(Lf, 'a'), [bx, by] = C.tokCenter(Lf, 'b');
      F.circle(ax, ay, 40, { color: COL.blue, width: 3, opacity: dep });
      F.circle(bx, by, 40, { color: COL.orange, width: 3, opacity: dep });
    }
    void up; void fy; void fs;

    // 画成神经元
    const nIn = ramp(T, K.f('左边是两个输入'), 0.6);
    const nEdge = ramp(T, K.f('可以调整的权重'), 0.9);
    const nSum = ramp(T, K.f('把结果汇总'), 0.6);
    const nOut = ramp(T, K.f('给出一个预测'), 0.6);
    C.neuron(F, T, {
      op: nIn, edges: nEdge, a: 'a', b: 'b', aOp: nEdge, bOp: nEdge, sum: nSum, out: nOut,
      yhat: nOut > 0 ? '\\hat y' : null,
    });
    const cap = ramp(T, K.f('最简单的线性神经元'), 0.7);
    F.text('单个线性神经元（线性回归形式）', 960, 846, { size: 42, anchor: 'middle', opacity: cap });
    F.text('偏置固定为 0　·　输出不加激活　·　没有隐藏层', 960, 902, { size: 34, color: COL.sub, anchor: 'middle', opacity: ramp(T, K.f('最简单的线性神经元') + 0.5, 0.7) });
  });
})();
