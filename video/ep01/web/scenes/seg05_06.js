/* 05 到底改哪一个权重 · 06 答对以后，交换一下 */
(function () {
  const { COL, E, ramp, win, lerp, clamp, fmt, keys } = EP;
  const C = EP.C;
  const NE = C.NE;
  const DIV = 1400, ANSX = 1600;
  const step = (T, list) => { let v = list[0][1]; for (const [t, x] of list) if (T >= t) v = x; return v; };
  const wTex = (n, v) => v == null ? n : `${n}=${fmt(v, 2).replace('−', '-')}`;

  /** 右侧：答案（监督信号），与预测用虚线隔开 */
  function answer(F, y, op, div = DIV) {
    if (op <= 0.002) return;
    F.line(div, 400, div, 790, { color: COL.axis, width: 3, dash: '10 12', opacity: op });
    F.text('答案', ANSX, 452, { size: 36, color: COL.sub, anchor: 'middle', opacity: op });
    F.tex('y=' + y, ANSX, 528, { size: 58, anchor: 'c', opacity: op });
  }
  /** 顶部公式（左对齐） */
  const FTOP = { tokens: C.formulaTokens(false, false), x: 200, y: 270, size: 54, gap: 0.16 };
  const FCEN = { tokens: C.formulaTokens(false, false), x: 960, y: 272, size: 58, anchor: 'c', gap: 0.16 };
  /** 混排一行：文字 + 公式 + 文字 */
  function mixed(F, parts, x, y, o = {}) {
    let cx = x;
    const size = o.size || 34, ts = Math.round(size * 1.18);
    for (const [kind, s, col] of parts) {
      if (kind === 't') { F.text(s, cx, y, { size, color: col || o.color || COL.sub, opacity: o.opacity }); cx += EP.textWidth(s, size); }
      else { const r = F.tex(s, cx + 4, y, { size: ts, color: col || o.color || COL.sub, opacity: o.opacity, kind: 'label' }); cx += (r ? r.w : EP.measureTex(s, ts).w) + 8; }
    }
  }

  // ======================================================================== 05
  EP.scene('05', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    EP.eqSeq(F, T, [[0, FCEN], [0.4, FTOP, 1.0]]);

    const tZero = K.f('都设成零');
    const tIn = K.f('输入一和二'), tAns = K.f('正确答案是三');
    const tA1 = K.f('变成零点一'), tBack = K.f('放回去'), tB1 = K.f('变成了零点二');
    const t10 = K.f('换成一和零'), tTwist = K.f('拧第二个权重');
    // 权重（手动试探：数值直接跳变，不做缓动）
    const aV = step(T, [[0, null], [tZero, 0], [K.f('只把 a 往上调'), 0.1], [tBack, 0]]);
    let bV = step(T, [[0, null], [tZero, 0], [K.f('再把 b 往上调'), 0.1], [t10, 0]]);
    if (T >= tTwist) bV = keys(T, [[tTwist, 0], [tTwist + 0.9, 0.6], [tTwist + 1.8, -0.4], [tTwist + 2.7, 0]], E.sine);
    const x2 = T >= t10 ? 0 : 2;
    const yv = T >= t10 + 0.6 ? 1 : 3;
    const inOp = ramp(T, tIn, 0.5);
    const yhat = aV == null ? null : aV * 1 + bV * x2;
    const showY = T >= K.f('预测是零');
    // 两次试探各自的强调
    const flashA = win(T, K.f('只把 a 往上调'), K.f('只把 a 往上调') + 0.8, 0.15, 0.5);
    const flashB = win(T, K.f('再把 b 往上调'), K.f('再把 b 往上调') + 0.8, 0.15, 0.5);
    const tMulA = K.f('跟 a 相乘'), tMulB = K.f('跟 b 相乘');
    C.neuron(F, T, {
      a: wTex('a', aV), b: wTex('b', T >= tTwist ? Math.round(bV * 100) / 100 : bV),
      x1: inOp > 0 ? 1 : null, x2: x2, vals: inOp,
      dimB: T >= tTwist,
      aRing: Math.max(flashA, win(T, K.f('第一个权重该怎么改'), K.f('提供信息') + 0.5, 0.3, 0.5)),
      bRing: flashB,
      yhat: showY && yhat != null ? '\\hat y=' + fmt(yhat, 2).replace('−', '-') : '\\hat y',
    });
    // 输入值与权重相乘的强调
    const r1 = win(T, tMulA, t10, 0.3, 0.4), r2 = win(T, tMulB, t10, 0.3, 0.4);
    F.circle(NE.x1[0], NE.x1[1], NE.r + 12, { color: COL.blue, width: 4, opacity: r1 });
    F.circle(NE.x2[0], NE.x2[1], NE.r + 12, { color: COL.orange, width: 4, opacity: r2 });
    // 输入 (1,0)：第二路贡献为零，权重仍在
    const zo = ramp(T, K.f('乘的是零'), 0.5);
    F.text('×0：这一路贡献为 0，权重 b 仍在', 560, 826, { size: 36, color: COL.orange, opacity: zo });
    // 变大还是变小？
    const q = win(T, K.f('应该变大'), tZero, 0.4, 0.4);
    [[NE.x1, -30], [NE.x2, 30]].forEach(([P, dy]) => {
      const mx = lerp(P[0], NE.sum[0], 0.5), my = lerp(P[1], NE.sum[1], 0.5) + dy;
      F.tex('\\uparrow\\downarrow?', mx + 90, my + 16, { size: 44, color: COL.sub, opacity: q, kind: 'label' });
    });
    F.text('改多少？', NE.sum[0] + 10, NE.sum[1] - 112, { size: 40, color: COL.sub, anchor: 'middle', opacity: win(T, K.f('改多少'), tZero, 0.4, 0.4) });

    // 答案与差
    answer(F, yv, ramp(T, tAns, 0.5));
    const eo = win(T, K.f('差了三'), K.f('分别试一下'), 0.4, 0.5);
    F.text('差 3', NE.out[0] + 70, NE.out[1] + 84, { size: 38, color: COL.red, anchor: 'middle', opacity: eo });

    // 试探记录
    const tTab = K.f('分别试一下');
    const tabOp = ramp(T, tTab, 0.5) * (1 - ramp(T, t10, 0.6));
    const cols = [1584, 1668, 1752];
    const rowsY = [716, 778, 840];
    F.rect(DIV + 12, 610, 1800 - DIV - 12, 306, { r: 10, fill: COL.bg2, opacity: tabOp });
    F.text('a', cols[0], 656, { font: 'mono', size: 36, color: COL.blue, anchor: 'middle', opacity: tabOp });
    F.text('b', cols[1], 656, { font: 'mono', size: 36, color: COL.orange, anchor: 'middle', opacity: tabOp });
    F.tex('\\hat y', cols[2], 660, { size: 42, anchor: 'c', opacity: tabOp, kind: 'label' });
    F.line(DIV + 24, 676, 1788, 676, { color: COL.axis, width: 2, opacity: tabOp });
    const rows = [[tTab, '起点', '0', '0', '0'], [tA1, 'a+0.1', '0.1', '0', '0.1'], [tB1, 'b+0.1', '0', '0.1', '0.2']];
    rows.forEach(([t0, lab, a, b, y], i) => {
      const o = ramp(T, t0, 0.4) * tabOp;
      F.text(lab, DIV + 26, rowsY[i], { font: 'mono', size: 32, color: COL.sub, opacity: o });
      F.text(a, cols[0], rowsY[i], { font: 'mono', size: 34, anchor: 'middle', opacity: o });
      F.text(b, cols[1], rowsY[i], { font: 'mono', size: 34, anchor: 'middle', opacity: o });
      F.text(y, cols[2], rowsY[i], { font: 'mono', size: 34, anchor: 'middle', opacity: o });
    });
    const two = win(T, K.f('两倍'), t10, 0.4, 0.5) * tabOp;
    F.rect(cols[2] - 40, rowsY[1] - 38, 80, 114, { r: 8, color: COL.fg, width: 3, opacity: two });
    F.text('×2', cols[2], rowsY[2] + 62, { font: 'mono', size: 34, color: COL.fg, anchor: 'middle', opacity: two });

    // Δŷ = x₁Δa + x₂Δb（线性模型中精确成立）
    const dOp = ramp(T, tMulA, 0.6);
    const Ld = C.eqParts(F, [['d', '\\Delta\\hat y'], ['eq', '='], ['x1', 'x_1', { g: 0.05 }], ['da', '\\Delta a'], ['p', '+'], ['x2', 'x_2', { g: 0.05 }], ['db', '\\Delta b']],
      1010, 270, 54, k => ({ op: dOp, color: /1|a/.test(k) ? COL.blue : /2|b/.test(k) && k !== 'd' ? COL.orange : COL.fg }), { gap: 0.16 });
    const inf = ramp(T, K.f('提供信息'), 0.6);
    if (inf > 0) ['x1', 'x2'].forEach(k => { const [cx, cy, w] = C.tokCenter(Ld, k); F.rect(cx - w / 2 - 10, cy - 40, w + 20, 76, { r: 6, color: k === 'x1' ? COL.blue : COL.orange, width: 3, opacity: inf }); });
    F.text('每个权重能得到多少信息，取决于它乘的输入', 1010, 350, { size: 36, color: COL.sub, opacity: inf });
    // 先猜一下：为什么是两倍
    C.guess(F, T, K.se('第一次的两倍'), K.s('跟 a 相乘'), '同样调 0.1，为什么 b 的影响是两倍？', 900, 214);
  });

  // ======================================================================== 00 片头预告（复用 06 的画面：答对 → 交换输入 → 还差 0.6）
  EP.scene('00', (F, T, K, sc) => {
    const out = 1 - ramp(T, K.dur - 0.25, 0.25);
    const tOk = K.f('答对了'), tMiss = K.f('还差零点六');
    const swapStart = K.e('00.1') + 0.25;
    const swapP = ramp(T, swapStart, 1.1);
    const swapped = T >= swapStart + 1.2;
    C.neuron(F, T, {
      op: out, a: wTex('a', 0.6), b: wTex('b', 1.2), x1: 1, x2: 2, swap: swapP, pos: 0,
      yhat: swapP > 0 && !swapped ? '\\hat y' : swapped ? '\\hat y=2.4' : '\\hat y=3',
    });
    answer(F, 3, out, 1370);
    const eTex = T >= tMiss - 0.2 ? 'e=0.6' : swapP > 0 ? null : T >= tOk - 0.2 ? 'e=0' : null;
    if (eTex) F.tex(eTex, NE.out[0] + 64, NE.out[1] + 100, { size: 50, color: eTex === 'e=0' ? COL.fg : COL.red, anchor: 'c', opacity: out });
    F.text('同一组权重，只交换两个输入', 200, 880, { size: 36, color: COL.sub, opacity: win(T, swapStart, K.dur - 0.25, 0.4, 0.25) });
  });

  // ======================================================================== 06
  EP.scene('06', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    const tPlane = K.f('回头看');
    const partA = 1 - ramp(T, tPlane - 0.2, 0.8);
    EP.eqSeq(F, T, [[0, FTOP]], 1, { opacity: 1 - ramp(T, 0.2, 0.6) });

    // ---- 规则
    const tE = K.f('带正负号的差'), tMul = K.f('两个位置的输入'), tEta = K.f('控制步子大小');
    const r1 = ramp(T, tE, 0.6) * partA;
    C.eqParts(F, [['e', 'e', { color: COL.red }], ['eq', '='], ['y', 'y'], ['m', '-'], ['yh', '\\hat y']], 200, 262, 54, () => ({ op: r1 }), { gap: 0.16 });
    const r2 = ramp(T, tMul, 0.6) * partA;
    const ruleA = [['a', 'a', { color: COL.blue }], ['ar', '\\leftarrow'], ['a2', 'a', { color: COL.blue }], ['p', '+'], ['eta', '\\eta', { g: 0.1 }], ['e', 'e', { g: 0.1, color: COL.red }], ['x', 'x_1', { color: COL.blue }]];
    const ruleB = [['a', 'b', { color: COL.orange }], ['ar', '\\leftarrow'], ['a2', 'b', { color: COL.orange }], ['p', '+'], ['eta', '\\eta', { g: 0.1 }], ['e', 'e', { g: 0.1, color: COL.red }], ['x', 'x_2', { color: COL.orange }]];
    const etaOp = ramp(T, tEta, 0.6);
    C.eqParts(F, ruleA, 200, 348, 54, k => ({ op: r2 * (k === 'eta' ? etaOp : 1) }), { gap: 0.16 });
    C.eqParts(F, ruleB, 700, 348, 54, k => ({ op: r2 * (k === 'eta' ? etaOp : 1) }), { gap: 0.16 });
    const tFifth = K.f('五分之一');
    const eo = ramp(T, tFifth, 0.6) * partA;
    F.tex('\\eta=\\tfrac15', 1150, 348, { size: 54, opacity: eo });
    F.tex('=\\dfrac{1}{1^2+2^2}', 1150 + EP.measureTex('\\eta=\\tfrac15', 54).w + 14, 348, { size: 50, color: COL.sub, opacity: ramp(T, tFifth + 0.6, 0.6) * partA });
    // 底部说明位每次只放一条：梯度下降 → η 的适用范围 → 交换输入
    const tE3 = K.f('一和二，差了三');
    const gn = win(T, tEta + 0.8, tE3, 0.6, 0.4) * partA;
    mixed(F, [['t', '即单样本损失 '], ['m', 'L=\\tfrac12(\\hat y-y)^2'], ['t', ' 的梯度下降　·　a、b 用同一次预测同步更新']], 200, 880, { size: 34, opacity: gn });
    F.text('η = 1/5 只为输入 (1, 2) 特选，换一道题不保证一步到位', 200, 880, { size: 36, color: COL.sub, opacity: win(T, tE3 + 0.3, K.f('交换一下'), 0.6, 0.4) * partA });

    // ---- 神经元与数值
    const tA = K.f('增加五分之三'), tB = K.f('增加五分之六');
    const tApply = K.se('增加五分之六') + 0.2;
    const tSub = K.f('刚好是三'), tOk = K.f('答对了');
    const tSwap = K.f('交换一下');
    const t24 = K.f('等于二点四'), t06 = K.f('还差零点六');
    const updated = T >= tApply;
    const aV = updated ? 0.6 : 0, bV = updated ? 1.2 : 0;
    const swapP = ramp(T, tSwap + 0.2, 1.2);
    const swapped = T >= tSwap + 1.4;
    let yhatTex = '\\hat y=0';
    if (T >= tSub) yhatTex = '\\hat y=3';
    if (T >= tSwap) yhatTex = '\\hat y';
    if (T >= t24) yhatTex = '\\hat y=2.4';
    const flashW = win(T, tApply, tApply + 1.0, 0.15, 0.6);
    C.neuron(F, T, {
      op: partA, a: wTex('a', aV), b: wTex('b', bV), x1: 1, x2: 2, swap: swapP, pos: 0,
      yhat: T >= tE3 ? yhatTex : '\\hat y', aRing: flashW, bRing: flashW,
    });
    const DIV6 = 1370;   // 06 的计算栏需要更宽
    answer(F, 3, partA, DIV6);
    // 误差 e
    let eTex = null, eCol = COL.red;
    if (T >= tE3) eTex = 'e=3';
    if (T >= tOk) { eTex = 'e=0'; eCol = COL.fg; }
    if (T >= tSwap) eTex = null;
    if (T >= t06) { eTex = 'e=0.6'; eCol = COL.red; }
    const ep = win(T, K.f('还是错的'), K.f('还是错的') + 1.2, 0.2, 0.5);
    if (eTex) F.tex(eTex, NE.out[0] + 64, NE.out[1] + 100, { size: 50, color: eCol, anchor: 'c', opacity: partA, scale: 1 + 0.12 * ep });
    // 计算过程
    const cx = DIV6 + 8;
    const c1 = win(T, tA, K.f('跟着变了'), 0.5, 0.5) * partA, c2 = win(T, tB, K.f('跟着变了'), 0.5, 0.5) * partA;
    F.rect(DIV6 + 8, 600, 1800 - DIV6 - 8, 290, { r: 10, fill: COL.bg2, opacity: Math.max(c1, c2, win(T, K.f('代回去'), tPlane, 0.5, 0.4) * partA) });
    F.tex('\\Delta a=\\tfrac15{\\cdot}3{\\cdot}1=0.6', cx + 6, 656, { size: 50, color: COL.blue, opacity: c1 });
    F.tex('\\Delta b=\\tfrac15{\\cdot}3{\\cdot}2=1.2', cx + 6, 732, { size: 50, color: COL.orange, opacity: c2 });
    F.text('同一次预测，同步更新', cx + 6, 790, { size: 34, color: COL.sub, opacity: win(T, tApply, K.f('跟着变了'), 0.4, 0.5) * partA });
    const c3 = win(T, K.f('代回去'), tSwap, 0.5, 0.4) * partA;
    F.tex('0.6{\\cdot}1+1.2{\\cdot}2=3', cx + 6, 852, { size: 50, opacity: c3 });
    const c4 = win(T, t24 - 0.6, tPlane, 0.5, 0.4) * partA;
    F.tex('0.6{\\cdot}2+1.2{\\cdot}1=2.4', cx + 6, 852, { size: 50, opacity: c4 });
    F.text('交换输入：位置与权重不变，不做第二次更新', 200, 880, { size: 36, color: COL.sub, opacity: win(T, tSwap + 0.6, tPlane, 0.6, 0.4) });
    // 那张表做不到的事
    const tb = win(T, K.f('表做不到'), tPlane, 0.5, 0.4);
    mixed(F, [['t', '查表：'], ['m', '2\\oplus1'], ['t', ' 无记录']], cx + 6, 656, { size: 36, opacity: tb });
    F.text('共享权重：照样给出预测', cx + 6, 732, { size: 34, color: COL.fg, opacity: tb });

    // ---- 参数平面：a + 2b = 3
    const po = ramp(T, tPlane, 0.9);
    if (po > 0) {
      const P = C.plane(F, { opacity: po });
      const tLine = K.f('等于三');
      C.line1(P, F, ramp(T, tLine, 1.2));
      F.tex('1\\oplus2\\;\\to\\;3', 160, 430, { size: 50, opacity: ramp(T, tPlane + 0.3, 0.6) });
      F.tex('a\\cdot1+b\\cdot2=3', 160, 520, { size: 50, opacity: ramp(T, tLine - 0.4, 0.6) });
      F.tex('a+2b=3', 160, 610, { size: 54, opacity: ramp(T, tLine + 0.4, 0.6) });
      const m1 = ramp(T, K.f('零点六和一点二可以'), 0.4), m2 = ramp(T, K.f('一和一也可以'), 0.4), m3 = ramp(T, K.f('三和零都可以'), 0.4);
      C.markTrain(P, F, m1, '一次更新后');
      C.markSolved(P, F, m2);
      P.hollow(F, 3, 0, { opacity: m3 });
      C.plabel(P, F, 3, 0, '(3, 0)', { anchor: 'end', dx: -26, dy: 48, opacity: m3 });
      // 不唯一：沿直线滑动的候选
      const tU = K.f('唯一的一组');
      const u = ramp(T, tU, 0.5) * (1 - ramp(T, K.dur - 0.6, 0.5));
      if (u > 0) {
        const s = 1.6 + 1.5 * Math.sin((T - tU) * 1.5);
        P.hollow(F, s, (3 - s) / 2, { r: 11, color: COL.sub, width: 3, opacity: u });
        F.text('满足这一道题的 (a, b) 有无数组', 160, 704, { size: 38, color: COL.sub, opacity: u });
      }
    }
  });
})();
