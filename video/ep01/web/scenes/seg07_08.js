/* 07 回到纸上那道最不起眼的题 · 08 如果输入换成一句话 */
(function () {
  const { COL, E, ramp, win, lerp, clamp } = EP;
  const C = EP.C;
  const EQAX = 1210;   // 推导中等号的固定横坐标
  const DS = 54;

  /** 01 的三行（末态），可整体控制透明度；数轴可单独淡出 */
  function rows(F, T, o) {
    for (let i = 0; i < 3; i++) {
      C.row(F, T, i, {
        first: 1, second: 1, start: 1, shift: 1, label: 1,
        line: o.line ?? 1, op: (o.op ?? 1) * (o.rowOp ? o.rowOp[i] : 1),
        ring: i === 1 ? o.ring : null,
      });
    }
  }

  // ======================================================================== 07
  EP.scene('07', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    const tJoin = K.f('联立');
    const tBack = K.f('连动都没动') - 0.6;
    const part1 = ramp(T, 0.1, 0.8) * (1 - ramp(T, tJoin - 0.2, 0.7));
    const part3 = ramp(T, tBack, 0.8);
    const tZero = K.f('第二个输入是零');
    const lineOp = 1 - ramp(T, tZero, 0.7);
    const focus2 = ramp(T, K.f('再回到一和二'), 0.6);
    const rowOp = [lerp(1, 0.3, ramp(T, tZero, 0.6)), lerp(1, 0.45, focus2), lerp(lerp(1, 0.3, ramp(T, tZero, 0.6)), 1, focus2)];
    rows(F, T, { op: part1, line: lineOp, rowOp, ring: K.f('一加零吗') });
    // “第二个输入是零”
    const zr = win(T, tZero, K.f('输入一和零'), 0.3, 0.4) * part1;
    if (zr > 0) { const L = EP.eqLayout(C.rowTokens(1), 66, C.EQX, C.ROWY[1]); const [cx, cy] = C.tokCenter(L, 'q'); F.circle(cx, cy, 42, { color: COL.orange, width: 4, opacity: zr }); }

    // 推导（等号位置固定）
    const ax = { anchorKey: 'eq', size: DS, gap: 0.14 };
    const D1A = Object.assign({ tokens: [['a', 'a', { g: 0.04, color: COL.blue }], ['d1', '\\cdot1'], ['p', '+'], ['b', 'b', { g: 0.04, color: COL.sub }], ['d0', '\\cdot0', { color: COL.sub }], ['eq', '='], ['r', '1']], x: EQAX, y: C.ROWY[1] }, ax);
    const D1B = Object.assign({}, D1A, { tokens: D1A.tokens.concat([['imp', '\\Rightarrow'], ['res', 'a=1', { color: COL.blue }]]) });
    EP.eqSeq(F, T, [[K.f('输入一和零'), D1A], [K.f('a 就只能等于一'), D1B, 0.6]], 0.8, { opacity: part1 });
    const y2 = C.ROWY[2];
    const D2A = Object.assign({ tokens: [['a', 'a', { g: 0.04, color: COL.blue }], ['d1', '\\cdot1'], ['p', '+'], ['b', 'b', { g: 0.04, color: COL.orange }], ['d2', '\\cdot2'], ['eq', '='], ['r', '3']], x: EQAX, y: y2 }, ax);
    const D2B = Object.assign({}, D2A, { tokens: [['a', '1', { color: COL.blue }], ['p', '+'], ['b', 'b', { g: 0.04, color: COL.orange }], ['d2', '\\cdot2'], ['eq', '='], ['r', '3']] });
    const D2C = Object.assign({}, D2A, { tokens: [['b', 'b', { g: 0.04, color: COL.orange }], ['d2', '\\cdot2'], ['eq', '='], ['r2', '2']] });
    const D2D = Object.assign({}, D2A, { tokens: D2C.tokens.concat([['imp', '\\Rightarrow'], ['res', 'b=1', { color: COL.orange }]]) });
    EP.eqSeq(F, T, [[K.f('再回到一和二') + 0.3, D2A], [K.f('贡献了一'), D2B, 0.9], [K.f('还差二'), D2C, 0.9], [K.f('b 也只能等于一'), D2D, 0.6]], 0.8, { opacity: part1 });

    // 先猜一下：a 等于几
    C.guess(F, T, K.se('输入一和零'), K.s('a 就只能等于一'), 'a 等于几？', 1000, 640);

    // 参数平面：两条线交于 (1,1)；训练点仍在 (0.6,1.2)
    const po = ramp(T, tJoin, 0.9) * (1 - ramp(T, tBack - 0.2, 0.7));
    if (po > 0) {
      const P = C.plane(F, { opacity: po, zoom: true });
      C.line1(P, F, 1, { opacity: po });
      C.line2(P, F, ramp(T, tJoin + 0.4, 1.0), { opacity: po });
      F.tex('a+2b=3', 160, 430, { size: 54, opacity: po });
      F.tex('a=1', 160, 520, { size: 54, color: COL.fg, opacity: po * ramp(T, tJoin + 0.3, 0.6) });
      F.tex('\\Rightarrow\\ (a,b)=(1,1)', 160, 612, { size: 50, opacity: po * ramp(T, tJoin + 1.1, 0.6) });
      F.text('唯一交点：只对这个无偏置的线性模型成立', 160, 696, { size: 34, color: COL.sub, opacity: po * ramp(T, tJoin + 1.6, 0.6) });
      C.plabel(P, F, 1, 1.8, 'a = 1', { font: 'latin', dx: 16, dy: 38, size: 36, color: COL.sub, opacity: po * ramp(T, tJoin + 1.0, 0.6) });
      const ho = po * ramp(T, tJoin + 1.0, 0.5);
      C.markSolved(P, F, ho, '联立求解（手算）');
      // 程序：只更新了一次
      const pulse = win(T, K.f('停在零点六'), K.f('停在零点六') + 1.4, 0.2, 0.6);
      if (pulse > 0) F.circle(P.X(0.6), P.Y(1.2), 24, { color: COL.fg, width: 3, opacity: po * pulse });
      C.markTrain(P, F, po, '程序：更新一次');
      // 目标
      const tg = ramp(T, K.f('往哪里走'), 0.6) * po;
      if (tg > 0) {
        const k = ((T - K.f('往哪里走')) % 1.6) / 1.6;
        F.circle(P.X(1), P.Y(1), 26, { color: COL.fg, width: 3, opacity: tg });
        F.circle(P.X(1), P.Y(1), 26 + 22 * k, { color: COL.fg, width: 2, opacity: tg * (1 - k) * 0.7 });
        F.text('目标', P.X(1) + 28, P.Y(1) + 100, { size: 36, opacity: tg });
      }
    }

    // 回到开头三行：一加零连动都没动
    if (part3 > 0) {
      rows(F, T, { op: part3, line: 1, ring: K.f('连动都没动') + 0.4, rowOp: [0.45, 1, 0.45] });
      const zo = win(T, K.f('这个零'), K.dur, 0.3, 0.4) * part3;
      if (zo > 0) { const L = EP.eqLayout(C.rowTokens(1), 66, C.EQX, C.ROWY[1]); const [cx, cy] = C.tokCenter(L, 'q'); F.circle(cx, cy, 42, { color: COL.orange, width: 4, opacity: zo }); }
      const lo = ramp(T, K.f('其中一条线'), 0.6) * part3;
      F.text('1 ⊕ 0 时，第二路贡献为 0，只剩 a 这一条线：', 200, 884, { size: 36, color: COL.sub, opacity: lo });
      F.tex('a\\cdot1=1', 200 + EP.textWidth('1 ⊕ 0 时，第二路贡献为 0，只剩 a 这一条线：', 36) + 16, 884, { size: 50, color: COL.blue, opacity: lo });
    }
  });

  // ======================================================================== 08
  const WORDS = ['world', '（名字）', 'there', 'everyone'];
  EP.scene('08', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    // 07 的三行被擦掉
    const erase = 1 - ramp(T, K.f('数字擦掉'), 0.8);
    rows(F, T, { op: erase, rowOp: [0.45, 1, 0.45] });

    const tTable = K.f('候选答案表'), tShare = K.f('两种想法'), tRest = K.f('更多层');
    // ---- hello 与可能的后续
    const p1 = 1 - ramp(T, tTable - 0.2, 0.7);
    const ho = ramp(T, K.f('hello'), 0.6) * p1;
    F.text('hello', 620, 580, { font: 'latin', size: 84, weight: 500, anchor: 'middle', opacity: ho });
    const n1 = ramp(T, K.f('一个名字'), 0.6) * p1, n2 = ramp(T, K.f('world'), 0.6) * p1;
    EP.arrow(F, 760, 545, 1000, 460, { color: COL.sub, opacity: n1 });
    F.text('（名字）', 1030, 478, { size: 56, opacity: n1 });
    EP.arrow(F, 760, 575, 1000, 660, { color: COL.sub, opacity: n2 });
    F.text('world', 1030, 680, { font: 'latin', size: 64, opacity: n2 });
    F.text('同一个开头，后面的词可以完全不同', 620, 806, { size: 38, color: COL.sub, anchor: 'middle', opacity: ramp(T, K.f('完全不同'), 0.6) * p1 });

    // ---- 候选词表（表头由数字换成词；不画分数数值）
    const p2 = ramp(T, tTable, 0.7) * (1 - ramp(T, tShare - 0.2, 0.7));
    if (p2 > 0) {
      const col0 = 700, dc = 250, head = 420, r1 = 560, r2 = 700, cw = 200;
      F.text('候选词', col0 + dc * 1.5, head - 94, { size: 38, color: COL.sub, anchor: 'middle', opacity: p2 });
      F.text('开头', 330, head - 94, { size: 38, color: COL.sub, anchor: 'middle', opacity: p2 });
      WORDS.forEach((w, k) => F.text(w, col0 + dc * k, head, { font: /[a-z]/.test(w) ? 'latin' : 'cjk', size: 42, anchor: 'middle', opacity: p2 }));
      F.text('…', col0 + dc * 4 - 40, head, { font: 'latin', size: 42, color: COL.sub, anchor: 'middle', opacity: p2 });
      F.line(200, head + 34, col0 + dc * 4, head + 34, { color: COL.axis, width: 2.5, opacity: p2 });
      F.line(470, head - 120, 470, r2 + 60, { color: COL.axis, width: 2.5, opacity: p2 });
      const so = ramp(T, K.f('一个分数'), 0.6) * p2;
      F.text('hello', 330, r1, { font: 'latin', size: 46, anchor: 'middle', opacity: p2 });
      for (let k = 0; k < 4; k++) F.rect(col0 + dc * k - cw / 2, r1 - 60, cw, 96, { r: 8, fill: COL.bg2, color: COL.axis, width: 2, opacity: so });
      F.text('每格一个分数（尚未训练，不画数值）', 200, 850, { size: 36, color: COL.sub, opacity: so });
      const hi = ramp(T, K.f('换一个开头'), 0.6) * p2;
      F.text('hi', 330, r2, { font: 'latin', size: 46, anchor: 'middle', opacity: hi });
      for (let k = 0; k < 4; k++) F.rect(col0 + dc * k - cw / 2, r2 - 60, cw, 96, { r: 8, fill: COL.bg2, color: COL.axis, width: 2, dash: '6 8', opacity: hi });
      F.text('无记录', col0 + dc * 4 - 40, r2, { size: 34, color: COL.sub, anchor: 'middle', opacity: hi });
      const no = win(T, K.f('全用不上'), tShare, 0.4, 0.4) * p2;
      F.rect(220, r2 - 68, col0 + dc * 4 - 220 + 20, 112, { r: 10, color: COL.sub, width: 3, opacity: no });
    }

    // ---- 共享权重 → 每个候选词一个分数（示意）
    const p3 = ramp(T, tShare, 0.8) * (1 - ramp(T, tRest - 0.2, 0.7));
    if (p3 > 0) {
      const ins = [['hello', 470], ['hi', 650]];
      const box = { x: 760, y: 430, w: 320, h: 260 };
      const e1 = ramp(T, K.f('共用一部分权重'), 0.9);
      const e2 = ramp(T, K.f('候选词打分'), 0.9);
      ins.forEach(([w, y]) => {
        F.text(w, 470, y + 16, { font: 'latin', size: 50, anchor: 'end', opacity: p3 });
        EP.arrow(F, 500, y, lerp(500, box.x - 12, e1), lerp(y, 560, e1), { color: COL.sub, width: 3, opacity: p3 * Math.min(1, e1 * 3) });
      });
      F.rect(box.x, box.y, box.w, box.h, { r: 12, fill: COL.bg2, color: COL.fg, width: 3, opacity: p3 * e1 });
      F.text('共享权重', box.x + box.w / 2, box.y - 26, { size: 40, anchor: 'middle', opacity: p3 * e1 });
      // 框内：两个位置的权重（与前文同色）
      F.circle(box.x + 110, box.y + 90, 30, { color: COL.blue, width: 4, opacity: p3 * e1 });
      F.circle(box.x + 110, box.y + 175, 30, { color: COL.orange, width: 4, opacity: p3 * e1 });
      F.circle(box.x + 215, box.y + 132, 30, { color: COL.fg, width: 4, opacity: p3 * e1 });
      F.line(box.x + 140, box.y + 90, box.x + 185, box.y + 125, { color: COL.sub, width: 3, opacity: p3 * e1 });
      F.line(box.x + 140, box.y + 175, box.x + 185, box.y + 140, { color: COL.sub, width: 3, opacity: p3 * e1 });
      const outs = WORDS.concat(['…']);
      outs.forEach((w, k) => {
        const y = 380 + 90 * k;
        EP.arrow(F, box.x + box.w + 10, 560, lerp(box.x + box.w + 10, 1360, e2), lerp(560, y, e2), { color: COL.sub, width: 3, opacity: p3 * Math.min(1, e2 * 3) });
        F.rect(1375, y - 32, 74, 64, { r: 8, fill: COL.bg2, color: COL.axis, width: 2, opacity: p3 * e2 });
        F.text(w, 1474, y + 14, { font: /[a-z]/.test(w) ? 'latin' : 'cjk', size: 40, color: w === '…' ? COL.sub : COL.fg, opacity: p3 * e2 });
      });
      F.text('分数', 1412, 318, { size: 36, color: COL.sub, anchor: 'middle', opacity: p3 * e2 });
      F.text('示意：权重尚未训练，不画概率', 960, 884, { size: 36, color: COL.sub, anchor: 'middle', opacity: p3 * e2 });
    }

    // ---- 还有件事没解决：两组权重之间的距离
    const p4 = ramp(T, tRest, 0.9);
    if (p4 > 0) {
      const P = C.plane(F, { opacity: p4, zoom: true, caption: 0 });   // 平面说明 06、07 已出现；右下留给片尾 AI 标注
      C.line1(P, F, 1, { opacity: 0.35 * p4 });
      C.line2(P, F, 1, { opacity: 0.35 * p4 });
      const hand = ramp(T, K.f('亲手算出'), 0.6) * p4;
      C.markSolved(P, F, Math.max(0.6 * p4, hand), '手算', hand);
      C.markTrain(P, F, p4, '程序现在的位置', ramp(T, K.f('告诉程序'), 0.6) * p4);
      const d = ramp(T, K.f('一遍一遍'), 1.0);
      if (d > 0) {
        P.seg(F, 0.6, 1.2, lerp(0.6, 1, d), lerp(1.2, 1, d), { color: COL.fg, width: 4, dash: '3 10', opacity: p4 });
        const nx = 0.8 + 0.2 * 1 / Math.sqrt(5), ny = 1.1 + 0.2 * 2 / Math.sqrt(5);
        F.tex('\\sqrt{0.2}', P.X(nx) + 6, P.Y(ny) - 4, { size: 44, kind: 'label', anchor: 'c', opacity: ramp(T, K.f('一遍一遍') + 0.8, 0.6) * p4 });
      }
      F.text('手算：(1, 1)', 160, 430, { font: 'cjk', size: 40, opacity: hand });
      F.text('程序：(0.6, 1.2)', 160, 510, { font: 'cjk', size: 40, opacity: ramp(T, K.f('告诉程序'), 0.6) * p4 });
      F.tex('\\sqrt{0.4^2+0.2^2}=\\sqrt{0.2}', 160, 612, { size: 50, opacity: ramp(T, K.f('一遍一遍') + 0.6, 0.6) * p4 });
      const qo = ramp(T, K.f('走到那里'), 0.6) * p4;
      F.text('?', P.X(0.6), P.Y(0.8), { font: 'latin', size: 72, weight: 500, opacity: qo });
      F.text('只靠一遍遍更新，能走到这里吗？', 160, 700, { size: 34, opacity: qo });
      C.guess(F, T, K.se('走到那里') + 0.2, K.dur + 1, '能，还是不能？', 160, 750);
    }
  });
})();
