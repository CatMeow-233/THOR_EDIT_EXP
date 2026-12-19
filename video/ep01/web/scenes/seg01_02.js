/* 01 先把感知机放到一边 · 02 这个加号是谁算的 */
(function () {
  const { COL, E, ramp, win, lerp, clamp } = EP;
  const C = EP.C;

  // ======================================================================== 01
  EP.scene('01', (F, T, K, sc) => {
    // 片名：左上角短暂排版，同时注明段落
    const tt = 1 - ramp(T, K.s('现在只给我们一个问题') - 0.3, 0.7);   // 第一帧即显示片名
    // 片名放在弹幕密集区（顶部约 200 px）以下
    const TY = 330;
    F.text('如何尝试构造一个神经网络', 120, TY, { size: 72, weight: 500, ls: '0.02em', opacity: tt });
    F.text('01　先把感知机放到一边', 122, TY + 70, { size: 40, color: COL.sub, opacity: tt });
    const bo = Math.min(tt, 1 - ramp(T, K.s('我想先拿加法'), 0.6));
    const bx = 120 + EP.textWidth('如何尝试构造一个神经网络', 72) * 1.02 + 44;
    F.rect(bx, TY - 50, 176, 60, { r: 6, fill: COL.bg2, color: COL.axis, width: 2, opacity: bo });
    F.text('构造示例', bx + 88, TY - 8, { size: 34, color: COL.sub, anchor: 'middle', opacity: bo });

    // 感知机、生物神经系统：放到一边
    const tAside = K.f('神经系统', true) + 0.2;
    const mv = ramp(T, tAside, 1.1);
    const w1 = win(T, K.f('感知机'), tAside + 0.6, 0.5, 0.6);
    const w2 = win(T, K.f('模仿生物'), tAside + 0.6, 0.5, 0.6);
    F.text('感知机', lerp(960, 300, mv), 520, { size: 54, color: COL.sub, anchor: 'middle', opacity: w1 });
    F.text('模仿生物神经系统', lerp(960, 300, mv), 610, { size: 40, color: COL.sub, anchor: 'middle', opacity: w2 });
    if (mv > 0) F.line(lerp(860, 200, mv), 503, lerp(1060, 400, mv), 503, { color: COL.sub, width: 3, opacity: Math.min(w1, mv) });

    // 数据 → 程序 → 规律
    const tOff = K.f('一加一等于二') - 0.2;
    const d = win(T, K.f('大量的数据'), tOff, 0.5, 0.6);
    const p = win(T, K.f('让一个程序从'), tOff, 0.5, 0.6);
    const g = win(T, K.f('背后的规律'), tOff, 0.5, 0.6);
    const Y = 560;
    F.text('数据', 560, Y + 15, { size: 50, anchor: 'middle', opacity: d });
    EP.arrow(F, 650, Y, 800, Y, { color: COL.sub, opacity: p });
    F.rect(820, Y - 60, 280, 120, { r: 8, fill: COL.bg2, color: COL.sub, width: 3, opacity: p });
    F.text('程序', 960, Y + 15, { size: 50, anchor: 'middle', opacity: p });
    EP.arrow(F, 1120, Y, 1270, Y, { color: COL.sub, opacity: g });
    F.text('规律', 1360, Y + 15, { size: 50, anchor: 'middle', opacity: g });
    F.text('?', 1440, Y + 15, { font: 'latin', size: 56, weight: 500, color: COL.sub, opacity: g });

    // 三道加法
    const phr = ['一加一等于二', '一加零等于一', '一加二等于三'];
    const first = ramp(T, K.f('左边的第一个数'), 0.6);
    const line = ramp(T, K.f('左边的第一个数') + 0.3, 0.8);
    const start = ramp(T, K.f('从一出发'), 0.5);
    const shifts = [ramp(T, K.f('往右走了一格'), 0.9, E.lin), 0, ramp(T, K.f('往右走了两格'), 1.1, E.lin)];
    const tLab = K.f('第二个数上');
    const second = ramp(T, K.f('第二个数上') - 0.4, 0.6);
    const pulse = win(T, K.f('这种偏移'), K.f('这种偏移') + 1.2, 0.3, 0.6);
    for (let i = 0; i < 3; i++) {
      C.row(F, T, i, {
        eq: ramp(T, K.f(phr[i]), 0.5),
        first, second, line, start, shift: shifts[i] + 0.0001 * pulse,
        ring: i === 1 ? K.f('留在原地') : null,
        label: ramp(T, tLab + 0.2 * i, 0.5),
      });
    }
    // “这种偏移”：位移量轻微强调
    // 位移量的下划线
    if (pulse > 0) for (let i = 0; i < 3; i++) {
      const y = C.ROWY[i] - 22, [pp, q] = C.ROWS[i];
      if (q > 0) F.line(C.NLX(pp), y + 66, C.NLX(pp + q), y + 66, { color: COL.orange, width: 4, opacity: pulse });
    }
  });

  // ======================================================================== 02
  const IN = { x: 380, y: 590, size: 88 };
  const BOX = { x: 720, y: 490, w: 320, h: 190 };
  const OUTX = 1235, DIV = 1430, ANS = 1610;

  EP.scene('02', (F, T, K, sc) => {
    C.chapter(F, T, K, sc);
    // 01 的三行退场；第三行的 1+2 成为输入
    const out = 1 - ramp(T, 0.1, 0.7);
    for (let i = 0; i < 2; i++) C.row(F, T, i, { first: 1, second: 1, line: 1, start: 1, shift: 1, label: 1, op: out });
    const ly = C.ROWY[2] - 22;
    // 第三行数轴退场
    C.row(F, T, 2, { eq: 0, line: 1, start: 1, shift: 1, label: 1, op: out });

    const mv = ramp(T, 0.25, 1.1);
    const tokens3 = [['p', '1'], ['op', '+'], ['q', '2']];
    const L0 = EP.eqLayout(C.rowTokens(2), 66, C.EQX, C.ROWY[2]);
    const L1 = EP.eqLayout(tokens3, IN.size, IN.x, IN.y, { anchor: 'c', gap: 0.28 });
    const tFirst = K.f('第一个位置放一'), tSecond = K.f('第二个位置放二');
    const cFirst = ramp(T, tFirst, 0.5), cSecond = ramp(T, tSecond, 0.5);
    for (const it of L0.items) {
      const b = L1.items.find(x => x.k === it.k);
      if (b) {
        const x = lerp(it.x, b.x, E.inOut(mv)), y = lerp(it.y, b.y, E.inOut(mv)), s = lerp(66, IN.size, E.inOut(mv));
        if (it.k === 'p') C.tint(F, it.tex, x, y, COL.blue, Math.max(1 - mv, cFirst), { size: s });
        else if (it.k === 'q') C.tint(F, it.tex, x, y, COL.orange, Math.max(1 - mv, cSecond), { size: s });
        else F.tex(it.tex, x, y, { size: s });
      } else {
        F.tex(it.tex, it.x, it.y, { size: 66, opacity: 1 - ramp(T, 0.1, 0.5) });
      }
    }
    // 位置标签
    const pl = L1.items;
    F.text('位置 1', pl[0].x + pl[0].m.w / 2, IN.y + 76, { size: 34, color: COL.blue, anchor: 'middle', opacity: cFirst });
    F.text('位置 2', pl[2].x + pl[2].m.w / 2, IN.y + 76, { size: 34, color: COL.orange, anchor: 'middle', opacity: cSecond });

    // 加号套圈：这里只表示有序输入对
    const tRing = K.f('套了个圈');
    const rp = ramp(T, tRing, 0.9, E.out);
    const pc = [pl[1].x + pl[1].m.w / 2, IN.y - IN.size * 0.25];
    if (rp > 0) {
      const rr = IN.size * 0.36;
      const len = 2 * Math.PI * rr;
      F.raw(`<circle cx="${pc[0]}" cy="${pc[1]}" r="${rr}" fill="none" stroke="${COL.fg}" stroke-width="5" stroke-dasharray="${len * rp} ${len}" transform="rotate(-90 ${pc[0]} ${pc[1]})"/>`);
    }
    const nt = win(T, K.f('只表示'), K.f('程序收到'), 0.6, 0.6);
    F.line(pc[0] + 30, pc[1] - 36, pc[0] + 90, pc[1] - 120, { color: COL.sub, width: 2, opacity: nt });
    F.text('这里只表示有序输入对', pc[0] + 96, pc[1] - 128, { size: 36, color: COL.sub, opacity: nt });

    // 程序框
    const tGive = K.f('交给程序');
    const bo = ramp(T, tGive, 0.5);
    EP.arrow(F, IN.x + 175, IN.y - 22, BOX.x - 14, IN.y - 22, { color: COL.sub, opacity: bo, p: ramp(T, tGive, 0.6) });
    F.rect(BOX.x, BOX.y, BOX.w, BOX.h, { r: 10, fill: COL.bg2, color: COL.fg, width: 3, opacity: bo });
    const tF = K.f('叫作 F');
    F.text('程序', BOX.x + BOX.w / 2, BOX.y + 112, { size: 52, anchor: 'middle', opacity: bo * (1 - ramp(T, K.f('直接写进代码'), 0.4)) * (1 - ramp(T, tF, 0.4)) });
    // 把 1+2 写进代码：计算机替我算完了
    const tCode = K.f('直接写进代码');
    const co = win(T, tCode, tRing - 0.1, 0.5, 0.5);
    F.text('return 1 + 2', BOX.x + BOX.w / 2, BOX.y + 108, { font: 'mono', size: 36, anchor: 'middle', opacity: co });
    const plusX = BOX.x + BOX.w / 2 + EP.textWidth('return 1 ', 36, 'mono') - EP.textWidth('return 1 + 2', 36, 'mono') / 2 + EP.textWidth('+', 36, 'mono') / 2;
    const ro = win(T, K.f('替我算完了'), tRing - 0.1, 0.4, 0.5);
    F.circle(plusX, BOX.y + 96, 26, { color: COL.red, width: 4, opacity: ro });
    F.text('?', BOX.x + BOX.w + 30, BOX.y - 10, { font: 'latin', size: 60, weight: 500, color: COL.sub, opacity: win(T, K.f('学了个什么'), tRing, 0.4, 0.5) });
    // F
    const fo = ramp(T, tF, 0.5);
    F.tex('F', BOX.x + BOX.w / 2, BOX.y + 118, { size: 80, anchor: 'c', opacity: fo });
    F.text('只接收 (1, 2)', BOX.x + BOX.w / 2, BOX.y + BOX.h + 56, { size: 36, color: COL.sub, anchor: 'middle', opacity: ramp(T, tF + 0.6, 0.6) });
    const tQ = K.f('里面该写什么');
    F.text('?', BOX.x + BOX.w / 2 + 70, BOX.y + 80, { font: 'latin', size: 54, weight: 500, color: COL.sub, opacity: ramp(T, tQ, 0.5) });

    // 输出：先是“返回了三”，套圈后撤下；之后程序只给出预测 ŷ
    const tRet = K.f('返回了三');
    const outA = ramp(T, tRet - 0.2, 0.5);
    EP.arrow(F, BOX.x + BOX.w + 14, IN.y - 22, OUTX - 30, IN.y - 22, { color: COL.sub, opacity: outA });
    const three = win(T, tRet, tRing + 0.2, 0.4, 0.6);
    F.tex('3', OUTX + 10, IN.y, { size: IN.size, opacity: three });
    const tPred = K.f('预测');
    F.tex('\\hat y', OUTX + 4, IN.y, { size: IN.size, opacity: ramp(T, tPred, 0.5) });
    F.text('预测', OUTX + 26, IN.y + 76, { size: 36, color: COL.sub, anchor: 'middle', opacity: ramp(T, tPred + 0.2, 0.5) });
    // 答案放在另一边（监督信号），不流入输入
    const tAns = K.f('至于三');
    const ao = ramp(T, tAns, 0.6);
    F.line(DIV, 380, DIV, 780, { color: COL.axis, width: 3, dash: '10 12', opacity: ao });
    F.tex('3', ANS, IN.y, { size: IN.size, anchor: 'c', opacity: ao });
    F.text('答案 y', ANS, IN.y - 124, { size: 38, color: COL.sub, anchor: 'middle', opacity: ao });
    F.text('只用于对照', ANS, IN.y + 76, { size: 36, color: COL.sub, anchor: 'middle', opacity: win(T, tAns + 0.5, tF, 0.5, 0.6) });
    const cmp = win(T, K.f('拿出来对'), tF, 0.6, 0.6);
    F.path(`M${OUTX + 30},${IN.y + 100} Q${(OUTX + ANS) / 2},${IN.y + 170} ${ANS - 10},${IN.y + 100}`, { color: COL.sub, width: 3, dash: '8 10', opacity: cmp });
    F.text('答完再对照', (OUTX + ANS) / 2, IN.y + 196, { size: 36, color: COL.sub, anchor: 'middle', opacity: cmp });
  });
})();
