/* 三张封面（16∶9）。只允许正片标题或无文字的数学图形；不加副标题、作者背景、集数或营销词。
 * cover.html?v=A | B | C | D */
(function () {
  const { COL } = EP;
  const C = EP.C;
  const v = new URLSearchParams(location.search).get('v') || 'A';
  EP.mount(document.getElementById('stage'), { subs: false });

  function title2(F, x, y, size) {
    F.text('如何尝试构造', x, y, { size, weight: 700, ls: '0.03em' });
    F.text('一个神经网络', x, y + size * 1.28, { size, weight: 700, ls: '0.03em' });
  }

  // A：标题 + 单个线性神经元（蓝 = 位置 1，橙 = 位置 2）
  function A(F) {
    title2(F, 130, 470, 118);
    const ox = 1080, oy = 540;
    const n1 = [ox, oy - 190], n2 = [ox, oy + 190], s = [ox + 440, oy], r = 72;
    const edge = (P, col) => {
      const ang = Math.atan2(s[1] - P[1], s[0] - P[0]);
      EP.arrow(F, P[0] + r * Math.cos(ang), P[1] + r * Math.sin(ang), s[0] - r * Math.cos(ang), s[1] - r * Math.sin(ang), { color: col, width: 7, hs: 24 });
    };
    edge(n1, COL.blue); edge(n2, COL.orange);
    EP.node(F, n1[0], n1[1], r, { color: COL.blue, width: 6 });
    EP.node(F, n2[0], n2[1], r, { color: COL.orange, width: 6 });
    F.text('1', n1[0], n1[1] + 26, { font: 'mono', size: 72, weight: 500, anchor: 'middle' });
    F.text('2', n2[0], n2[1] + 26, { font: 'mono', size: 72, weight: 500, anchor: 'middle' });
    EP.node(F, s[0], s[1], r, { color: COL.fg, width: 6 });
    F.tex('\\Sigma', s[0], s[1] + 26, { size: 76, anchor: 'c' });
    EP.arrow(F, s[0] + r, s[1], s[0] + r + 120, s[1], { color: COL.fg, width: 7, hs: 24 });
    F.tex('a', (n1[0] + s[0]) / 2 - 10, (n1[1] + s[1]) / 2 - 40, { size: 84, color: COL.blue, anchor: 'c' });
    F.tex('b', (n2[0] + s[0]) / 2 - 10, (n2[1] + s[1]) / 2 + 100, { size: 84, color: COL.orange, anchor: 'c' });
  }

  // B：无文字。参数平面：a + 2b = 3 与 a = 1 交于 (1,1)，训练点停在 (0.6,1.2)
  function B(F) {
    const P = new EP.Plot('cb', { ox: 300, oy: 900, s: 470 }, { xr: [-0.3, 3.2], yr: [-0.25, 1.6] });
    P.defineClip(F);
    P.axes(F, { labels: 0, grid: 0.8 });
    P.curve(F, a => (3 - a) / 2, { color: COL.fg, width: 9, n: 2 });
    P.seg(F, 1, -0.25, 1, 1.6, { color: COL.fg, width: 9 });
    P.seg(F, 0.6, 1.2, 1, 1, { color: COL.orange, width: 9, dash: '4 22' });
    P.hollow(F, 1, 1, { r: 34, width: 9 });
    F.circle(P.X(0.6), P.Y(1.2), 26, { fill: COL.blue });
  }

  // C：标题 + 圈加号 1 ⊕ 2（只表示有序输入对）
  function Cc(F) {
    title2(F, 130, 300, 104);
    const L = EP.eqLayout([['p', '1'], ['op', '\\oplus'], ['q', '2']], 300, 1260, 760, { anchor: 'c', gap: 0.22 });
    for (const it of L.items) F.tex(it.tex, it.x, it.y, { size: 300, color: it.k === 'p' ? COL.blue : it.k === 'q' ? COL.orange : COL.fg });
  }

  // D：标题 + 片中的矛盾：同一组权重，1 ⊕ 2 答对，交换成 2 ⊕ 1 就错了（数学式，不是宣传语）
  function D(F) {
    // 底部约 20% 在 B 站信息流里会叠播放量与时长：主体放在上中部，左标题、右算式
    title2(F, 130, 440, 104);
    const row = (p, q, ans, y, bad) => {
      const L = EP.eqLayout([['p', String(p)], ['op', '\\oplus'], ['q', String(q)], ['ar', '\\to'], ['r', ans]], 150, 990, y, { gap: 0.2 });
      for (const it of L.items) F.tex(it.tex, it.x, it.y, { size: 150, color: it.k === 'r' && bad ? COL.red : COL.fg });
    };
    row(1, 2, '3', 470, false);
    row(2, 1, '2.4', 690, true);
  }

  window.__ready = EP.warmup().then(() => {
    EP.drawStatic({ A, B, C: Cc, D }[v]);
    window.__isReady = true;
  });
})();
