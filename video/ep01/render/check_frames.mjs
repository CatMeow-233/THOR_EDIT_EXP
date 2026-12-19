// 画面自检（不依赖人工）：按时间采样整片，检查
//   1. KaTeX 报错（公式乱码）
//   2. 文字与公式越出安全区（左右 120 px 内、顶部 90 px、底部字幕区 150 px）
//   3. 两段清晰可见的文字/公式互相重叠
//   4. 首尾帧、每个段落交界前后与转场中点是否为空画面（黑帧）
//   5. 字号下限：说明文字 ≥ 34 px，等宽数字/刻度 ≥ 32 px，公式 ≥ 50 px，标签式公式 ≥ 40 px（1080p 下）
//   6. 弹幕区：画面顶部 200 px 内不放可见文字
// 用法：node render/check_frames.mjs [--step 0.25]
import { createRequire } from 'module';
import path from 'path';
import fs from 'fs';
import { fileURLToPath, pathToFileURL } from 'url';
import { ensureFonts } from './fontguard.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
ensureFonts(ROOT);
const argv = process.argv.slice(2);
const step = parseFloat(argv[argv.indexOf('--step') + 1] || '0.25') || 0.25;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [];
page.on('pageerror', e => errors.push('页面错误 ' + e));
await page.goto(pathToFileURL(path.join(ROOT, 'web', 'index.html')).href + '?render=1&subs=1');
await page.evaluate(() => window.__ready);
const TL = await page.evaluate(() => EP.TL);

const probe = () => {
  const SAFE = { l: 112, r: 1808, t: 88, b: 930 };
  const DANMAKU = 200, MIN_TEXT = 34, MIN_MONO = 32, MIN_TEX = 50, MIN_LABEL = 40;   // 标签式公式（变量名、权重框）≥ 40
  const items = [];
  const vis = el => {
    let o = 1, e = el;
    while (e && e !== document.body) { const s = getComputedStyle(e); o *= parseFloat(s.opacity || '1'); if (e.getAttribute && e.getAttribute('opacity')) o *= parseFloat(e.getAttribute('opacity')); e = e.parentElement; }
    return o;
  };
  document.querySelectorAll('.stage .html > div').forEach(el => {
    const r = el.querySelector('.katex') ? el.querySelector('.katex').getBoundingClientRect() : el.getBoundingClientRect();

    items.push({ kind: el.classList.contains('tex') ? 'tex' : 'note', txt: el.textContent.slice(0, 40), r, o: vis(el),
      size: parseFloat(getComputedStyle(el).fontSize), mono: false, label: el.dataset.kind === 'label' });
  });
  document.querySelectorAll('.stage svg text').forEach(el => {
    const cs = getComputedStyle(el);
    items.push({ kind: 'text', txt: el.textContent.slice(0, 40), r: el.getBoundingClientRect(), o: vis(el),
      size: parseFloat(cs.fontSize), mono: /JBMono/.test(cs.fontFamily) });
  });
  const out = { katexErr: document.querySelectorAll('.katex-error').length, unsafe: [], overlap: [], small: [], top: [] };
  const vis6 = items.filter(i => i.o >= 0.6 && i.r.width > 0);
  for (const i of vis6) {
    const { left, right, top, bottom } = i.r;
    const min = i.kind === 'tex' ? (i.label ? MIN_LABEL : MIN_TEX) : i.mono ? MIN_MONO : MIN_TEXT;
    if (i.size < min - 0.5) out.small.push(`${i.kind}「${i.txt}」 ${i.size.toFixed(0)}px`);
    if (top < DANMAKU) out.top.push(`${i.kind}「${i.txt}」`);
    if (left < SAFE.l - 1 || right > SAFE.r + 1 || top < SAFE.t || bottom > SAFE.b) out.unsafe.push(`${i.kind}「${i.txt}」 [${left.toFixed(0)},${top.toFixed(0)},${right.toFixed(0)},${bottom.toFixed(0)}]`);
  }
  for (let a = 0; a < vis6.length; a++) for (let b = a + 1; b < vis6.length; b++) {
    const A = vis6[a].r, B = vis6[b].r;
    const ix = Math.min(A.right, B.right) - Math.max(A.left, B.left);
    const iy = Math.min(A.bottom, B.bottom) - Math.max(A.top, B.top);
    if (ix > 4 && iy > 6 && vis6[a].txt !== vis6[b].txt) {
      const small = Math.min(A.width * A.height, B.width * B.height);
      if (ix * iy > 0.12 * small) out.overlap.push(`「${vis6[a].txt}」×「${vis6[b].txt}」`);
    }
  }
  const sub = document.querySelector('.stage .sub');
  if (sub) { const r = sub.getBoundingClientRect(); if (r.top < 930 || r.bottom > 1080 || r.left < 120 || r.right > 1800) out.unsafe.push('字幕越界 ' + sub.textContent); }
  return out;
};

const issues = new Map();
const add = (k, t) => { if (!issues.has(k)) issues.set(k, []); issues.get(k).push(t); };
let n = 0;
for (let t = 0; t < TL.duration; t += step) {
  const sc = await page.evaluate(t => EP.renderTime(t), t);
  const r = await page.evaluate(probe);
  n++;
  if (r.katexErr) add('KaTeX 报错', `${sc} t=${t.toFixed(2)}`);
  for (const u of r.unsafe) add('越出安全区 ' + u.replace(/\[.*\]/, ''), `${sc}@${(t - TL.scenes.find(s => s.id === sc).start).toFixed(1)}`);
  for (const u of r.small) add('字号过小 ' + u, `${sc}@${(t - TL.scenes.find(s => s.id === sc).start).toFixed(1)}`);
  for (const u of r.top) add('进入弹幕区 ' + u, `${sc}@${(t - TL.scenes.find(s => s.id === sc).start).toFixed(1)}`);
  for (const o of r.overlap) add('重叠 ' + o, `${sc}@${(t - TL.scenes.find(s => s.id === sc).start).toFixed(1)}`);
}
// 黑帧：首尾帧、段落交界 ±0.3 s、每段中点
const pts = [0, TL.duration - 1 / TL.fps];
TL.scenes.forEach(s => { pts.push(s.start + 0.3, (s.start + s.end) / 2); if (s.start > 0) pts.push(s.start - 0.3); });
let black = 0;
for (const t of pts) {
  await page.evaluate(t => EP.renderTime(t), t);
  const buf = await page.screenshot({ type: 'png' });
  const lit = await page.evaluate(async b64 => {
    const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode();
    const c = document.createElement('canvas'); c.width = 480; c.height = 270; const g = c.getContext('2d'); g.drawImage(img, 0, 0, 480, 270);
    const d = g.getImageData(0, 0, 480, 270).data; let k = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 150) k++;
    return k;
  }, buf.toString('base64'));
  if (lit < 40) { black++; add('疑似空画面', `t=${t.toFixed(2)}（亮像素 ${lit}）`); }
}
// 实际用到的字体：每条字幕中点 + 每句话中点的全部文字节点。只要有一个字落到非自带字体（系统回退），就算字形不统一。
const cdp = await page.context().newCDPSession(page);
await cdp.send('DOM.enable'); await cdp.send('CSS.enable');
const fontPts = [...TL.subs.map(s => [(s.start + s.end) / 2, true]),
  ...TL.scenes.flatMap(sc => sc.lines.map(l => [(l.start + l.end) / 2, false]))];
const fallback = new Map();
let fontNodes = 0;
for (const [t, onlySub] of fontPts) {
  await page.evaluate(t => EP.renderTime(t), t);
  const { root } = await cdp.send('DOM.getDocument', { depth: 1 });
  const sel = onlySub ? '.stage .sub' : '.stage .sub, .stage svg text, .stage .html .note, .stage .html .katex';
  const { nodeIds } = await cdp.send('DOM.querySelectorAll', { nodeId: root.nodeId, selector: sel });
  for (const id of nodeIds) {
    const { fonts } = await cdp.send('CSS.getPlatformFontsForNode', { nodeId: id });
    fontNodes++;
    for (const f of fonts) if (!f.isCustomFont && f.glyphCount > 0) {
      const { outerHTML } = await cdp.send('DOM.getOuterHTML', { nodeId: id });
      const txt = outerHTML.replace(/<[^>]+>/g, '').slice(0, 24);
      const k = `${f.familyName}（${onlySub ? '字幕' : '画面'}）`;
      if (!fallback.has(k)) fallback.set(k, new Set());
      fallback.get(k).add(txt);
    }
  }
}
for (const [k, v] of fallback) add('字形回退到系统字体 ' + k, [...v].map(x => '「' + x + '」').join(''));
await browser.close();
console.log(`字体：检查 ${fontNodes} 个文字节点（${TL.subs.length} 条字幕 + 每句中点的画面文字），${fallback.size ? '有回退' : '全部使用工程自带字体'}`);
console.log(`检查 ${n} 个采样帧（步长 ${step} s）+ ${pts.length} 个黑帧采样点`);
if (errors.length) console.log(errors.join('\n'));
for (const [k, v] of issues) console.log(`✗ ${k}  ×${v.length}  例：${v.slice(0, 4).join('，')}`);
const bad = errors.length + [...issues.keys()].filter(k => !k.startsWith('疑似空画面') || black > 0).length;
if (!issues.size && !errors.length) console.log('✓ 无公式报错、越界、重叠或空画面');
process.exitCode = bad ? 1 : 0;
