// 单帧渲染：node render/stills.mjs out_dir t1 t2 ...   （t 为秒；"02@12.5" = 02 段内第 12.5 秒；"06~还差零点六~1.5" = 该短语念出后 1.5 秒）
// 选项：--scale 2 输出 3840×2160；--nosubs 不画字幕；--page cover.html?v=A 渲染封面页
import { createRequire } from 'module';
import path from 'path';
import fs from 'fs';
import { fileURLToPath, pathToFileURL } from 'url';
import { ensureFonts } from './fontguard.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
ensureFonts(ROOT);
const args = process.argv.slice(2);
const opt = k => { const i = args.indexOf(k); if (i < 0) return null; const v = args[i + 1]; args.splice(i, 2); return v; };
const flag = k => { const i = args.indexOf(k); if (i < 0) return false; args.splice(i, 1); return true; };
const scale = parseFloat(opt('--scale') || '1');
const nosubs = flag('--nosubs');
const pageArg = opt('--page');
const names = (opt('--names') || '').split(',').filter(Boolean);
const out = args.shift();
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: scale });
const errors = [];
page.on('pageerror', e => errors.push(String(e)));
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
if (pageArg) {
  await page.goto(pathToFileURL(path.join(ROOT, 'web', pageArg.split('?')[0])).href + (pageArg.includes('?') ? '?' + pageArg.split('?')[1] : ''));
  await page.evaluate(() => window.__ready);
  const f = path.join(out, names[0] || 'cover.png');
  await page.screenshot({ path: f, clip: { x: 0, y: 0, width: 1920, height: 1080 } });
  console.log(f);
} else {
  await page.goto(pathToFileURL(path.join(ROOT, 'web', 'index.html')).href + `?render=1&subs=${nosubs ? 0 : 1}`);
  await page.evaluate(() => window.__ready);
  for (let k = 0; k < args.length; k++) {
    const a = args[k];
    const t = await page.evaluate(a => {
      if (a.includes('~')) { const [id, ph, off] = a.split('~'); return EP.SCENES[id].start + EP.cuesFor(id).f(ph) + parseFloat(off || '0'); }
      if (a.includes('@')) { const [id, s] = a.split('@'); return EP.SCENES[id].start + parseFloat(s); }
      return parseFloat(a);
    }, a);
    const f = Math.round(t * 60);
    await page.evaluate(f => window.__render(f), f);
    const file = path.join(out, (names[k] || `f${String(f).padStart(6, '0')}`) + '.png');
    await page.screenshot({ path: file, clip: { x: 0, y: 0, width: 1920, height: 1080 } });
    console.log(file, `t=${t.toFixed(3)}`);
  }
}
if (errors.length) { console.error('页面错误:\n' + errors.join('\n')); process.exitCode = 1; }
await browser.close();
