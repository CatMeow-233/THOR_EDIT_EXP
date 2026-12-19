// 逐帧渲染 → MP4。帧号确定性：每帧独立由 __render(i) 生成，可并行分段后无损拼接。
// 用法：
//   node render/render.mjs --out out/preview_60s.mp4 --from 0 --to 60
//   node render/render.mjs --out out/seg07.mp4 --from seg07 --to seg07  （seg07 = 整段）
//   node render/render.mjs --out out/full_4k.mp4 --scale 2 --nosubs      （3840×2160）
// 选项：--workers N（默认 CPU 数）  --crf 18  --audio 路径（替换静音轨）  --nosubs  --scale 1|2
import { createRequire } from 'module';
import { spawn, spawnSync } from 'child_process';
import path from 'path';
import fs from 'fs';
import os from 'os';
import { fileURLToPath, pathToFileURL } from 'url';
import { ensureFonts } from './fontguard.mjs';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
ensureFonts(ROOT);

const argv = process.argv.slice(2);
const get = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const has = k => argv.includes(k);
const out = path.resolve(ROOT, get('--out', 'out/render.mp4'));
const scale = parseFloat(get('--scale', '1'));
const subs = !has('--nosubs');
const crf = get('--crf', scale > 1 ? '16' : '18');
const workers = parseInt(get('--workers', String(Math.max(1, os.cpus().length))), 10);
const audio = get('--audio', null);

const TL = JSON.parse(fs.readFileSync(path.join(ROOT, 'docs', 'timeline.json'), 'utf8'));
const fps = TL.fps;
function toTime(v, isEnd) {
  if (v == null) return isEnd ? TL.duration : 0;
  if (/^seg\d\d$/.test(v)) { const sc = TL.scenes.find(s => s.id === v.slice(3)); if (!sc) throw new Error('无此段 ' + v); return isEnd ? sc.end : sc.start; }
  return parseFloat(v);
}
const t0 = toTime(get('--from'), false), t1 = Math.min(TL.duration, toTime(get('--to'), true));
const f0 = Math.round(t0 * fps), f1 = Math.round(t1 * fps);
const N = f1 - f0;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ep01-render-'));
fs.mkdirSync(path.dirname(out), { recursive: true });
console.log(`渲染 ${t0.toFixed(2)}–${t1.toFixed(2)} s，${N} 帧，${workers} 路并行，${1920 * scale}×${1080 * scale}，字幕${subs ? '开' : '关'}`);

const W = 1920 * scale, H = 1080 * scale;
async function worker(k, a, b) {
  const file = path.join(tmp, `part${String(k).padStart(2, '0')}.mp4`);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', scale > 1 ? 'png' : 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', crf, '-pix_fmt', 'yuv420p', '-g', String(fps * 2), '-r', String(fps), '-s', `${W}x${H}`, file],
  { stdio: ['pipe', 'inherit', 'inherit'] });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: scale });
  const errs = [];
  page.on('pageerror', e => errs.push(String(e)));
  await page.goto(pathToFileURL(path.join(ROOT, 'web', 'index.html')).href + `?render=1&subs=${subs ? 1 : 0}`);
  await page.evaluate(() => window.__ready);
  for (let i = a; i < b; i++) {
    await page.evaluate(i => window.__render(i), i);
    const buf = await page.screenshot(scale > 1 ? { type: 'png' } : { type: 'jpeg', quality: 94 });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
    if (k === 0 && (i - a) % 300 === 0) process.stdout.write(`  进度 ${(100 * (i - a) / (b - a)).toFixed(0)}%\r`);
  }
  ff.stdin.end();
  await new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg 退出 ' + c))));
  await browser.close();
  if (errs.length) throw new Error('页面错误：' + errs.join('; '));
  return file;
}

const start = Date.now();
const per = Math.ceil(N / workers);
const jobs = [];
for (let k = 0; k < workers; k++) {
  const a = f0 + k * per, b = Math.min(f1, a + per);
  if (b > a) jobs.push(worker(k, a, b));
}
const parts = await Promise.all(jobs);
const list = path.join(tmp, 'list.txt');
fs.writeFileSync(list, parts.map(p => `file '${p}'`).join('\n'));
const dur = (N / fps).toFixed(3);
const aIn = audio ? ['-ss', String(t0), '-t', dur, '-i', path.resolve(ROOT, audio)] : ['-f', 'lavfi', '-t', dur, '-i', 'anullsrc=r=48000:cl=stereo'];
const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, ...aIn,
  // 不用 -shortest：AAC 帧边界会让音轨略短，-shortest 会因此吞掉最后一帧画面。音轨补静音，按帧数精确截断。
  '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', 'apad', '-c:a', 'aac', '-b:a', '192k', '-t', dur,
  '-map_metadata', '-1', '-metadata', `title=${TL.title}`, '-movflags', '+faststart', out], { stdio: 'inherit' });
if (r.status !== 0) throw new Error('拼接失败');
fs.rmSync(tmp, { recursive: true, force: true });
const sec = (Date.now() - start) / 1000;
console.log(`完成 ${path.relative(ROOT, out)}  ${(fs.statSync(out).size / 1e6).toFixed(1)} MB  用时 ${sec.toFixed(0)} s（${(N / sec).toFixed(1)} 帧/秒）`);
