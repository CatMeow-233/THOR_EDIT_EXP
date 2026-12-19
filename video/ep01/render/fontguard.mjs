// 渲染前确认子集字体覆盖当前全部用字（字幕、画面文字）；不覆盖就先重新子集化。
// 否则缺的字会被浏览器换成系统字体，同一行字幕里出现两种字形。
import { spawnSync } from 'child_process';
export function ensureFonts(ROOT) {
  const run = args => spawnSync('python3', ['tools/fonts.py', ...args], { cwd: ROOT, encoding: 'utf8' });
  const c = run(['--check']);
  if (c.status === 0) return;
  process.stdout.write('子集字体未覆盖当前用字，重新生成…\n' + c.stdout);
  const r = run([]);
  if (r.status !== 0 || run(['--check']).status !== 0) {
    throw new Error('字体子集化失败：\n' + r.stdout + r.stderr);
  }
}
