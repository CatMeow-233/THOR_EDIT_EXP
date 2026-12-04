#!/usr/bin/env node
/* ==========================================================================
   藍圖看板 · 無頭瀏覽器冒煙測試（只用 Node 內建模組與本機的 Chrome）

   用法（在專案根目錄）：
     node dashboard/blueprint/smoke_test.js

   檢查項目：
     1. 正式頁面（file:// 直接開啟）：八個區塊都有內容、沒有錯誤狀態、主控台沒有錯誤
     2. 沒有資料檔：顯示「還沒有看板資料」與產生指令，章節摘要仍可閱讀
     3. 資料包格式錯誤：顯示錯誤說明與匯入按鈕，不是空白頁
     4. 資料檔本身是壞掉的 JavaScript：退回空白狀態，頁面仍可使用
     5. 只有部分資料集：顯示缺少哪些，其餘區塊正常

   測試用的頁面副本放在系統暫存目錄，不會寫入專案。
   ========================================================================== */
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const DASH = path.resolve(__dirname, '..');
const CHROME = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
if (!fs.existsSync(CHROME)) {
  console.error('找不到 Chrome：' + CHROME + '（可用環境變數 CHROME_BIN 指定）');
  process.exit(2);
}

/** 用無頭 Chrome 開啟頁面，回傳最終的 DOM 與主控台訊息。 */
function load(htmlPath) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'bp-chrome-'));
  const r = spawnSync(CHROME, [
    '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
    '--user-data-dir=' + profile, '--window-size=1360,900', '--virtual-time-budget=4000',
    '--enable-logging=stderr', '--v=0', '--dump-dom', 'file://' + htmlPath
  ], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, timeout: 60000 });
  fs.rmSync(profile, { recursive: true, force: true });
  const consoleLines = (r.stderr || '').split('\n').filter((l) => l.includes('CONSOLE'));
  return { dom: r.stdout || '', consoleLines, errors: consoleLines.filter((l) => /Uncaught|:ERROR:CONSOLE|SyntaxError|TypeError|ReferenceError/.test(l)) };
}

/** 建立一份頁面副本（不含資料檔），可選擇寫入指定內容的資料檔。 */
function makeCopy(dataJs) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bp-page-'));
  fs.copyFileSync(path.join(DASH, 'blueprint.html'), path.join(dir, 'blueprint.html'));
  fs.cpSync(path.join(DASH, 'blueprint'), path.join(dir, 'blueprint'), { recursive: true });
  if (dataJs !== null) {
    fs.mkdirSync(path.join(dir, 'data'));
    fs.writeFileSync(path.join(dir, 'data', 'blueprint-data.js'), dataJs);
  }
  return dir;
}

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok });
  console.log((ok ? '通過  ' : '失敗  ') + name + (ok || !detail ? '' : '\n        ' + detail));
}
const count = (s, re) => (s.match(re) || []).length;
const SECTIONS = ['overview', 'framework', 'keepcut', 'formula', 'rsi', 'support', 'roadmap', 'sources'];

// ---- 1. 正式頁面 ----
{
  const page = load(path.join(DASH, 'blueprint.html'));
  check('正式頁面：腳本有執行（啟動提示已移除）', page.dom.length > 1000 && !page.dom.includes('id="bootState"'));
  check('正式頁面：八個區塊都存在', SECTIONS.every((id) => page.dom.includes('<section class="section" id="' + id + '"')));
  check('正式頁面：沒有任何錯誤狀態', !page.dom.includes('state--error'));
  check('正式頁面：主控台沒有錯誤', page.errors.length === 0, page.errors.slice(0, 3).join(' | '));
  check('正式頁面：圖表已畫出（SVG 圖表 5 張以上）', count(page.dom, /<svg[^>]*role="img"/g) >= 5, 'SVG 數量 ' + count(page.dom, /<svg[^>]*role="img"/g));
  check('正式頁面：18 輪面板列出 18 張卡片', count(page.dom, /class="card kc"/g) === 18, '卡片數 ' + count(page.dom, /class="card kc"/g));
  check('正式頁面：五份示範資料都載入', page.dom.includes('示範資料 5/5'));
  check('正式頁面：沒有對外連線的資源', !/(src|href)="https?:\/\//.test(page.dom));
}

// ---- 2. 沒有資料檔 ----
{
  const dir = makeCopy(null);
  const page = load(path.join(dir, 'blueprint.html'));
  check('沒有資料檔：顯示空白狀態與產生指令', page.dom.includes('還沒有看板資料') && page.dom.includes('build_blueprint_data.py'));
  check('沒有資料檔：章節摘要與路線圖仍然顯示', page.dom.includes('底層哲學與核心原則') && page.dom.includes('P0'));
  check('沒有資料檔：資料區塊顯示各自的空白狀態', page.dom.includes('還沒有第五章的示範資料') && page.dom.includes('還沒有第六章的示範資料'));
  check('沒有資料檔：沒有未捕捉的腳本錯誤', page.errors.filter((l) => !l.includes('ERR_FILE_NOT_FOUND')).length === 0, page.errors.slice(0, 2).join(' | '));
  fs.rmSync(dir, { recursive: true, force: true });
}

// ---- 3. 資料包格式錯誤 ----
{
  const dir = makeCopy('window.BLUEPRINT_DATA = {"schema": 99, "datasets": "不是物件"};\n');
  const page = load(path.join(dir, 'blueprint.html'));
  check('格式錯誤：顯示錯誤說明', page.dom.includes('內建的資料包讀不懂') && page.dom.includes('schema 應該是 1'));
  check('格式錯誤：提供匯入按鈕與產生指令', page.dom.includes('匯入資料檔') && page.dom.includes('build_blueprint_data.py'));
  check('格式錯誤：沒有未捕捉的腳本錯誤', page.errors.length === 0, page.errors.slice(0, 2).join(' | '));
  fs.rmSync(dir, { recursive: true, force: true });
}

// ---- 4. 資料檔是壞掉的 JavaScript ----
{
  const dir = makeCopy('window.BLUEPRINT_DATA = {"schema": 1, "datasets": {');
  const page = load(path.join(dir, 'blueprint.html'));
  check('資料檔語法壞掉：頁面仍可使用並顯示空白狀態', page.dom.includes('還沒有看板資料') && !page.dom.includes('id="bootState"'));
  fs.rmSync(dir, { recursive: true, force: true });
}

// ---- 5. 只有部分資料集，且其中一份的內容格式不對 ----
{
  const real = JSON.parse(fs.readFileSync(path.join(DASH, 'data', 'blueprint-data.json'), 'utf8'));
  real.datasets.RL = null;
  real.datasets.network_formula = { meta: {}, results: { cases: [{ id: 'x', samples: 'not-an-object', plugback: null }] }, caveats: 'not-a-list' };
  real.sources = real.sources.map((s) => (s.key === 'RL' ? Object.assign({}, s, { present: false, error: '檔案不存在' }) : s));
  const dir = makeCopy('window.BLUEPRINT_DATA = ' + JSON.stringify(real) + ';\n');
  const page = load(path.join(dir, 'blueprint.html'));
  check('部分資料：提示缺少 RL', page.dom.includes('部分資料缺少') && page.dom.includes('RL（檔案不存在）'));
  check('部分資料：其餘區塊照常顯示', page.dom.includes('自編輯閉環') && count(page.dom, /class="card kc"/g) === 18);
  check('部分資料：欄位缺漏的案例不會讓頁面壞掉', !page.dom.includes('id="bootState"') && page.errors.length === 0, page.errors.slice(0, 2).join(' | '));
  fs.rmSync(dir, { recursive: true, force: true });
}

const failed = results.filter((r) => !r.ok).length;
console.log('\n共 ' + results.length + ' 項，通過 ' + (results.length - failed) + '，失敗 ' + failed);
process.exit(failed ? 1 : 0);
