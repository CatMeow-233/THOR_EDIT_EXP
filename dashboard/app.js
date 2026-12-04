/* ==========================================================================
   SE 遞歸自編輯最小判別基準 · 儀表板主程式
   --------------------------------------------------------------------------
   設計原則：
   1. 只讀真實 JSON（預設 ../runs/se_minimal/se_benchmark_results.json），不含任何假資料。
   2. 一般 <script>（非 ES module），以便 file:// 開啟時仍能執行並顯示錯誤復原畫面。
   3. 狀態機：loading → ready | partial | empty | error；任何區塊渲染失敗只降級該區塊。
   4. 資料一律以 textContent 寫入 DOM，絕不把資料內容塞進 innerHTML（匯入檔視為不可信）。
   5. null 不等於 0：所有繪製數值都經 isNum() 嚴格檢查（例：第 1 輪歷史保留為 null）。
   6. 畫面上每個數字要嘛是 JSON 欄位，要嘛是標示「推算」並寫明公式的衍生值。
   ========================================================================== */
(function () {
  'use strict';

  /* ======================================================================
     一、常數與設定
     ====================================================================== */
  var DEFAULT_URL = '../runs/se_minimal/se_benchmark_results.json';
  var FETCH_TIMEOUT_MS = 10000;          // 預設資料讀取逾時
  var MAX_FILE_BYTES = 64 * 1024 * 1024; // 匯入檔上限 64 MB
  var EPS = 1e-12;                       // 判斷正負號時視為 0 的門檻
  var MINUS = '−';                  // 排版用減號

  // 必要欄位：缺任一項即進入錯誤狀態（README 的欄位表與此一致）
  var REQUIRED_FIELDS = [
    { path: 'meta', test: isObj, desc: '執行環境與設定' },
    { path: 'gates.checks', test: isObj, desc: '硬門禁逐項結果' },
    { path: 'exp_se_a.methods', test: isNonEmptyArr, desc: 'SE-a 方法清單' },
    { path: 'exp_se_a.per_round_summary', test: isObj, desc: 'SE-a 逐輪跨種子彙總' },
    { path: 'exp_se_bc.methods_summary', test: isObj, desc: 'SE-b/c 方法彙總' }
  ];
  // 可選欄位：缺漏時顯示部分資料提示條與區塊級空白引導
  var OPTIONAL_FIELDS = [
    { path: 'meta.hardware', test: isObj, desc: '晶片與記憶體資訊' },
    { path: 'meta.backprop_flags', test: isObj, desc: '反傳旗標（缺漏時改以 backward_calls 推斷）' },
    { path: 'gates.all_pass', test: isBool, desc: '門禁總旗標（缺漏時以逐項結果計算）' },
    { path: 'exp_se_a.seed_runs', test: isNonEmptyArr, desc: 'SE-a 單一種子檢視與配對差' },
    { path: 'exp_se_a.final_summary', test: isObj, desc: 'SE-a 全輪穩定度' },
    { path: 'exp_se_a.stability_definition', test: isObj, desc: '穩定／坍塌條件定義' },
    { path: 'exp_se_bc.seed_runs', test: isNonEmptyArr, desc: 'SE-b/c 單一種子檢視' },
    { path: 'exp_se_bc.budget', test: isObj, desc: 'SE-b/c DOF 與範數預算' },
    { path: 'exp_se_bc.protocol_by_seed', test: isNonEmptyArr, desc: '合成教師低頻能量前提' },
    { path: 'exp_se_bc.real_weight_spectrum', test: isObj, desc: '真實模型權重頻譜診斷' },
    { path: 'conclusions', test: isArr, desc: '文字結論' },
    { path: 'conclusion_metrics', test: isObj, desc: '結論指標（交叉核對用）' }
  ];

  // SE-a 指標
  var SEA_METRICS = [
    // better：差值著色方向（up＝越高越好、down＝越低越好、neutral＝不著色）
    { key: 'new_target_acc', label: '新目標準確率', kind: 'acc', better: 'up' },
    { key: 'old_capability_acc', label: '舊能力準確率', kind: 'acc', better: 'up' },
    { key: 'past_edit_retention', label: '歷史編輯保留', kind: 'acc', better: 'up', nullNote: '無歷史目標' },
    { key: 'weight_drift_l2', label: '權重漂移 L2', kind: 'l2', better: 'neutral' },
    { key: 'editor_param_drift_l2', label: '編輯器參數漂移 L2', kind: 'l2', better: 'neutral' }
  ];

  // SE-a 方法：顏色固定跟著方法（實體），不跟排名
  var SEA_METHOD_META = {
    no_edit: { label: '不編輯', color: 'var(--m-no_edit)', dash: '5 4' },
    random_edit: { label: '隨機編輯', color: 'var(--m-random_edit)' },
    single_edit: { label: '單次編輯', color: 'var(--m-single_edit)' },
    fixed_editor_seq: { label: '固定編輯器序列', color: 'var(--m-fixed_editor_seq)' },
    recursive_self_edit: { label: '遞歸自編輯', color: 'var(--m-recursive_self_edit)' }
  };
  var REC = 'recursive_self_edit';
  var FIX = 'fixed_editor_seq';

  // SE-b/c 方法：顏色按家族（散佈圖只用 3 個驗證過的色相 + 灰色），方法以形狀區分
  var FAMILY = {
    baseline: { label: '基準', color: 'var(--f-baseline)' },
    spatial: { label: '隨機空間', color: 'var(--f-spatial)' },
    lowrank: { label: 'SE-b 低秩', color: 'var(--f-lowrank)' },
    fourier: { label: 'SE-c 2D 傅立葉', color: 'var(--f-fourier)' },
    other: { label: '其他', color: 'var(--text-3)' }
  };
  var BC_METHOD_META = {
    no_edit: { zh: '不編輯（基準）', shape: 'circle', hollow: true },
    random_spatial: { zh: '隨機空間子空間', shape: 'circle' },
    low_rank_blackbox: { zh: '低秩 · 黑盒搜尋', shape: 'square' },
    low_rank_grad: { zh: '低秩 · 梯度最佳化', shape: 'diamond' },
    fourier_lowfreq: { zh: '2D 傅立葉 · 低頻', shape: 'triUp' },
    fourier_random_freq: { zh: '2D 傅立葉 · 隨機頻點', shape: 'triDown' },
    fourier_lowfreq_permuted: { zh: '2D 傅立葉 · 低頻（行列置換控制）', shape: 'triUp', hollow: true }
  };
  var BC_METRICS = [
    { key: 'new_target_acc', label: '新目標準確率', kind: 'acc' },
    { key: 'old_capability_acc', label: '舊能力保留', kind: 'acc' },
    { key: 'loss_reduction', label: '損失下降', kind: 'loss' }
  ];

  // 門禁分類：依序比對，先符合者勝；最後一類為兜底
  var GATE_CATS = [
    { id: 'se_a', label: 'SE-a 逐輪寫入與共享首步', test: function (k) { return /^se_a\/[^/]+\/(?!verifier_)/.test(k); } },
    { id: 'dof', label: 'SE-b/c DOF 與範數', test: function (k) { return /^se_bc\/[^/]+\/(dof_norm|verifier_dof_norm|low_rank_common_initialization)$/.test(k); } },
    { id: 'perm', label: '行列置換', test: function (k) { return /^se_bc\/[^/]+\/permutation$/.test(k); } },
    { id: 'frozen', label: '凍結底座', test: function (k) { return /^se_bc\/[^/]+\/frozen_base$/.test(k); } },
    { id: 'verifier', label: '驗證器重建', test: function (k) { return /\/verifier_base$/.test(k); } },
    { id: 'split', label: '資料隔離與評分流程', test: function (k) { return /^(split_|scoring_)/.test(k); } },
    { id: 'other', label: '其他', test: function () { return true; } }
  ];

  /* ======================================================================
     二、小工具
     ====================================================================== */
  function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }
  function isObj(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }
  function isArr(v) { return Array.isArray(v); }
  function isNonEmptyArr(v) { return Array.isArray(v) && v.length > 0; }
  function isBool(v) { return typeof v === 'boolean'; }
  function getPath(obj, path) {
    var parts = String(path).split('.');
    var cur = obj;
    for (var i = 0; i < parts.length; i++) {
      if (cur === null || typeof cur !== 'object') return undefined;
      cur = cur[parts[i]];
    }
    return cur;
  }
  function $(sel) { return document.querySelector(sel); }

  // 統一把 {mean,std,n} 與裸數值兩種形狀正規化
  function stat(v) {
    if (isNum(v)) return { mean: v, std: null, n: 1 };
    if (isObj(v)) {
      return {
        mean: isNum(v.mean) ? v.mean : null,
        std: isNum(v.std) ? v.std : null,
        n: isNum(v.n) ? v.n : null
      };
    }
    return { mean: null, std: null, n: null };
  }
  function pstd(arr) { // 母體標準差（與 meta.standard_deviation 一致）
    if (!arr.length) return null;
    var m = mean(arr);
    var s = 0;
    for (var i = 0; i < arr.length; i++) s += (arr[i] - m) * (arr[i] - m);
    return Math.sqrt(s / arr.length);
  }
  function mean(arr) { if (!arr.length) return null; var s = 0; for (var i = 0; i < arr.length; i++) s += arr[i]; return s / arr.length; }
  function signChar(d) { return d > EPS ? '+' : (d < -EPS ? MINUS : '0'); }
  function signsText(diffs) { return diffs.map(signChar).join(' '); }
  function signConsistent(diffs) {
    if (!diffs.length) return false;
    var allPos = diffs.every(function (d) { return d > EPS; });
    var allNeg = diffs.every(function (d) { return d < -EPS; });
    return allPos || allNeg;
  }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  // null 安全的差值：任一方不是有限數字就回傳 null（絕不把缺值當 0）
  function diff(a, b) { return isNum(a) && isNum(b) ? a - b : null; }
  // 不含原型鏈的字典（避免方法名剛好是 constructor、toString 時誤判）
  function dict() { return Object.create(null); }
  // 任何值安全轉字串（匯入檔可能放入奇怪物件）
  function safeStr(x) {
    if (typeof x === 'string') return x;
    try { var j = JSON.stringify(x); return j === undefined ? String(typeof x) : j; } catch (e) { return '[無法顯示的值]'; }
  }
  // 種子方向統計：回傳正／負／零的個數與一句說明
  var NMIN_SIGNAL = 3; // 至少幾個種子同向才以綠色「訊號」呈現（仍會標示 n）
  function dirSummary(diffs) {
    var c = { pos: 0, neg: 0, zero: 0, n: diffs.length };
    diffs.forEach(function (d) { if (d > EPS) c.pos++; else if (d < -EPS) c.neg++; else c.zero++; });
    if (!c.n) { c.kind = 'none'; c.text = '缺逐種子資料，無法檢查方向'; }
    else if (c.zero === c.n) { c.kind = 'zero'; c.text = '各種子差值皆為 0'; }
    else if (c.pos && c.neg) { c.kind = 'mixed'; c.text = '種子間方向相反（' + c.pos + '+／' + c.neg + MINUS + '）'; }
    else if (c.zero) { c.kind = 'partial'; c.text = (c.pos || c.neg) + '/' + c.n + ' 種子同向，其餘持平'; }
    else { c.kind = 'same'; c.text = c.n + '/' + c.n + ' 種子同向（皆為' + (c.pos ? '正' : '負') + '）'; }
    c.sign = c.kind === 'same' ? (c.pos ? 1 : -1) : 0;
    c.strong = c.kind === 'same' && c.n >= NMIN_SIGNAL;
    return c;
  }

  /* ---------- 數字格式 ---------- */
  function withSign(str, v) { return (v > EPS ? '+' : (v < -EPS ? MINUS : '')) + str; }
  function fmtPct(v, d) { if (!isNum(v)) return '—'; d = d == null ? 2 : d; return (v < 0 ? MINUS : '') + Math.abs(v * 100).toFixed(d) + '%'; }
  function fmtPP(v, d) { if (!isNum(v)) return '—'; d = d == null ? 2 : d; return withSign(Math.abs(v * 100).toFixed(d), v) + ' pp'; }
  function fmtNum(v, d) { if (!isNum(v)) return '—'; d = d == null ? 4 : d; return (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d); }
  function fmtSigned(v, d) { if (!isNum(v)) return '—'; d = d == null ? 4 : d; return withSign(Math.abs(v).toFixed(d), v); }
  function fmtInt(v) { if (!isNum(v)) return '—'; return Math.round(v).toLocaleString('en-US'); }
  var SUP = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻' };
  function supNum(n) { return String(n).split('').map(function (c) { return SUP[c] || c; }).join(''); }
  function fmtSci(v, d) {
    if (!isNum(v)) return '—';
    if (v === 0) return '0';
    d = d == null ? 2 : d;
    var e = Math.floor(Math.log10(Math.abs(v)));
    var m = v / Math.pow(10, e);
    if (Math.abs(m) >= 9.995 && d <= 2) { m /= 10; e += 1; }
    if (e >= -2 && e <= 3) return fmtNum(v, Math.max(0, d + 1 - e));
    return (m < 0 ? MINUS : '') + Math.abs(m).toFixed(d) + '×10' + supNum(e);
  }
  // 依指標型別格式化
  function fmtByKind(v, kind) {
    if (kind === 'acc') return fmtPct(v, 2);
    if (kind === 'pp') return isNum(v) ? fmtNum(v * 100, 2) + ' pp' : '—';
    if (kind === 'loss') return fmtNum(v, 4);
    return fmtNum(v, 4);
  }
  function fmtDeltaByKind(v, kind) {
    if (kind === 'acc' || kind === 'pp') return fmtPP(v, 2);
    return fmtSigned(v, 4);
  }
  function fmtStdByKind(s, kind) {
    if (!isNum(s)) return '';
    if (kind === 'acc' || kind === 'pp') return '±' + (s * 100).toFixed(2);
    return '±' + s.toFixed(4);
  }
  function fmtBytes(b) {
    if (!isNum(b)) return '—';
    var gib = b / Math.pow(1024, 3);
    if (gib >= 1) return (Number.isInteger(gib) ? gib.toFixed(0) : gib.toFixed(1)) + ' GiB';
    var mib = b / Math.pow(1024, 2);
    return mib.toFixed(1) + ' MiB';
  }

  /* ---------- DOM 建構（只用 textContent，不信任資料） ---------- */
  function h(tag, props) {
    var el = document.createElement(tag);
    setProps(el, props);
    appendKids(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }
  var SVGNS = 'http://www.w3.org/2000/svg';
  function s(tag, props) {
    var el = document.createElementNS(SVGNS, tag);
    setProps(el, props, true);
    appendKids(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }
  function setProps(el, props, isSvg) {
    if (!props) return;
    Object.keys(props).forEach(function (k) {
      var v = props[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'class') { if (isSvg) el.setAttribute('class', v); else el.className = v; }
      else if (k === 'text') el.textContent = String(v);
      else if (k === 'style' && typeof v === 'object') {
        Object.keys(v).forEach(function (p) { if (v[p] !== null && v[p] !== undefined) el.style.setProperty(p, String(v[p])); });
      }
      else if (k === 'dataset') Object.keys(v).forEach(function (d) { el.dataset[d] = v[d]; });
      else if (k.indexOf('on') === 0 && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else if (v === true) el.setAttribute(k, '');
      else el.setAttribute(k, String(v));
    });
  }
  function appendKids(el, kids) {
    for (var i = 0; i < kids.length; i++) {
      var c = kids[i];
      if (c === null || c === undefined || c === false) continue;
      if (Array.isArray(c)) { appendKids(el, c); continue; }
      el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
  }
  // 安全替換子節點：略過 null／undefined／false，攤平陣列（避免 replaceChildren 把 null 轉成文字 "null"）
  function fill(el) {
    el.textContent = '';
    appendKids(el, Array.prototype.slice.call(arguments, 1));
    return el;
  }
  // 靜態圖示（常數字串，不含任何資料，可安全使用 innerHTML）
  var ICONS = {
    check: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    cross: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8m0-8-8 8" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    warn: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2 1.5 13.5h13z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M8 6.5v3.2M8 11.6v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    info: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.3" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M8 7.2v4M8 4.8v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    shield: '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 3 5 7v8c0 7 4.7 12 11 14 6.3-2 11-7 11-14V7z" fill="currentColor" opacity=".16"/><path d="M16 3 5 7v8c0 7 4.7 12 11 14 6.3-2 11-7 11-14V7z" fill="none" stroke="currentColor" stroke-width="2"/><path d="m11 16 3.5 3.5L21.5 12" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    shieldBad: '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 3 5 7v8c0 7 4.7 12 11 14 6.3-2 11-7 11-14V7z" fill="currentColor" opacity=".16"/><path d="M16 3 5 7v8c0 7 4.7 12 11 14 6.3-2 11-7 11-14V7z" fill="none" stroke="currentColor" stroke-width="2"/><path d="m12 12 8 8m0-8-8 8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>',
    empty: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7.5 12 3l9 4.5v9L12 21l-9-4.5z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M3 7.5 12 12l9-4.5M12 12v9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>',
    error: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M12 7.5v5.5M12 16.2v.1" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    search: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="m15 15 5 5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M8 10.5h5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    chev: '<svg class="gate-item__chev" viewBox="0 0 12 12" aria-hidden="true"><path d="m4 2.5 3.5 3.5L4 9.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  };
  function icon(name, cls) {
    var span = document.createElement('span');
    span.className = cls || 'icon-wrap';
    span.style.display = 'inline-flex';
    span.innerHTML = ICONS[name] || '';
    return span;
  }
  function okMark(ok) {
    return h('span', { class: ok ? 'ok' : 'no', 'aria-label': ok ? '是' : '否' }, ok ? '✓' : '✗');
  }

  /* ======================================================================
     三、全域狀態
     ====================================================================== */
  var app = {
    model: null,       // 目前呈現的資料模型
    prevModel: null,   // 上一份成功載入的模型（匯入失敗時可返回）
    loadToken: 0,      // 避免舊請求覆蓋新結果
    view: 'loading',
    renderedW: 0,      // 圖表上次實際繪製時的視窗寬度
    ui: null,
    lastFocus: null
  };
  function defaultUi(model) {
    var lastRound = model && model.sea.rounds.length ? model.sea.rounds[model.sea.rounds.length - 1] : 1;
    return {
      sea: { metric: 'new_target_acc', mode: 'agg', seedIdx: 0, showStd: true, hidden: dict(), round: lastRound, table: false },
      bc: { seed: 'agg', barMetric: 'new_target_acc', barMode: 'abs', showErr: true, focus: null },
      gates: { cat: 'all', q: '', status: 'all', open: dict() }
    };
  }

  /* ======================================================================
     四、載入、解析、驗證
     ====================================================================== */
  function LoadError(kind, message, details) {
    this.name = 'LoadError';
    this.kind = kind;
    this.message = message;
    this.details = details || [];
  }
  LoadError.prototype = Object.create(Error.prototype);

  function parseJsonText(text, name) {
    if (typeof text !== 'string') throw new LoadError('parse', '讀到的內容不是文字。');
    if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1); // 去除 BOM
    if (!text.trim()) throw new LoadError('empty', '「' + name + '」是空檔案，沒有任何 JSON 內容。');
    var json;
    try {
      json = JSON.parse(text);
    } catch (e) {
      throw new LoadError('parse', '「' + name + '」不是有效的 JSON，可能已損毀或被截斷。', [String(e && e.message || e)]);
    }
    if (!isObj(json)) {
      var t = json === null ? 'null' : (Array.isArray(json) ? '陣列' : typeof json);
      throw new LoadError('not-object', '「' + name + '」的最外層是 ' + t + '，預期為 JSON 物件。');
    }
    return json;
  }

  function validate(json) {
    var missingRequired = REQUIRED_FIELDS.filter(function (f) { return !f.test(getPath(json, f.path)); });
    var missingOptional = OPTIONAL_FIELDS.filter(function (f) { return !f.test(getPath(json, f.path)); });
    return { missingRequired: missingRequired, missingOptional: missingOptional };
  }

  function loadDefault() {
    var token = ++app.loadToken;
    renderState('loading');
    var ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    var timer = setTimeout(function () { if (ctrl) ctrl.abort(); }, FETCH_TIMEOUT_MS);
    var isFileProto = location.protocol === 'file:';

    var p;
    try {
      p = fetch(DEFAULT_URL, { cache: 'no-store', signal: ctrl ? ctrl.signal : undefined });
    } catch (syncErr) {
      p = Promise.reject(syncErr);
    }
    p.then(function (res) {
      clearTimeout(timer);
      if (!res.ok) {
        throw new LoadError('http', '伺服器回應 HTTP ' + res.status + (res.statusText ? '（' + res.statusText + '）' : '') + '，找不到預設資料檔。', [
          '請求路徑：' + new URL(DEFAULT_URL, location.href).href,
          '請確認伺服器是從專案根目錄啟動，且 runs/se_minimal/se_benchmark_results.json 存在。'
        ]);
      }
      return res.text();
    }, function (err) {
      clearTimeout(timer);
      if (err && err.name === 'AbortError') throw new LoadError('timeout', '讀取預設資料逾時（超過 ' + FETCH_TIMEOUT_MS / 1000 + ' 秒）。');
      if (isFileProto) {
        throw new LoadError('file-protocol', '頁面以 file:// 直接開啟，瀏覽器的 CORS 安全限制禁止腳本讀取本地 JSON。', [String(err && err.message || err)]);
      }
      throw new LoadError('network', '無法連線到本機伺服器（可能已關閉或斷線）。', [String(err && err.message || err)]);
    }).then(function (text) {
      if (token !== app.loadToken) return;
      var json = parseJsonText(text, 'se_benchmark_results.json');
      acceptData(json, { kind: 'default', name: DEFAULT_URL });
    }).catch(function (err) {
      if (token !== app.loadToken) return;
      showError(err, { origin: 'default' });
    });
  }

  function loadFile(file) {
    if (!file) return;
    var token = ++app.loadToken;
    var name = file.name || '未命名檔案';
    if (file.size > MAX_FILE_BYTES) {
      showError(new LoadError('too-large', '「' + name + '」大小 ' + fmtBytes(file.size) + '，超過上限 64 MiB。'), { origin: 'file', name: name });
      return;
    }
    renderState('loading', { name: name });
    var reader = typeof file.text === 'function' ? file.text() : new Promise(function (resolve, reject) {
      var fr = new FileReader();
      fr.onload = function () { resolve(fr.result); };
      fr.onerror = function () { reject(fr.error); };
      fr.readAsText(file);
    });
    reader.then(function (text) {
      if (token !== app.loadToken) return;
      var json = parseJsonText(text, name);
      acceptData(json, { kind: 'file', name: name });
    }, function (readErr) {
      throw new LoadError('read', '無法讀取「' + name + '」。', [String(readErr && readErr.message || readErr)]);
    }).catch(function (err) {
      if (token !== app.loadToken) return;
      if (!(err instanceof LoadError)) err = new LoadError('unknown', '處理「' + name + '」時發生非預期錯誤。', [String(err && err.message || err)]);
      showError(err, { origin: 'file', name: name });
    });
  }

  function acceptData(json, source) {
    var v = validate(json);
    if (v.missingRequired.length) {
      throw new LoadError('schema', '「' + (source.kind === 'default' ? 'se_benchmark_results.json' : source.name) + '」缺少必要欄位，無法繪製儀表板。',
        v.missingRequired.map(function (f) { return f.path + '（' + f.desc + '）'; }));
    }
    var model;
    try {
      model = buildModel(json, source, v);
    } catch (e) {
      throw new LoadError('schema', '資料結構與預期不符，建立資料模型時失敗。', [String(e && e.message || e)]);
    }
    var prevModel = app.model;
    var prevUi = app.ui;
    app.model = model;
    app.ui = defaultUi(model);
    try {
      renderDashboard();
    } catch (e) {
      app.model = prevModel;
      app.ui = prevUi;
      throw new LoadError('render', '資料可以解析，但繪製儀表板時失敗。', [String(e && e.message || e)]);
    }
    if (prevModel) app.prevModel = prevModel;
    toast(source.kind === 'default' ? '已載入預設真實結果' : '已匯入「' + source.name + '」');
  }

  /* ======================================================================
     五、資料模型
     ====================================================================== */
  function buildModel(raw, source, validation) {
    var a = raw.exp_se_a;
    var b = raw.exp_se_bc;
    var prs = a.per_round_summary;

    // ---- SE-a ----
    var seaMethods = a.methods.filter(function (m) { return typeof m === 'string' && Array.isArray(prs[m]); });
    var seaMissing = a.methods.filter(function (m) { return !(typeof m === 'string' && Array.isArray(prs[m])); }).map(safeStr);
    var roundSet = {};
    seaMethods.forEach(function (m) {
      prs[m].forEach(function (r) { if (r && isNum(r.round)) roundSet[r.round] = true; });
    });
    var rounds = Object.keys(roundSet).map(Number).sort(function (x, y) { return x - y; });
    var seaSeeds = isNonEmptyArr(a.seed_runs) ? a.seed_runs.filter(function (sr) { return sr && isObj(sr.methods); }) : [];

    // ---- 門禁 ----
    var checks = raw.gates.checks;
    var gates = Object.keys(checks).map(function (key) {
      var d = checks[key];
      var cat = GATE_CATS.filter(function (c) { return c.test(key); })[0];
      var parts = key.split('/');
      var seed = parts.length > 1 && /^\d+$/.test(parts[1]) ? Number(parts[1]) : null;
      var headline = gateHeadline(key, d);
      return {
        key: key,
        data: d,
        pass: isObj(d) && d.pass === true,
        cat: cat.id,
        catLabel: cat.label,
        seed: seed,
        headline: headline,
        hay: (key + ' ' + cat.label + ' ' + headline.text + (seed !== null ? ' seed ' + seed + ' seed' + seed : '')).toLowerCase()
      };
    });

    // ---- SE-b/c ----
    var ms = b.methods_summary;
    var bcListed = isNonEmptyArr(b.methods) ? b.methods : Object.keys(ms);
    var bcMethods = bcListed.filter(function (m) { return typeof m === 'string' && isObj(ms[m]); });
    var bcMissing = bcListed.filter(function (m) { return !(typeof m === 'string' && isObj(ms[m])); }).map(safeStr);
    // 數值缺漏掃描：主要指標的 mean 不是數字者列入「部分資料」（第 1 輪歷史保留 n=0 屬合法空值，不列入）
    var quality = [];
    bcMethods.forEach(function (m) {
      ['new_target_acc', 'old_capability_acc', 'loss_reduction'].forEach(function (k) {
        if (!isNum(stat(ms[m][k]).mean)) quality.push('exp_se_bc.methods_summary.' + m + '.' + k);
      });
    });
    seaMethods.forEach(function (m) {
      prs[m].forEach(function (r, i) {
        if (!isObj(r)) { quality.push('exp_se_a.per_round_summary.' + m + '[' + i + ']'); return; }
        SEA_METRICS.forEach(function (met) {
          var st = stat(r[met.key]);
          if (!isNum(st.mean) && !(met.key === 'past_edit_retention' && st.n === 0)) quality.push('exp_se_a.per_round_summary.' + m + '[' + i + '].' + met.key);
        });
      });
    });
    var bcSeeds = isNonEmptyArr(b.seed_runs) ? b.seed_runs.filter(function (sr) { return sr && isObj(sr.methods); }) : [];
    var flags = getPath(raw, 'meta.backprop_flags.se_bc');
    var bp = {};
    bcMethods.forEach(function (m) {
      var f = isObj(flags) ? flags[m] : null;
      var fromFlags = isObj(f) ? (f.base_model_backprop === true || f.adapter_backprop_through_frozen_base === true) : null;
      var bw = stat(getPath(ms[m], 'cost.backward_calls')).mean;
      bp[m] = {
        uses: fromFlags === true || (isNum(bw) && bw > 0),
        source: fromFlags === null ? 'backward_calls' : 'meta.backprop_flags',
        flags: isObj(f) ? f : null,
        backward: bw
      };
    });
    var bpCount = bcMethods.filter(function (m) { return bp[m].uses; }).length;

    return {
      raw: raw,
      source: source,
      validation: validation,
      meta: raw.meta,
      gates: gates,
      sea: {
        methods: seaMethods,
        missingMethods: seaMissing,
        rounds: rounds,
        prs: prs,
        seeds: seaSeeds,
        final: isObj(a.final_summary) ? a.final_summary : null,
        def: isObj(a.stability_definition) ? a.stability_definition : null,
        thresholds: parseThresholds(a.stability_definition),
        budget: isObj(a.budget) ? a.budget : null
      },
      quality: quality,
      bc: {
        missingMethods: bcMissing,
        methods: bcMethods,
        summary: ms,
        seeds: bcSeeds,
        budget: isObj(b.budget) ? b.budget : null,
        protocol: isNonEmptyArr(b.protocol_by_seed) ? b.protocol_by_seed : [],
        spectrum: isObj(b.real_weight_spectrum) ? b.real_weight_spectrum : null,
        bp: bp,
        bpCount: bpCount
      },
      conclusions: isArr(raw.conclusions) ? raw.conclusions : null,
      cm: isObj(raw.conclusion_metrics) ? raw.conclusion_metrics : null
    };
  }

  // 從穩定度定義文字解析門檻（解析失敗則只顯示原文與資料旗標）
  function parseThresholds(def) {
    if (!isObj(def)) return null;
    var st = String(def.stable || '');
    var co = String(def.collapse || '');
    function num(re, str) { var m = str.match(re); return m ? parseFloat(m[1]) : null; }
    var t = {
      stable: {
        oldDropMax: num(/old drop\s*(?:≤|<=)\s*([\d.]+)/i, st),
        newMin: num(/new accuracy\s*(?:≥|>=)\s*([\d.]+)/i, st),
        priorMin: num(/prior task mean\s*(?:≥|>=)\s*([\d.]+)/i, st)
      },
      collapse: {
        oldBelow: num(/old accuracy\s*<\s*([\d.]+)/i, co),
        newBelow: num(/new accuracy\s*<\s*([\d.]+)/i, co),
        priorBelow: num(/prior task mean\s*<\s*([\d.]+)/i, co)
      }
    };
    var all = [t.stable.oldDropMax, t.stable.newMin, t.stable.priorMin, t.collapse.oldBelow, t.collapse.newBelow, t.collapse.priorBelow];
    return all.every(isNum) ? t : null;
  }

  /* ---------- SE-a 資料存取 ---------- */
  function findRound(rows, round) {
    if (!Array.isArray(rows)) return null;
    for (var i = 0; i < rows.length; i++) if (rows[i] && rows[i].round === round) return rows[i];
    return null;
  }
  // 回傳 {v, std, n}；v 為 null 代表無資料（絕不轉成 0）
  function seaPoint(method, metric, round, mode, seedIdx) {
    var sea = app.model.sea;
    if (mode === 'seed') {
      var run = sea.seeds[seedIdx];
      var row = run ? findRound(run.methods[method], round) : null;
      var v = row ? row[metric] : undefined;
      return { v: isNum(v) ? v : null, std: null, n: isNum(v) ? 1 : 0 };
    }
    var r = findRound(sea.prs[method], round);
    var st = stat(r ? r[metric] : undefined);
    return { v: st.mean, std: st.std, n: st.n };
  }
  // 遞歸 − 固定 的配對差（跨種子）
  function seaPaired(metric, round) {
    var diffs = [];
    app.model.sea.seeds.forEach(function (run) {
      var ra = findRound(run.methods[REC], round);
      var rb = findRound(run.methods[FIX], round);
      if (ra && rb && isNum(ra[metric]) && isNum(rb[metric])) diffs.push(ra[metric] - rb[metric]);
    });
    return { diffs: diffs, mean: mean(diffs), std: pstd(diffs), n: diffs.length };
  }
  function seaHas(method) { return app.model.sea.methods.indexOf(method) >= 0; }
  function seaLabel(m) { return (SEA_METHOD_META[m] && SEA_METHOD_META[m].label) || m; }
  function seaColor(m) { return (SEA_METHOD_META[m] && SEA_METHOD_META[m].color) || 'var(--text-3)'; }

  /* ---------- SE-b/c 資料存取 ---------- */
  function bcFamily(m) {
    if (m === 'no_edit') return 'baseline';
    if (m === 'random_spatial') return 'spatial';
    if (/^low_rank/.test(m)) return 'lowrank';
    if (/^fourier/.test(m)) return 'fourier';
    return 'other';
  }
  function bcColor(m) { return FAMILY[bcFamily(m)].color; }
  function bcMeta(m) { return BC_METHOD_META[m] || { zh: m, shape: 'circle', hollow: true }; }
  // seedSel: 'agg' 或種子索引
  function bcStat(method, key, seedSel) {
    var bc = app.model.bc;
    if (seedSel === 'agg' || seedSel === undefined) return stat(getPath(bc.summary[method], key));
    var run = bc.seeds[seedSel];
    var v = run ? getPath(run.methods[method], key) : undefined;
    return stat(v);
  }
  // 方法 A − 方法 B 的跨種子配對差
  function bcPaired(a, bm, key) {
    var diffs = [];
    app.model.bc.seeds.forEach(function (run) {
      var va = getPath(run.methods[a], key);
      var vb = getPath(run.methods[bm], key);
      if (isNum(va) && isNum(vb)) diffs.push(va - vb);
    });
    return { diffs: diffs, mean: mean(diffs), std: pstd(diffs), n: diffs.length };
  }
  function seedLabelOf(list, idx) {
    var run = list[idx];
    return run && isNum(run.seed) ? 'seed ' + run.seed : '第 ' + (idx + 1) + ' 個種子';
  }

  /* ---------- 門禁摘要（headline）：直接呈現實測誤差 ---------- */
  function gateHeadline(key, d) {
    if (!isObj(d)) return { text: '格式不符：非物件', margin: null };
    // SE-a 逐輪：目標寫入範數 vs 預期
    if (isNum(d.target_write_norm_l2) && isNum(d.expected_target_write_norm_l2)) {
      var err = Math.abs(d.target_write_norm_l2 - d.expected_target_write_norm_l2);
      var t1 = '寫入範數 ' + fmtNum(d.target_write_norm_l2, 7) + '（預期 ' + String(+d.expected_target_write_norm_l2.toPrecision(10)) + '）· 誤差 ' + fmtSci(err) + ' / 容差 ' + fmtSci(d.target_write_norm_tolerance);
      if (isNum(d.editor_round_drift_l2) && d.editor_round_drift_l2 > 0) t1 += ' · 編輯器本輪漂移 ' + fmtNum(d.editor_round_drift_l2, 4);
      return { text: t1, margin: isNum(d.target_write_norm_tolerance) ? { value: err, tol: d.target_write_norm_tolerance } : null };
    }
    // 行列置換前向等價
    if (isNum(d.edited_forward_max_abs) && isNum(d.forward_tolerance)) {
      var worst = Math.max(d.edited_forward_max_abs, isNum(d.base_forward_max_abs) ? d.base_forward_max_abs : 0, isNum(d.pre_optimization_forward_max_abs) ? d.pre_optimization_forward_max_abs : 0);
      return {
        text: '置換前向最大差 ' + fmtSci(worst) + ' / 容差 ' + fmtSci(d.forward_tolerance) + ' · 往返誤差 ' + fmtSci(d.roundtrip_max_abs),
        margin: { value: worst, tol: d.forward_tolerance }
      };
    }
    // DOF 與範數
    if (isNum(d.parameter_dof) && isObj(d.methods)) {
      var names = Object.keys(d.methods);
      var okCount = names.filter(function (n) { return d.methods[n] && d.methods[n].pass === true; }).length;
      var maxErr = null, measured = 0;
      names.forEach(function (n) {
        var mm = d.methods[n];
        if (mm && isNum(mm.actual_delta_norm) && isNum(mm.expected_norm)) { measured++; maxErr = Math.max(maxErr === null ? 0 : maxErr, Math.abs(mm.actual_delta_norm - mm.expected_norm)); }
      });
      return {
        text: 'DOF ' + safeStr(d.parameter_dof) + ' · 固定範數 DOF ' + safeStr(d.fixed_norm_dof) + ' · 範數半徑 ' + safeStr(d.norm_radius) + ' · ' + okCount + '/' + names.length + ' 方法通過 · 最大範數誤差 ' + (measured ? fmtSci(maxErr) + '（' + measured + '/' + names.length + ' 可量測）' : '—（0/' + names.length + ' 可量測）') + ' / 容差 ' + fmtSci(d.norm_tolerance),
        margin: measured && isNum(d.norm_tolerance) ? { value: maxErr, tol: d.norm_tolerance } : null
      };
    }
    // 凍結底座
    if (isNum(d.tensor_count) && isNum(d.requires_grad_count)) {
      return { text: '凍結張量 ' + d.tensor_count + ' · requires_grad ' + d.requires_grad_count + ' · 帶梯度 ' + d.with_grad_count, margin: null };
    }
    // 低秩共同初始化
    if (isNum(d.first_delta_norm)) {
      return { text: '首步範數 ' + fmtNum(d.first_delta_norm, 7) + ' · 黑盒與梯度初始化最大差 ' + fmtSci(d.difference_max_abs), margin: null };
    }
    // 共享首步
    if ('initial_controller_shared' in d) {
      var dl = isObj(d.delta_l2_from_fixed) ? Object.keys(d.delta_l2_from_fixed).map(function (k) { return k + ' ' + fmtSci(d.delta_l2_from_fixed[k]); }).join('、') : '—';
      return { text: '首步控制器共享 ' + (d.initial_controller_shared ? '✓' : '✗') + ' · 初始權重共享 ' + (d.initial_weight_shared ? '✓' : '✗') + ' · 與固定序列首步差 ' + dl, margin: null };
    }
    // 驗證器重建
    if (isObj(d.snapshots)) {
      var snaps = Object.keys(d.snapshots);
      var bit = snaps.filter(function (k) { return d.snapshots[k] && d.snapshots[k].bit_exact === true; }).length;
      var maxL2 = null, l2n = 0;
      snaps.forEach(function (k) { var x = d.snapshots[k]; if (x && isNum(x.l2_difference)) { l2n++; maxL2 = Math.max(maxL2 === null ? 0 : maxL2, x.l2_difference); } });
      return { text: '位元一致快照 ' + bit + '/' + snaps.length + ' · 最大 L2 差 ' + (l2n ? fmtSci(maxL2) : '—（無 l2_difference）'), margin: null };
    }
    // 切分不相交
    if ('id_overlap' in d) {
      return {
        text: 'ID 重疊 ' + d.id_overlap + ' · 內容重疊 ' + d.content_overlap + ' · support ' + fmtInt(getPath(d, 'support.samples')) + ' 筆 / evaluation ' + fmtInt(getPath(d, 'evaluation.samples')) + ' 筆',
        margin: null
      };
    }
    // 切分權限
    if ('support_to_evaluation_denied' in d) {
      return { text: 'support→evaluation 阻擋 ' + (d.support_to_evaluation_denied ? '✓' : '✗') + ' · evaluation→support 阻擋 ' + (d.evaluation_to_support_denied ? '✓' : '✗') + ' · 讀取批次 ' + d.support_batch_reads + ' / ' + d.evaluation_batch_reads, margin: null };
    }
    // 評分資料流
    if ('frozen_digest' in d) {
      var same = d.frozen_digest === d.evaluation_snapshot_digest;
      var same2 = d.evaluation_input_digest === d.scored_input_digest;
      return { text: '凍結摘要＝評估快照摘要 ' + (same ? '✓' : '✗') + ' · 評估輸入＝評分輸入摘要 ' + (same2 ? '✓' : '✗') + ' · 訓練 PID ' + d.training_pid + ' ≠ 評估 PID ' + d.evaluation_pid, margin: null };
    }
    // 兜底：前三個純量欄位
    var scal = Object.keys(d).filter(function (k) { return k !== 'pass' && (isNum(d[k]) || isBool(d[k]) || typeof d[k] === 'string'); }).slice(0, 3);
    return { text: scal.map(function (k) { return k + ' ' + (isNum(d[k]) ? fmtSci(d[k]) : String(d[k])); }).join(' · ') || '（無純量欄位）', margin: null };
  }

  /* ======================================================================
     六、狀態畫面（載入中／空白／錯誤）
     ====================================================================== */
  function setSource(model) {
    var el = $('#sourceLabel');
    if (!model) { el.textContent = '尚未載入'; el.dataset.kind = 'none'; el.title = ''; return; }
    el.dataset.kind = model.source.kind;
    el.textContent = model.source.kind === 'default' ? 'runs/se_minimal/se_benchmark_results.json' : '匯入：' + model.source.name;
    el.title = model.source.kind === 'default' ? '預設真實結果（' + DEFAULT_URL + '）' : '使用者匯入的檔案';
  }

  function stateButtons(opts) {
    opts = opts || {};
    var btns = [];
    btns.push(h('button', { type: 'button', class: 'btn btn--primary', onclick: loadDefault }, opts.reloadLabel || '載入預設真實結果'));
    btns.push(h('button', { type: 'button', class: 'btn', onclick: openFilePicker }, '手動選擇本地 JSON 檔'));
    var back = app.model || app.prevModel;
    if (opts.allowBack && back) {
      btns.push(h('button', {
        type: 'button', class: 'btn btn--ghost', onclick: function () {
          if (!app.model) { app.model = app.prevModel; app.ui = defaultUi(app.model); }
          renderDashboard();
        }
      }, '返回先前的結果'));
    }
    return h('div', { class: 'state-actions' }, btns);
  }

  function dropzone() {
    var dz = h('div', {
      class: 'dropzone', role: 'button', tabindex: '0', 'aria-label': '點擊選擇或拖放 JSON 結果檔',
      onclick: openFilePicker,
      onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openFilePicker(); } }
    }, '把 se_benchmark_results.json（或同結構的其他結果檔）拖放到這裡，或點擊選擇檔案');
    return dz;
  }

  function renderState(kind, opts) {
    opts = opts || {};
    app.view = kind;
    closeDrawer(true);
    hideTooltip();
    var view = $('#stateView');
    var dash = $('#dashboard');
    dash.hidden = true;
    var panel;
    if (kind === 'loading') {
      panel = h('div', { class: 'state-panel', 'data-kind': 'loading', 'aria-busy': 'true' },
        h('div', { class: 'state-panel__icon' }, h('div', { class: 'spinner', 'aria-hidden': 'true' })),
        h('h2', null, opts.name ? '正在讀取「' + opts.name + '」…' : '正在讀取預設真實結果…'),
        h('p', null, opts.name ? '解析並檢查必要欄位中。' : '來源：' + DEFAULT_URL),
        h('div', { class: 'skeleton', 'aria-hidden': 'true' }, h('i', { style: { width: '92%' } }), h('i', { style: { width: '76%' } }), h('i', { style: { width: '84%' } }))
      );
    } else if (kind === 'empty') {
      setSource(null);
      panel = h('div', { class: 'state-panel', 'data-kind': 'empty' },
        h('div', { class: 'state-panel__icon' }, icon('empty')),
        h('h2', null, '尚未載入任何實驗結果'),
        h('p', null, opts.preview
          ? '這是「空白狀態」預覽：儀表板目前沒有可呈現的資料。可直接載入本機實跑的真實結果，或匯入另一份同結構的結果檔。'
          : '儀表板目前沒有可呈現的資料。可直接載入本機實跑的真實結果，或匯入另一份同結構的結果檔。'),
        stateButtons({ allowBack: true }),
        dropzone(),
        h('ul', { class: 'hint-list' },
          h('li', null, '預設資料：', h('code', null, 'runs/se_minimal/se_benchmark_results.json'), '（需從專案根目錄啟動 ', h('code', null, 'python3 -m http.server'), '）'),
          h('li', null, '必要欄位：', REQUIRED_FIELDS.map(function (f, i) { return [i ? '、' : '', h('code', null, f.path)]; })),
          h('li', null, '缺少可選欄位（例如 ', h('code', null, 'exp_se_bc.real_weight_spectrum'), '）時仍可呈現，該區塊會顯示引導。')
        )
      );
    }
    fill(view, panel);
  }

  function showError(err, ctx) {
    ctx = ctx || {};
    if (!(err instanceof LoadError)) {
      console.warn('[dashboard] 非預期錯誤', err);
      err = new LoadError('unknown', '處理資料時發生非預期錯誤。', [String(err && err.message || err)]);
    }
    app.view = 'error';
    closeDrawer(true);
    hideTooltip();
    $('#dashboard').hidden = true;
    var srcEl = $('#sourceLabel');
    srcEl.textContent = ctx.origin === 'file' ? '載入失敗：' + (ctx.name || '匯入檔') : '載入失敗：預設資料';
    srcEl.dataset.kind = 'none';
    var TITLES = {
      'file-protocol': '無法在 file:// 模式下讀取預設資料',
      http: '找不到預設資料檔',
      network: '無法連線到本機伺服器',
      timeout: '讀取預設資料逾時',
      parse: 'JSON 解析失敗',
      empty: '檔案是空的',
      'not-object': 'JSON 結構不符',
      schema: '缺少必要欄位',
      'too-large': '檔案過大',
      read: '檔案讀取失敗',
      render: '繪製失敗',
      unknown: '發生非預期錯誤'
    };
    var hints = [];
    if (err.kind === 'file-protocol') {
      hints.push(h('li', null, '在專案根目錄執行 ', h('code', null, 'python3 -m http.server 8765'), '，再開啟 ', h('code', null, 'http://localhost:8765/dashboard/'), '。'));
      hints.push(h('li', null, '或直接用下方「手動選擇本地 JSON 檔」選取 ', h('code', null, 'runs/se_minimal/se_benchmark_results.json'), '（不受 CORS 限制）。'));
    } else if (err.kind === 'http' || err.kind === 'network' || err.kind === 'timeout') {
      hints.push(h('li', null, '確認伺服器仍在執行，且是從專案根目錄（不是 dashboard/）啟動。'));
      hints.push(h('li', null, '確認檔案存在：', h('code', null, 'runs/se_minimal/se_benchmark_results.json'), '。'));
    } else if (err.kind === 'schema') {
      hints.push(h('li', null, '必要欄位：', REQUIRED_FIELDS.map(function (f, i) { return [i ? '、' : '', h('code', null, f.path)]; }), '。'));
      hints.push(h('li', null, '可選欄位缺漏不會造成錯誤，只會讓對應區塊顯示引導。'));
    } else if (err.kind === 'parse' || err.kind === 'empty' || err.kind === 'not-object') {
      hints.push(h('li', null, '檔案可能在寫入途中被截斷，或不是 se_benchmark 產出的結果檔；請重新匯出後再匯入。'));
    }
    var panel = h('div', { class: 'state-panel', 'data-kind': 'error', role: 'alert' },
      h('div', { class: 'state-panel__icon' }, icon('error')),
      h('h2', null, TITLES[err.kind] || TITLES.unknown),
      h('div', { class: 'reason' },
        h('strong', null, '原因：'), err.message,
        err.details && err.details.length ? h('ul', null, err.details.map(function (d) { return h('li', null, h('code', null, d)); })) : null
      ),
      hints.length ? h('ul', { class: 'hint-list' }, hints) : null,
      stateButtons({ reloadLabel: '重新載入預設資料', allowBack: true }),
      dropzone()
    );
    fill($('#stateView'), panel);
    // 錯誤畫面出現時把焦點移到標題附近，方便鍵盤與螢幕閱讀器
    var main = $('#main');
    if (main && typeof main.focus === 'function') main.focus({ preventScroll: true });
  }

  /* ======================================================================
     七、儀表板總渲染
     ====================================================================== */
  function guard(container, label, fn) {
    try {
      fn();
    } catch (err) {
      console.warn('[dashboard] 區塊渲染失敗：' + label, err);
      fill(container, h('div', { class: 'section-empty section-error' },
        h('p', null, '「' + label + '」無法以這份資料繪製：' + String(err && err.message || err)),
        h('button', { type: 'button', class: 'btn btn--sm', onclick: loadDefault }, '載入預設真實結果')
      ));
    }
  }
  function sectionEmpty(container, title, fieldPath, extra) {
    fill(container, 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, title)),
      h('div', { class: 'section-empty' },
        h('p', null, '這份結果檔沒有 ', h('code', null, fieldPath), '，此區塊無法呈現。', extra || ''),
        h('div', { class: 'state-actions' },
          h('button', { type: 'button', class: 'btn btn--sm btn--primary', onclick: loadDefault }, '載入預設真實結果'),
          h('button', { type: 'button', class: 'btn btn--sm', onclick: openFilePicker }, '選擇其他 JSON')
        )
      )
    );
  }

  function renderDashboard() {
    var m = app.model;
    if (!m) { renderState('empty'); return; }
    var items = m.validation.missingOptional.map(function (f) { return f.path; })
      .concat(m.sea.missingMethods.map(function (x) { return 'exp_se_a.per_round_summary.' + x; }))
      .concat(m.bc.missingMethods.map(function (x) { return 'exp_se_bc.methods_summary.' + x; }))
      .concat(m.quality);
    app.view = items.length ? 'partial' : 'ready';
    fill($('#stateView'));
    $('#dashboard').hidden = false;
    app.renderedW = document.documentElement.clientWidth;
    setSource(m);

    // 部分資料提示條：缺可選欄位、列出但沒有資料的方法、主要指標數值缺漏
    var overview = $('#sec-overview');
    var oldBanner = document.getElementById('partialBanner');
    if (oldBanner) oldBanner.remove();
    if (items.length) {
      var banner = h('div', { class: 'partial-banner', id: 'partialBanner', role: 'status', title: items.join('\n') },
        icon('warn'),
        h('span', null, '部分資料：這份檔案有 ' + items.length + ' 處缺漏（' + items.slice(0, 3).join('、') + (items.length > 3 ? ' 等' : '') + '），缺值以「—」顯示、相關區塊改顯示引導，不會當作 0。'),
        h('button', { type: 'button', class: 'btn btn--sm', onclick: loadDefault }, '載入預設真實結果')
      );
      overview.insertBefore(banner, overview.children[1]);
    }

    guard($('#envCard'), '執行環境', renderEnv);
    guard($('#gateCard'), '硬門禁', renderGateCard);
    guard($('#verdictStrip'), '30 秒判讀', renderVerdicts);
    guard($('#conclusionsCard'), '誠實結論', renderConclusions);
    renderSea();
    renderBc();
    guard($('#provenance'), '資料來源', renderProvenance);
  }

  // 重繪前記下目前聚焦控制項的 data-fk，重繪後放回同一個控制項（避免焦點掉到 <body>）
  function withFocus(fn) {
    var a = document.activeElement;
    var key = a && a.getAttribute ? a.getAttribute('data-fk') : null;
    fn();
    if (!key) return;
    var all = document.querySelectorAll('[data-fk]');
    for (var i = 0; i < all.length; i++) {
      if (all[i].getAttribute('data-fk') === key) {
        try { all[i].focus({ preventScroll: true }); } catch (e) { all[i].focus(); }
        break;
      }
    }
  }
  function renderSea() {
    hideTooltip();
    withFocus(renderSeaInner);
  }
  function renderSeaInner() {
    guard($('#seaCard'), 'SE-a 互動曲線', renderSeaCard);
    guard($('#seaDetail'), 'SE-a 該輪明細', renderSeaDetail);
    guard($('#seaStability'), 'SE-a 全輪穩定度', renderSeaStability);
  }
  function renderBc() {
    hideTooltip();
    withFocus(renderBcInner);
  }
  function renderBcInner() {
    guard($('#sebcToolbar'), 'SE-b/c 工具列', renderBcToolbar);
    guard($('#scatterCard'), '權衡散佈圖', renderScatter);
    guard($('#barCard'), '指標長條圖', renderBar);
    guard($('#methodTableCard'), '方法規格與成本', renderMethodTable);
    guard($('#fourierCard'), '傅立葉防偽焦點', renderFourier);
    guard($('#spectrumCard'), '真實權重頻譜', renderSpectrum);
  }

  /* ---------- 執行環境 ---------- */
  function renderEnv() {
    var meta = app.model.meta;
    var hw = isObj(meta.hardware) ? meta.hardware : {};
    var seeds = isArr(meta.seeds) ? meta.seeds : null;
    var ts = typeof meta.timestamp === 'string' ? new Date(meta.timestamp) : null;
    var tsText = ts && !isNaN(ts.getTime()) ? ts.toLocaleString('zh-TW', { hour12: false }) : '—';
    function kv(k, v, sub) { return h('div', { class: 'kv' }, h('span', { class: 'kv__k' }, k), h('span', { class: 'kv__v' }, v, sub ? h('small', null, ' ' + sub) : null)); }
    fill($('#envCard'), 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '執行環境'), h('span', { class: 'card__hint' }, '來自 meta')),
      h('div', { class: 'env-grid' },
        kv('晶片', hw.chip || '—'),
        kv('記憶體', fmtBytes(hw.memory_bytes)),
        kv('裝置', meta.device || '—', meta.device_requested ? '（要求 ' + meta.device_requested + '）' : ''),
        kv('總耗時', isNum(meta.elapsed_seconds) ? meta.elapsed_seconds.toFixed(2) + ' 秒' : '—'),
        kv('種子', seeds ? String(seeds.length) : '—', seeds ? '[' + seeds.join(', ') + ']' : ''),
        kv('輪次', isNum(meta.rounds) ? String(meta.rounds) : String(app.model.sea.rounds.length)),
        kv('PyTorch', meta.torch_version || '—'),
        kv('Python', meta.python_version || '—'),
        kv('評估模式', meta.evaluation_mode || '—'),
        kv('執行時間', tsText, typeof meta.timestamp === 'string' && /[+-]00:00$|Z$/.test(meta.timestamp) ? '（UTC ' + meta.timestamp.slice(11, 19) + '）' : '')
      )
    );
  }

  /* ---------- 硬門禁卡 ---------- */
  function gateCounts() {
    var gates = app.model.gates;
    var byCat = {};
    GATE_CATS.forEach(function (c) { byCat[c.id] = { total: 0, pass: 0 }; });
    gates.forEach(function (g) { byCat[g.cat].total++; if (g.pass) byCat[g.cat].pass++; });
    var pass = gates.filter(function (g) { return g.pass; }).length;
    return { total: gates.length, pass: pass, byCat: byCat };
  }
  function renderGateCard() {
    var c = gateCounts();
    var allPassFlag = getPath(app.model.raw, 'gates.all_pass');
    var allOk = c.total > 0 && c.pass === c.total;
    var noGates = c.total === 0;
    var flagMismatch = isBool(allPassFlag) && allPassFlag !== allOk;
    var badge = h('button', {
      type: 'button', class: 'gate-badge', 'data-state': noGates ? 'none' : (allOk ? 'pass' : 'fail'),
      'aria-label': '開啟門禁明細：' + c.pass + ' / ' + c.total + ' 項通過',
      onclick: function () { openDrawer('all'); }
    },
      icon(noGates ? 'info' : (allOk ? 'shield' : 'shieldBad'), 'gate-badge__icon'),
      h('span', null,
        h('span', { class: 'gate-badge__big' }, c.pass + ' / ' + c.total),
        h('span', { class: 'gate-badge__small', style: { display: 'block' } }, noGates ? '這份檔案沒有任何硬門禁項目' : (allOk ? '硬門禁全數通過' : (c.total - c.pass) + ' 項硬門禁未通過'))
      ),
      h('span', { class: 'gate-badge__cta' }, '檢視明細 →')
    );
    var cats = GATE_CATS.filter(function (cat) { return c.byCat[cat.id].total > 0; }).map(function (cat) {
      var x = c.byCat[cat.id];
      return h('button', {
        type: 'button', class: 'gate-cat-btn', onclick: function () { openDrawer(cat.id); },
        'aria-label': cat.label + '：' + x.pass + ' / ' + x.total + ' 通過'
      }, h('span', { class: x.pass === x.total ? 'dot-ok' : 'dot-bad' }), cat.label, h('span', { class: 'count' }, x.pass + '/' + x.total));
    });
    var sumCheck = GATE_CATS.reduce(function (acc, cat) { return acc + c.byCat[cat.id].total; }, 0);
    fill($('#gateCard'), 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '硬門禁'), h('span', { class: 'card__hint' }, 'gates.checks 逐項計數')),
      badge,
      h('div', { class: 'gate-cats' }, cats),
      flagMismatch ? h('div', { class: 'callout callout--warn' }, icon('warn'), 'gates.all_pass 旗標（' + allPassFlag + '）與逐項結果不一致，請以逐項明細為準。') : null,
      sumCheck !== c.total ? h('div', { class: 'callout callout--warn' }, icon('warn'), '分類計數合計 ' + sumCheck + ' 與總數 ' + c.total + ' 不符。') : null
    );
  }

  /* ---------- 30 秒判讀（全部由資料計算或引用） ---------- */
  function verdictCard(opts) {
    var tagCls = { signal: 'tag--signal', unproven: 'tag--unproven', boundary: 'tag--boundary', fail: 'tag--fail' }[opts.tone] || 'tag--boundary';
    return h('article', { class: 'verdict', 'data-tone': opts.tone },
      h('div', { class: 'verdict__title' }, opts.title),
      h('div', { class: 'verdict__main' }, opts.main),
      opts.rows && opts.rows.length ? h('div', { class: 'verdict__rows' }, opts.rows.map(function (r) {
        return h('div', { class: 'verdict__row' }, h('span', null, r[0], r[2] ? h('span', { class: 'verdict__sub' }, r[2]) : null), h('span', { class: 'nowrap' }, r[1]));
      })) : null,
      opts.tags.map(function (t) { return h('span', { class: 'tag ' + (t.cls || tagCls) }, t.text); }),
      opts.note ? h('p', { class: 'verdict__note' }, opts.note) : null
    );
  }
  function renderVerdicts() {
    var m = app.model;
    var cards = [];

    // 1) 遞歸 vs 固定（末輪配對差）：數值優先取 seed_runs 配對重算，並與 conclusion_metrics 交叉核對
    if (seaHas(REC) && seaHas(FIX) && m.sea.rounds.length) {
      var R = m.sea.rounds[m.sea.rounds.length - 1];
      var keys = ['new_target_acc', 'old_capability_acc', 'past_edit_retention'];
      var labels = { new_target_acc: 'Δ新目標', old_capability_acc: 'Δ舊能力', past_edit_retention: 'Δ歷史保留' };
      var cmPaired = m.cm && isObj(m.cm.recursive_minus_fixed_last_round_paired_stats) ? m.cm.recursive_minus_fixed_last_round_paired_stats : null;
      var mixedLabels = [], partialLabels = [], zeroLabels = [], cmMismatch = [], srcSet = {};
      var nSeeds = 0;
      var rows = keys.map(function (k) {
        var pr = seaPaired(k, R);
        var ds = dirSummary(pr.diffs);
        var cmS = cmPaired && isObj(cmPaired[k]) ? stat(cmPaired[k]) : null;
        var val, sd, src;
        if (pr.n) { val = pr.mean; sd = pr.std; src = 'seed_runs'; }
        else if (cmS && isNum(cmS.mean)) { val = cmS.mean; sd = cmS.std; src = 'conclusion_metrics'; }
        else { val = diff(seaPoint(REC, k, R, 'agg').v, seaPoint(FIX, k, R, 'agg').v); sd = null; src = 'per_round_summary'; }
        srcSet[src] = true;
        if (pr.n && cmS && isNum(cmS.mean) && Math.abs(cmS.mean - pr.mean) > 1e-7) cmMismatch.push(labels[k]);
        nSeeds = Math.max(nSeeds, pr.n);
        if (ds.kind === 'mixed') mixedLabels.push(labels[k]);
        else if (ds.kind === 'partial') partialLabels.push(labels[k]);
        else if (ds.kind === 'zero') zeroLabels.push(labels[k]);
        var shown = isNum(val) ? fmtPP(val) + (isNum(sd) ? ' ±' + (sd * 100).toFixed(2) : '') : '—（無資料）';
        return [labels[k], shown, pr.n ? '種子方向 ' + signsText(pr.diffs) : null, val];
      });
      var tag, tone;
      if (!nSeeds) { tag = '缺逐種子資料，無法檢查方向'; tone = 'unproven'; }
      else if (mixedLabels.length) { tag = '未證實：' + mixedLabels.join('、') + ' 種子方向相反'; tone = 'unproven'; }
      else if (partialLabels.length) { tag = '未證實：' + partialLabels.join('、') + ' 部分種子持平'; tone = 'unproven'; }
      else if (zeroLabels.length) { tag = '無差異：' + zeroLabels.join('、') + ' 各種子差值皆為 0'; tone = 'unproven'; }
      else if (nSeeds < NMIN_SIGNAL) { tag = '各指標種子同向，但 n=' + nSeeds + ' 過小'; tone = 'unproven'; }
      else { tag = '各指標 ' + nSeeds + '/' + nSeeds + ' 種子同向（n 仍小）'; tone = 'signal'; }
      var tags = [{ text: tag }];
      if (cmMismatch.length) tags.push({ text: '⚠ ' + cmMismatch.join('、') + '：seed_runs 與 conclusion_metrics 不一致', cls: 'tag--fail' });
      cards.push(verdictCard({
        tone: tone,
        title: '遞歸 vs 固定編輯器 · 第 ' + R + ' 輪配對差' + (nSeeds ? '（n=' + nSeeds + '）' : ''),
        main: isNum(rows[0][3]) ? fmtPP(rows[0][3]) + ' 新目標' : '—',
        rows: rows,
        tags: tags,
        note: '推算：各種子「遞歸 − 固定」的平均 ± 母體標準差（來源：' + Object.keys(srcSet).join('、') + '）；正負號依種子順序。'
      }));
    }

    // 2) 新目標最強方法 & 3) 編輯代價
    var bc = m.bc;
    var nBcSeeds = bc.seeds.length;
    if (bc.methods.indexOf('no_edit') >= 0) {
      var cands = bc.methods.filter(function (x) { return x !== 'no_edit'; });
      var best = null;
      cands.forEach(function (x) {
        var v = bcStat(x, 'new_target_acc', 'agg').mean;
        if (isNum(v) && (!best || v > best.v)) best = { m: x, v: v };
      });
      var baseNew = bcStat('no_edit', 'new_target_acc', 'agg').mean;
      var baseOld = bcStat('no_edit', 'old_capability_acc', 'agg').mean;
      if (best) {
        var pr2 = bcPaired(best.m, 'no_edit', 'new_target_acc');
        var ds2 = dirSummary(pr2.diffs);
        var dNew = diff(best.v, baseNew);
        var dOld = diff(bcStat(best.m, 'old_capability_acc', 'agg').mean, baseOld);
        var cmBest = m.cm && typeof m.cm.best_spatial_mean_new_accuracy === 'string' ? m.cm.best_spatial_mean_new_accuracy : null;
        var t2, tone2;
        if (ds2.kind === 'none') { t2 = '缺 exp_se_bc.seed_runs，無法逐種子檢查'; tone2 = 'unproven'; }
        else if (ds2.kind === 'same' && ds2.sign > 0) { t2 = ds2.n + '/' + ds2.n + ' 種子高於不編輯' + (ds2.strong ? '（n=' + ds2.n + '）' : '（n=' + ds2.n + ' 過小）'); tone2 = ds2.strong ? 'signal' : 'unproven'; }
        else if (ds2.kind === 'same') { t2 = '各種子皆低於不編輯'; tone2 = 'unproven'; }
        else { t2 = '未證實：' + ds2.text; tone2 = 'unproven'; }
        var tags2 = [{ text: t2 }];
        if (bc.bp[best.m] && bc.bp[best.m].uses) tags2.push({ text: bc.bpCount === 1 ? '唯一反傳對照' : '使用反傳', cls: 'tag--bp' });
        cards.push(verdictCard({
          tone: tone2,
          title: 'SE-b/c · 新目標準確率最高',
          main: best.m + ' ' + fmtPct(best.v),
          rows: [
            ['相對不編輯（推算）', isNum(dNew) ? fmtPP(dNew) : '—（缺 no_edit 基準）', pr2.n ? '種子方向 ' + signsText(pr2.diffs) : null],
            ['舊能力變化（推算）', isNum(dOld) ? fmtPP(dOld) : '—（缺值）'],
            ['反傳次數（彙總均值）', fmtInt(bcStat(best.m, 'cost.backward_calls', 'agg').mean)]
          ],
          tags: tags2,
          note: '推算＝方法均值 − no_edit 均值（methods_summary）。' + (cmBest ? (cmBest === best.m ? '最高者與 conclusion_metrics.best_spatial_mean_new_accuracy 一致。' : '注意：conclusion_metrics 記載為 ' + cmBest + '。') : '')
        }));
      }
      // 編輯代價：舊能力相對不編輯（缺值的方法不計入）
      var diffsAll = [];
      var means = [];
      var skipped = [];
      cands.forEach(function (x) {
        var d = diff(bcStat(x, 'old_capability_acc', 'agg').mean, baseOld);
        if (isNum(d)) means.push(d); else skipped.push(x);
        diffsAll = diffsAll.concat(bcPaired(x, 'no_edit', 'old_capability_acc').diffs);
      });
      if (means.length || cands.length) {
        var negCount = diffsAll.filter(function (d) { return d < -EPS; }).length;
        var allNeg = diffsAll.length > 0 && negCount === diffsAll.length;
        var t3, tone3;
        if (!diffsAll.length) { t3 = '缺 exp_se_bc.seed_runs，無法逐種子檢查'; tone3 = 'unproven'; }
        else if (allNeg) { t3 = '所有（方法 × 種子）皆下降（' + negCount + '/' + diffsAll.length + '，n=' + nBcSeeds + ' 種子' + (nBcSeeds >= NMIN_SIGNAL ? '' : ' 過小') + '）'; tone3 = nBcSeeds >= NMIN_SIGNAL ? 'signal' : 'unproven'; }
        else { t3 = negCount + '/' + diffsAll.length + '（方法 × 種子）下降，並非全部'; tone3 = 'unproven'; }
        var rows3 = [['編輯方法數（有值／全部）', means.length + ' / ' + cands.length]];
        if (diffsAll.length) rows3.push(['（方法 × 種子）舊能力下降', negCount + ' / ' + diffsAll.length]);
        cards.push(verdictCard({
          tone: tone3,
          title: 'SE-b/c · ' + (bc.budget && isNum(bc.budget.frobenius_norm) ? '寫入範數 ' + bc.budget.frobenius_norm + ' 的' : '') + '舊能力代價',
          main: !means.length ? '—（缺 no_edit 基準）' : (means.length === 1 ? fmtPP(means[0]) : fmtPP(Math.max.apply(null, means)).replace(' pp', '') + ' ～ ' + fmtPP(Math.min.apply(null, means))),
          rows: rows3,
          tags: [{ text: t3 }],
          note: '推算＝各方法舊能力準確率均值 − no_edit 均值。' + (!isNum(baseOld) ? '缺 no_edit 舊能力基準，均值差無法計算。' : (skipped.length ? '缺值未計入：' + skipped.join('、') + '。' : ''))
        }));
      }
    }

    // 4) 傅立葉低頻先驗
    if (['fourier_lowfreq', 'fourier_random_freq', 'fourier_lowfreq_permuted'].every(function (x) { return bc.methods.indexOf(x) >= 0; })) {
      var dLossR = diff(bcStat('fourier_lowfreq', 'loss_reduction', 'agg').mean, bcStat('fourier_random_freq', 'loss_reduction', 'agg').mean);
      var dNewR = diff(bcStat('fourier_lowfreq', 'new_target_acc', 'agg').mean, bcStat('fourier_random_freq', 'new_target_acc', 'agg').mean);
      var dLossP = diff(bcStat('fourier_lowfreq', 'loss_reduction', 'agg').mean, bcStat('fourier_lowfreq_permuted', 'loss_reduction', 'agg').mean);
      var dsLR = dirSummary(bcPaired('fourier_lowfreq', 'fourier_random_freq', 'loss_reduction').diffs);
      var dsNR = dirSummary(bcPaired('fourier_lowfreq', 'fourier_random_freq', 'new_target_acc').diffs);
      var dsLP = dirSummary(bcPaired('fourier_lowfreq', 'fourier_lowfreq_permuted', 'loss_reduction').diffs);
      var t4, tone4 = 'unproven';
      if (!isNum(dLossR) || !isNum(dNewR)) t4 = '未證實：缺值，無法比較';
      else if (dsLR.kind === 'none' || dsNR.kind === 'none') t4 = '缺逐種子資料，無法檢查方向';
      else if ((dLossR > 0) !== (dNewR > 0)) t4 = '未證實：損失與新目標方向相反';
      else if (!dsLR.strong || !dsNR.strong || dsLR.sign !== dsNR.sign) t4 = '未證實：損失 ' + dsLR.text + '；新目標 ' + dsNR.text;
      else { t4 = '兩指標 ' + dsLR.n + '/' + dsLR.n + ' 種子同向'; tone4 = 'signal'; }
      var conf = teacherConf();
      var note4;
      if (!isNum(dLossP)) note4 = '缺置換組資料，無法比較低頻與置換。';
      else if (dLossP > EPS) note4 = '低頻較置換組損失下降多 ' + fmtSigned(dLossP, 4) + '（' + dsLP.text + '）' + (isNum(conf) ? '，須在合成教師預置 ' + fmtPct(conf, 0) + ' 低頻能量的前提下解讀。' : '。');
      else note4 = '低頻未優於置換組（Δ損失下降 ' + fmtSigned(dLossP, 4) + '）。';
      cards.push(verdictCard({
        tone: tone4,
        title: 'SE-c · 低頻基底 vs 隨機頻點',
        main: 'Δ損失下降 ' + fmtSigned(dLossR, 4),
        rows: [
          ['Δ損失下降（推算）', fmtSigned(dLossR, 4), dsLR.n ? '種子方向 ' + signsText(bcPaired('fourier_lowfreq', 'fourier_random_freq', 'loss_reduction').diffs) : null],
          ['Δ新目標（推算）', fmtPP(dNewR), dsNR.n ? '種子方向 ' + signsText(bcPaired('fourier_lowfreq', 'fourier_random_freq', 'new_target_acc').diffs) : null],
          ['低頻 − 置換：Δ損失下降', fmtSigned(dLossP, 4)]
        ],
        tags: [{ text: t4 }].concat(isNum(conf) ? [{ text: '受 ' + fmtPct(conf, 0) + ' 低頻構造前提影響', cls: 'tag--boundary' }] : []),
        note: note4
      }));
    }

    // 5) 真實權重頻譜
    var sp = bc.spectrum;
    var spec = spectrumStats(sp);
    if (spec) {
      cards.push(verdictCard({
        tone: 'boundary',
        title: '真實權重頻譜 · ' + (typeof sp.cache_repository === 'string' ? sp.cache_repository : '模型') + ' 單層',
        main: isNum(spec.ratio) ? spec.ratio.toFixed(2) + '× 白噪聲期望' : '—',
        rows: [
          ['原排列低頻能量占比', fmtSci(spec.eo)],
          ['行列置換後', fmtSci(spec.ep) + (isNum(spec.ratioP) ? '（' + spec.ratioP.toFixed(2) + '×）' : '')],
          ['白噪聲期望 ' + (isNum(spec.dof) ? spec.dof : '?') + '/N（推算）', fmtSci(spec.expct)]
        ],
        tags: [{ text: spec.verdict, cls: spec.verdictCls }],
        note: '判定：比值 ≤ 1 + 3√(2/DOF) 視為與白噪聲相當（未見低頻集中）。僅一層投影矩陣的唯讀診斷，不代表整個模型。'
      }));
    }

    fill($('#verdictStrip'), cards.length ? cards : [h('div', { class: 'card' }, h('p', { class: 'muted' }, '這份資料不足以產生判讀卡。'))]);
  }

  // 真實權重頻譜的共同推算（判讀卡與頻譜卡共用）
  function spectrumStats(sp) {
    if (!isObj(sp)) return null;
    if (sp.status && sp.status !== 'completed') return null;
    var shapeOk = isArr(sp.shape) && sp.shape.length === 2 && isNum(sp.shape[0]) && isNum(sp.shape[1]) && sp.shape[0] > 0 && sp.shape[1] > 0;
    var N = shapeOk ? sp.shape[0] * sp.shape[1] : null;
    var dof = isNum(sp.equal_real_dof) ? sp.equal_real_dof : getPath(sp, 'original.lowfreq.real_dof');
    dof = isNum(dof) && dof > 0 ? dof : null;
    var expct = isNum(dof) && isNum(N) ? dof / N : null;
    var eo = getPath(sp, 'original.lowfreq.energy_fraction');
    var ep = getPath(sp, 'row_column_permuted.lowfreq.energy_fraction');
    eo = isNum(eo) ? eo : null; ep = isNum(ep) ? ep : null;
    var ratio = isNum(eo) && isNum(expct) ? eo / expct : null;
    var ratioP = isNum(ep) && isNum(expct) ? ep / expct : null;
    var band = isNum(dof) ? 1 + 3 * Math.sqrt(2 / dof) : null;
    var verdict, verdictCls;
    if (!isNum(ratio) || !isNum(band)) { verdict = '無法判定（缺 DOF／shape／能量占比）'; verdictCls = 'tag--boundary'; }
    else if (ratio > band) { verdict = '低頻占比高於白噪聲期望（' + ratio.toFixed(2) + '×）'; verdictCls = 'tag--signal'; }
    else { verdict = '未見低頻集中（' + ratio.toFixed(2) + '× ≤ ' + band.toFixed(2) + '×）'; verdictCls = 'tag--boundary'; }
    return { shapeOk: shapeOk, N: N, dof: dof, expct: expct, eo: eo, ep: ep, ratio: ratio, ratioP: ratioP, band: band, verdict: verdict, verdictCls: verdictCls };
  }

  /* ---------- 誠實結論卡 ---------- */
  function classifyConclusion(text) {
    var t = String(text);
    if (/无法推广|無法推廣|无法外推|無法外推|仅覆盖|僅覆蓋|仅适用|僅適用|合成教师|合成教師|预置|預置|cannot|do not establish|not generali[sz]e/i.test(t)) return 'boundary';
    if (/未获证实|未獲證實|未证实|未證實|变号|變號|不显著|不顯著|仅\s*\d+\s*个种子|僅\s*\d+\s*個種子|not (?:yet )?(?:confirmed|established)/i.test(t)) return 'unproven';
    return 'observed';
  }
  function renderConclusions() {
    var m = app.model;
    var card = $('#conclusionsCard');
    if (!m.conclusions && !(m.cm && typeof m.cm.scope === 'string')) {
      sectionEmpty(card, '誠實結論', 'conclusions', '');
      return;
    }
    var cols = {
      observed: { title: '實測數據觀察', items: [] },
      unproven: { title: '未證實／需謹慎解讀', items: [] },
      boundary: { title: '外推邊界與構造前提', items: [] }
    };
    (m.conclusions || []).forEach(function (c, i) {
      cols[classifyConclusion(c)].items.push({ src: 'conclusions[' + i + ']', text: String(c) });
    });
    if (m.cm && typeof m.cm.scope === 'string') cols.boundary.items.push({ src: 'conclusion_metrics.scope', text: m.cm.scope });
    var icons = { observed: 'check', unproven: 'warn', boundary: 'info' };
    fill(card, 
      h('div', { class: 'card__head' },
        h('h3', { class: 'card__title' }, '誠實結論'),
        h('span', { class: 'card__hint' }, '原文逐字呈現；分欄依關鍵詞自動歸類（例：「未获证实」「变号」→ 未證實，「仅覆盖」「无法推广」「预置」→ 邊界）')
      ),
      h('div', { class: 'concl-grid' }, ['observed', 'unproven', 'boundary'].map(function (k) {
        return h('div', { class: 'concl-col', 'data-kind': k },
          h('div', { class: 'concl-col__head' }, icon(icons[k]), cols[k].title, h('span', { class: 'faint num' }, '（' + cols[k].items.length + '）')),
          cols[k].items.length ? cols[k].items.map(function (it) {
            return h('div', { class: 'concl-item' }, h('span', { class: 'concl-item__src' }, it.src), it.text);
          }) : h('div', { class: 'concl-empty' }, '此類沒有結論。')
        );
      }))
    );
  }

  /* ======================================================================
     八、SE-a 互動曲線
     ====================================================================== */
  function segButtons(options, current, onPick, ariaLabel) {
    return h('div', { class: 'seg', role: 'group', 'aria-label': ariaLabel },
      options.map(function (o) {
        return h('button', {
          type: 'button', 'aria-pressed': String(o.value === current), disabled: o.disabled || null, title: o.title || null, 'data-fk': 'seg:' + ariaLabel + ':' + String(o.value),
          onclick: function () { if (o.value !== current) onPick(o.value); }
        }, o.label);
      })
    );
  }
  function switchCtl(label, checked, onChange, disabled, title) {
    var input = h('input', { type: 'checkbox', role: 'switch', disabled: disabled || null, 'data-fk': 'sw:' + label });
    input.checked = !!checked;
    input.addEventListener('change', function () { onChange(input.checked); });
    return h('label', { class: 'switch', title: title || null }, input, label);
  }

  function renderSeaCard() {
    var m = app.model;
    var ui = app.ui.sea;
    var card = $('#seaCard');
    if (!m.sea.methods.length || !m.sea.rounds.length) {
      $('#seaDesc').textContent = '這份檔案沒有可用的 SE-a 逐輪資料。';
      sectionEmpty(card, 'SE-a 互動曲線', 'exp_se_a.per_round_summary', '（沒有可用的方法逐輪資料）');
      return;
    }
    var hasSeeds = m.sea.seeds.length > 0;
    if (!hasSeeds && ui.mode === 'seed') ui.mode = 'agg';
    var metric = SEA_METRICS.filter(function (x) { return x.key === ui.metric; })[0] || SEA_METRICS[0];
    $('#seaDesc').textContent = m.sea.methods.length + ' 組方法第 ' + m.sea.rounds[0] + '–' + m.sea.rounds[m.sea.rounds.length - 1] + ' 輪走勢。滑過節點看該輪精確數值，點擊（或用下方輪次按鈕）鎖定該輪，檢視遞歸減固定的差值與穩定／坍塌條件。';

    var controls = h('div', { class: 'controls' },
      h('div', { class: 'control' }, h('span', { class: 'control__label' }, '指標'),
        segButtons(SEA_METRICS.map(function (x) { return { value: x.key, label: x.label }; }), ui.metric, function (v) { ui.metric = v; renderSea(); }, '切換 SE-a 指標')),
      h('div', { class: 'control' }, h('span', { class: 'control__label' }, '模式'),
        segButtons([
          { value: 'agg', label: '跨種子彙總' },
          { value: 'seed', label: '單一種子', disabled: !hasSeeds, title: hasSeeds ? null : '此檔案缺少 exp_se_a.seed_runs' }
        ], ui.mode, function (v) { ui.mode = v; renderSea(); }, '切換彙總或單一種子'),
        ui.mode === 'seed' ? segButtons(m.sea.seeds.map(function (run, i) { return { value: i, label: seedLabelOf(m.sea.seeds, i) }; }), ui.seedIdx, function (v) { ui.seedIdx = v; renderSea(); }, '選擇種子') : null
      ),
      switchCtl('±std 誤差帶', ui.showStd && ui.mode === 'agg', function (v) { ui.showStd = v; renderSea(); }, ui.mode !== 'agg', ui.mode !== 'agg' ? '單一種子模式沒有標準差' : '顯示跨種子母體標準差'),
      switchCtl('表格檢視', ui.table, function (v) { ui.table = v; renderSea(); })
    );

    var legend = h('div', { class: 'legend', role: 'group', 'aria-label': '方法圖例（點擊顯示／隱藏）' },
      m.sea.methods.map(function (k) {
        var meta = SEA_METHOD_META[k] || {};
        var on = !ui.hidden[k];
        return h('button', {
          type: 'button', class: 'legend-chip', 'aria-pressed': String(on), title: k + (on ? '（點擊隱藏）' : '（點擊顯示）'), 'data-fk': 'sea-leg:' + k,
          onclick: function () {
            ui.hidden[k] = on;
            if (m.sea.methods.every(function (x) { return ui.hidden[x]; })) ui.hidden[k] = false; // 至少保留一條
            renderSea();
          }
        }, h('span', { class: 'legend-swatch' + (meta.dash ? ' legend-swatch--dash' : ''), style: { color: seaColor(k), background: seaColor(k) } }), seaLabel(k));
      }),
      h('span', { class: 'legend-sep', 'aria-hidden': 'true' }),
      seaHas(REC) && seaHas(FIX) ? h('button', {
        type: 'button', class: 'btn btn--sm btn--ghost', onclick: function () {
          m.sea.methods.forEach(function (x) { ui.hidden[x] = !(x === REC || x === FIX); });
          renderSea();
        }
      }, '只看 固定 vs 遞歸') : null,
      h('button', { type: 'button', class: 'btn btn--sm btn--ghost', 'data-fk': 'sea-showall', onclick: function () { ui.hidden = dict(); renderSea(); } }, '全部顯示')
    );

    var wrap = h('div', { class: 'chart-wrap', id: 'seaChartWrap' });
    var roundBar = h('div', { class: 'round-bar', role: 'group', 'aria-label': '選擇輪次' },
      h('span', { class: 'round-bar__label' }, '鎖定輪次'),
      m.sea.rounds.map(function (r) {
        return h('button', {
          type: 'button', class: 'round-btn', 'aria-pressed': String(r === ui.round), 'data-round': String(r), 'data-fk': 'round:' + r,
          'aria-label': '鎖定第 ' + r + ' 輪',
          onclick: function () { selectSeaRound(r); },
          onmouseenter: function (e) { showSeaTooltipAt(r, e.currentTarget); },
          onmouseleave: hideTooltip,
          onfocus: function (e) { showSeaTooltipAt(r, e.currentTarget); },
          onblur: hideTooltip,
          onkeydown: function (e) {
            var idx = m.sea.rounds.indexOf(r);
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
              e.preventDefault();
              var ni = clamp(idx + (e.key === 'ArrowRight' ? 1 : -1), 0, m.sea.rounds.length - 1);
              selectSeaRound(m.sea.rounds[ni], true);
            }
          }
        }, '第 ' + r + ' 輪');
      })
    );

    var foot = h('div', { class: 'chart-foot' },
      h('span', { class: 'note' }, ui.mode === 'agg'
        ? '線＝跨 ' + (m.sea.seeds.length || '?') + ' 種子均值；誤差帶＝母體標準差（' + (m.meta.standard_deviation || 'population') + '）'
        : '單一種子原始數值（' + seedLabelOf(m.sea.seeds, ui.seedIdx) + '），無誤差帶'),
      metric.nullNote ? h('span', { class: 'note' }, icon('info'), '第 1 輪沒有歷史目標：mean/std 為 null、n = 0，圖中留空不繪，並非 0。') : null,
      h('span', { class: 'note' }, '不編輯（虛線）為基準。')
    );

    fill(card, 
      h('div', { class: 'card__head' },
        h('h3', { class: 'card__title' }, metric.label + ' · 第 ' + m.sea.rounds[0] + '–' + m.sea.rounds[m.sea.rounds.length - 1] + ' 輪'),
        h('span', { class: 'card__hint' }, ui.mode === 'agg' ? '跨種子彙總' : seedLabelOf(m.sea.seeds, ui.seedIdx))
      ),
      controls, legend, wrap, roundBar, foot,
      ui.table ? seaTable(metric) : null
    );
    drawSeaChart(wrap, metric);
  }

  function selectSeaRound(r, focusBtn) {
    app.ui.sea.round = r;
    renderSea();
    if (focusBtn) {
      var b = document.querySelector('.round-btn[data-round="' + r + '"]');
      if (b) b.focus();
    }
  }

  function niceStep(range, count) {
    var raw = range / Math.max(1, count);
    var p = Math.pow(10, Math.floor(Math.log10(raw)));
    var f = raw / p;
    var nf = f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10;
    return nf * p;
  }
  function makeTicks(lo, hi, count) {
    if (!isNum(lo) || !isNum(hi) || !(hi > lo)) return { ticks: isNum(lo) ? [lo] : [], step: 1 };
    var step = niceStep(hi - lo, count);
    if (!isNum(step) || step <= 0) return { ticks: [lo, hi], step: hi - lo };
    var out = [];
    var t0 = Math.ceil(lo / step - 1e-9) * step;
    // 以索引產生刻度並設上限，避免步長小於浮點精度時 t += step 停滯
    for (var i = 0; i < 60; i++) {
      var tv = t0 + i * step;
      if (tv > hi + step * 1e-6) break;
      out.push(+tv.toFixed(12));
    }
    return { ticks: out, step: step };
  }
  function niceDomain(lo, hi, count, clampLo, clampHi) {
    // 跨度過小（含 0.3 與 0.1+0.2 這類浮點誤差）視為平坦資料，給固定的 ±0.05 視窗
    if (!(hi > lo) || hi - lo <= 1e-9 * Math.max(1, Math.abs(lo))) { var c = isNum(lo) ? lo : 0; lo = c - 0.05; hi = c + 0.05; }
    var pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    var step = niceStep(hi - lo, count);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step) * step;
    if (clampLo !== undefined) lo = Math.max(clampLo, lo);
    if (clampHi !== undefined) hi = Math.min(clampHi, hi);
    if (!(hi > lo)) { hi = lo + step; if (clampHi !== undefined && hi > clampHi) { hi = clampHi; lo = hi - step; } }
    return [lo, hi];
  }

  function drawSeaChart(wrap, metric) {
    var m = app.model;
    var ui = app.ui.sea;
    var width = Math.max(320, Math.round(wrap.getBoundingClientRect().width) || 800);
    var narrow = width < 640;
    var H = narrow ? 300 : 360;
    var M = { l: 58, r: narrow ? 14 : 136, t: 18, b: 30 };
    var pw = width - M.l - M.r;
    var ph = H - M.t - M.b;
    var rounds = m.sea.rounds;
    var colW = pw / rounds.length;
    var bandOn = ui.mode === 'agg' && ui.showStd;
    var visible = m.sea.methods.filter(function (k) { return !ui.hidden[k]; });

    // 取得各方法序列
    var series = {};
    m.sea.methods.forEach(function (k) {
      series[k] = rounds.map(function (r) { var p = seaPoint(k, metric.key, r, ui.mode, ui.seedIdx); p.round = r; return p; });
    });

    // y 定義域（只納入有效數值）
    var vals = [];
    visible.forEach(function (k) {
      series[k].forEach(function (p) {
        if (!isNum(p.v)) return;
        vals.push(p.v);
        if (bandOn && isNum(p.std)) { vals.push(p.v - p.std); vals.push(p.v + p.std); }
      });
    });
    var dom;
    if (metric.kind === 'acc') {
      dom = vals.length ? niceDomain(Math.min.apply(null, vals), Math.max.apply(null, vals), 5, 0, 1) : [0, 1];
    } else {
      var mx = vals.length ? Math.max.apply(null, vals) : 0;
      dom = mx > 0 ? [0, niceDomain(0, mx, 5)[1]] : [0, 1];
    }
    var yt = makeTicks(dom[0], dom[1], 5);
    function x(r) { return M.l + (rounds.indexOf(r) + 0.5) * colW; }
    function y(v) { return M.t + ph - (v - dom[0]) / (dom[1] - dom[0]) * ph; }

    var svg = s('svg', { viewBox: '0 0 ' + width + ' ' + H, width: width, height: H, role: 'img', 'aria-label': 'SE-a ' + metric.label + ' 折線圖' });
    var gGrid = s('g');
    yt.ticks.forEach(function (t) {
      gGrid.appendChild(s('line', { class: 'gridline', x1: M.l, x2: M.l + pw, y1: y(t), y2: y(t) }));
      gGrid.appendChild(s('text', { x: M.l - 8, y: y(t) + 4, 'text-anchor': 'end', text: metric.kind === 'acc' ? fmtPct(t, yt.step < 0.01 ? 1 : 0) : fmtNum(t, yt.step < 0.1 ? 2 : 1) }));
    });
    svg.appendChild(gGrid);
    svg.appendChild(s('text', { class: 'axis-title', x: M.l, y: 11, text: metric.label + (metric.kind === 'acc' ? '（%）' : '') }));

    // 選定輪次底色
    if (rounds.indexOf(ui.round) >= 0) {
      svg.appendChild(s('rect', { class: 'sel-band', x: x(ui.round) - colW / 2, y: M.t, width: colW, height: ph, rx: 4 }));
    }

    // 無資料輪次（所有可見方法皆為 null）留空並註記
    rounds.forEach(function (r, i) {
      var allNull = visible.every(function (k) { return !isNum(series[k][i].v); });
      if (!allNull) return;
      var cx = x(r);
      svg.appendChild(s('rect', { class: 'null-band', x: cx - colW / 2 + 2, y: M.t, width: colW - 4, height: ph, rx: 4 }));
      var lines = metric.nullNote && i === 0 ? ['第 ' + r + ' 輪', metric.nullNote, 'n = 0 · 留空不繪'] : ['第 ' + r + ' 輪', '無資料', 'n = 0'];
      var tx = s('text', { class: 'null-text', x: cx, y: M.t + ph / 2 - 14, 'text-anchor': 'middle' });
      lines.forEach(function (ln, j) { tx.appendChild(s('tspan', { x: cx, dy: j === 0 ? 0 : 16, text: ln })); });
      svg.appendChild(tx);
    });

    // x 軸
    svg.appendChild(s('line', { class: 'axisline', x1: M.l, x2: M.l + pw, y1: M.t + ph, y2: M.t + ph }));
    rounds.forEach(function (r) {
      svg.appendChild(s('text', { x: x(r), y: M.t + ph + 18, 'text-anchor': 'middle', text: '第 ' + r + ' 輪' }));
    });

    // 誤差帶
    if (bandOn) {
      visible.forEach(function (k) {
        segmentsOf(series[k], function (p) { return isNum(p.v) && isNum(p.std); }).forEach(function (seg) {
          var up = seg.map(function (p) { return x(p.round) + ',' + y(clamp(p.v + p.std, dom[0], dom[1])); });
          var dn = seg.slice().reverse().map(function (p) { return x(p.round) + ',' + y(clamp(p.v - p.std, dom[0], dom[1])); });
          if (seg.length === 1) {
            var p0 = seg[0];
            svg.appendChild(s('rect', { x: x(p0.round) - 5, y: y(clamp(p0.v + p0.std, dom[0], dom[1])), width: 10, height: Math.max(1, y(clamp(p0.v - p0.std, dom[0], dom[1])) - y(clamp(p0.v + p0.std, dom[0], dom[1]))), style: { fill: seaColor(k), 'fill-opacity': 0.1 } }));
          } else {
            svg.appendChild(s('polygon', { points: up.concat(dn).join(' '), style: { fill: seaColor(k), 'fill-opacity': 0.075 } }));
          }
        });
      });
    }

    // 折線與節點（null 斷點留空）
    var gLines = s('g', { 'data-role': 'lines' });
    visible.forEach(function (k) {
      var meta = SEA_METHOD_META[k] || {};
      var g = s('g', { 'data-method': k });
      segmentsOf(series[k], function (p) { return isNum(p.v); }).forEach(function (seg) {
        var d = seg.map(function (p, j) { return (j ? 'L' : 'M') + x(p.round).toFixed(2) + ',' + y(p.v).toFixed(2); }).join(' ');
        g.appendChild(s('path', { d: d, fill: 'none', 'data-method': k, style: { stroke: seaColor(k), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-dasharray': meta.dash || null } }));
      });
      series[k].forEach(function (p) {
        if (!isNum(p.v)) return;
        g.appendChild(s('circle', { class: 'pt-ring', cx: x(p.round), cy: y(p.v), r: p.round === ui.round ? 5.5 : 4, style: { fill: meta.dash ? 'var(--surface)' : seaColor(k), stroke: meta.dash ? seaColor(k) : null, 'stroke-width': meta.dash ? 2 : null } }));
      });
      gLines.appendChild(g);
    });
    svg.appendChild(gLines);

    // 線尾直接標籤（避免碰撞）
    if (!narrow) {
      var labels = [];
      visible.forEach(function (k) {
        var last = null;
        series[k].forEach(function (p) { if (isNum(p.v)) last = p; });
        if (last) labels.push({ k: k, y: y(last.v), y0: y(last.v), x: x(last.round) });
      });
      labels.sort(function (a, b) { return a.y - b.y; });
      for (var i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 15) labels[i].y = labels[i - 1].y + 15;
      var overflow = labels.length ? labels[labels.length - 1].y - (M.t + ph) : 0;
      if (overflow > 0) labels.forEach(function (l) { l.y -= overflow; });
      labels.forEach(function (l) {
        svg.appendChild(s('path', { d: 'M' + (l.x + 7) + ',' + l.y0 + ' L' + (M.l + pw + 2) + ',' + l.y0 + ' L' + (M.l + pw + 8) + ',' + l.y, fill: 'none', style: { stroke: seaColor(l.k), 'stroke-width': 1, 'stroke-opacity': 0.5 } }));
        svg.appendChild(s('text', { class: 'end-label', x: M.l + pw + 12, y: l.y + 4, text: seaLabel(l.k) }));
      });
    }

    // 準星（hover 時更新）
    var cross = s('line', { class: 'crosshair', x1: 0, x2: 0, y1: M.t, y2: M.t + ph, visibility: 'hidden' });
    svg.appendChild(cross);

    // 每一輪一個透明命中區
    rounds.forEach(function (r) {
      var hit = s('rect', { class: 'hit', x: x(r) - colW / 2, y: M.t, width: colW, height: ph, 'data-round': String(r) });
      hit.addEventListener('mousemove', function (e) {
        cross.setAttribute('x1', x(r)); cross.setAttribute('x2', x(r)); cross.setAttribute('visibility', 'visible');
        showTooltip(seaTooltipContent(r, metric), e.clientX, e.clientY);
      });
      hit.addEventListener('mouseleave', function () { cross.setAttribute('visibility', 'hidden'); hideTooltip(); });
      hit.addEventListener('click', function () { selectSeaRound(r); });
      svg.appendChild(hit);
    });

    fill(wrap, svg);
  }

  // 把序列切成連續有效段（遇到 null 斷開）
  function segmentsOf(arr, ok) {
    var segs = [];
    var cur = [];
    arr.forEach(function (p) {
      if (ok(p)) cur.push(p);
      else { if (cur.length) segs.push(cur); cur = []; }
    });
    if (cur.length) segs.push(cur);
    return segs;
  }

  // 遞歸 − 固定：單一種子＝該種子差值；彙總＝seed_runs 配對差的平均與母體標準差（無 seed_runs 時退回 per_round_summary 均值差）
  function seaDeltaAt(metricKey, round) {
    var ui = app.ui.sea;
    if (!(seaHas(REC) && seaHas(FIX))) return null;
    var a = seaPoint(REC, metricKey, round, ui.mode, ui.seedIdx).v;
    var b = seaPoint(FIX, metricKey, round, ui.mode, ui.seedIdx).v;
    var summaryDiff = diff(a, b);
    if (ui.mode !== 'agg') return { mean: summaryDiff, std: null, diffs: null, src: 'seed' };
    var pr = seaPaired(metricKey, round);
    if (pr.n) return { mean: pr.mean, std: pr.std, diffs: pr.diffs, summaryDiff: summaryDiff, src: 'seed_runs' };
    return { mean: summaryDiff, std: null, diffs: null, summaryDiff: summaryDiff, src: 'per_round_summary' };
  }

  function seaTooltipContent(r, metric) {
    var ui = app.ui.sea;
    var m = app.model;
    var visible = m.sea.methods.filter(function (k) { return !ui.hidden[k]; });
    var rows = visible.map(function (k) {
      var p = seaPoint(k, metric.key, r, ui.mode, ui.seedIdx);
      return { k: k, p: p };
    }).sort(function (a, b) {
      var av = isNum(a.p.v) ? a.p.v : -Infinity;
      var bv = isNum(b.p.v) ? b.p.v : -Infinity;
      return bv - av;
    });
    var nodes = [h('div', { class: 'tt-title' }, '第 ' + r + ' 輪 · ' + metric.label + (ui.mode === 'agg' ? '（彙總）' : '（' + seedLabelOf(m.sea.seeds, ui.seedIdx) + '）'))];
    rows.forEach(function (row) {
      var p = row.p;
      var val = isNum(p.v) ? fmtByKind(p.v, metric.kind) + (isNum(p.std) ? ' ' + fmtStdByKind(p.std, metric.kind) : '') : '—（' + (metric.nullNote || '無資料') + '，n=' + (isNum(p.n) ? p.n : 0) + '）';
      nodes.push(h('div', { class: 'tt-row' }, h('span', { class: 'tt-sw', style: { background: seaColor(row.k) } }), h('span', null, seaLabel(row.k)), h('span', { class: 'v' }, val)));
    });
    var d = seaDeltaAt(metric.key, r);
    if (d) {
      nodes.push(h('div', { class: 'tt-div' }));
      nodes.push(h('div', { class: 'tt-row' }, h('span'), h('span', null, '遞歸 − 固定'),
        h('span', { class: 'v' }, isNum(d.mean) ? fmtDeltaByKind(d.mean, metric.kind) + (isNum(d.std) ? '（配對 ' + fmtStdByKind(d.std, metric.kind) + '）' : '') : '—')));
      if (d.diffs) nodes.push(h('div', { class: 'tt-note' }, '各種子方向：' + signsText(d.diffs)));
    }
    nodes.push(h('div', { class: 'tt-note' }, '點擊鎖定此輪，於下方檢視穩定／坍塌條件'));
    return nodes;
  }
  function showSeaTooltipAt(r, anchorEl) {
    var metric = SEA_METRICS.filter(function (x) { return x.key === app.ui.sea.metric; })[0] || SEA_METRICS[0];
    var rect = anchorEl.getBoundingClientRect();
    showTooltip(seaTooltipContent(r, metric), rect.left + rect.width / 2, rect.top - 8, true, anchorEl);
  }

  function seaTable(metric) {
    var m = app.model;
    var ui = app.ui.sea;
    return h('div', { class: 'table-wrap', style: { 'margin-top': '12px' } },
      h('table', { class: 'data', 'aria-label': 'SE-a ' + metric.label + ' 表格檢視' },
        h('thead', null, h('tr', null, h('th', null, '方法'), m.sea.rounds.map(function (r) { return h('th', null, '第 ' + r + ' 輪'); }))),
        h('tbody', null, m.sea.methods.map(function (k) {
          return h('tr', null,
            h('td', null, h('span', { class: 'm-name' }, h('span', { class: 'm-sw', style: { background: seaColor(k) } }), seaLabel(k)), h('span', { class: 'sub mono' }, k)),
            m.sea.rounds.map(function (r) {
              var p = seaPoint(k, metric.key, r, ui.mode, ui.seedIdx);
              return h('td', { title: isNum(p.v) ? null : 'n = ' + (isNum(p.n) ? p.n : 0) },
                isNum(p.v) ? fmtByKind(p.v, metric.kind) : h('span', { class: 'na' }, '—（n=0）'),
                isNum(p.std) ? h('span', { class: 'sub' }, fmtStdByKind(p.std, metric.kind)) : null);
            })
          );
        }))
      )
    );
  }

  /* ---------- SE-a 該輪明細 ---------- */
  function evalRules(row, t) {
    var ret = row.past_edit_retention;
    var hasPrior = isNum(ret);
    var st = [
      { label: '舊能力下降 ' + fmtNum(row.old_capability_drop, 3) + ' ≤ ' + t.stable.oldDropMax, ok: isNum(row.old_capability_drop) && row.old_capability_drop <= t.stable.oldDropMax },
      { label: '新目標 ' + fmtNum(row.new_target_acc, 3) + ' ≥ ' + t.stable.newMin, ok: isNum(row.new_target_acc) && row.new_target_acc >= t.stable.newMin },
      hasPrior ? { label: '歷史保留 ' + fmtNum(ret, 3) + ' ≥ ' + t.stable.priorMin, ok: ret >= t.stable.priorMin } : { label: '歷史保留：無歷史目標，略過', ok: null }
    ];
    var co = [
      { label: '舊能力 ' + fmtNum(row.old_capability_acc, 3) + ' < ' + t.collapse.oldBelow, hit: isNum(row.old_capability_acc) && row.old_capability_acc < t.collapse.oldBelow },
      { label: '新目標 ' + fmtNum(row.new_target_acc, 3) + ' < ' + t.collapse.newBelow, hit: isNum(row.new_target_acc) && row.new_target_acc < t.collapse.newBelow },
      hasPrior ? { label: '歷史保留 ' + fmtNum(ret, 3) + ' < ' + t.collapse.priorBelow, hit: ret < t.collapse.priorBelow } : { label: '歷史保留：無歷史目標，略過', hit: null }
    ];
    var stable = st.every(function (c) { return c.ok !== false; });
    var collapse = co.some(function (c) { return c.hit === true; });
    return { st: st, co: co, stable: stable, collapse: collapse };
  }

  function renderSeaDetail() {
    var m = app.model;
    var ui = app.ui.sea;
    var card = $('#seaDetail');
    if (!m.sea.methods.length || !m.sea.rounds.length) { fill(card); return; }
    var r = m.sea.rounds.indexOf(ui.round) >= 0 ? ui.round : m.sea.rounds[m.sea.rounds.length - 1];
    var cols = SEA_METRICS.concat([{ key: 'old_capability_drop', label: '舊能力下降', kind: 'pp', better: 'down' }]);
    var seedMode = ui.mode === 'seed';
    var run = seedMode ? m.sea.seeds[ui.seedIdx] : null;

    var rows = m.sea.methods.map(function (k) {
      var tds = cols.map(function (c) {
        var p = seaPoint(k, c.key, r, ui.mode, ui.seedIdx);
        return h('td', null, isNum(p.v) ? fmtByKind(p.v, c.kind) : h('span', { class: 'na' }, '—'), isNum(p.std) ? h('span', { class: 'sub' }, fmtStdByKind(p.std, c.kind)) : null);
      });
      var stCell, coCell;
      if (seedMode) {
        var row = run ? findRound(run.methods[k], r) : null;
        stCell = h('td', null, row && isBool(row.stable) ? okMark(row.stable) : h('span', { class: 'na' }, '—'));
        coCell = h('td', null, row && isBool(row.collapse) ? h('span', { class: row.collapse ? 'no' : 'ok' }, row.collapse ? '坍塌' : '否') : h('span', { class: 'na' }, '—'));
      } else {
        var sr = findRound(m.sea.prs[k], r);
        var sst = stat(sr && sr.stable);
        var sco = stat(sr && sr.collapse);
        stCell = h('td', { title: '推算：stable.mean × n' }, isNum(sst.mean) && isNum(sst.n) ? Math.round(sst.mean * sst.n) + '/' + sst.n + ' 種子' : '—');
        coCell = h('td', { title: '推算：collapse.mean × n' }, isNum(sco.mean) && isNum(sco.n) ? h('span', { class: sco.mean > 0 ? 'no' : '' }, Math.round(sco.mean * sco.n) + '/' + sco.n + ' 種子') : '—');
      }
      return h('tr', { class: (k === REC || k === FIX) ? 'row-hl' : null },
        h('td', null, h('span', { class: 'm-name' }, h('span', { class: 'm-sw', style: { background: seaColor(k) } }), seaLabel(k)), h('span', { class: 'sub mono' }, k)),
        tds, stCell, coCell);
    });

    // 遞歸 − 固定 差值列
    var deltaRow = null;
    if (seaHas(REC) && seaHas(FIX)) {
      deltaRow = h('tr', { class: 'row-delta' },
        h('td', null, '遞歸 − 固定', h('span', { class: 'sub' }, seedMode ? '單一種子差值' : '配對差 ±std · 各種子方向')),
        cols.map(function (c) {
          var d = seaDeltaAt(c.key, r);
          if (!d || !isNum(d.mean)) return h('td', null, h('span', { class: 'na' }, '—'));
          // 依指標方向著色：舊能力下降越低越好；漂移類不著色
          var good = c.better === 'down' ? d.mean < -EPS : (c.better === 'up' ? d.mean > EPS : false);
          var bad = c.better === 'down' ? d.mean > EPS : (c.better === 'up' ? d.mean < -EPS : false);
          return h('td', { class: good ? 'pos' : (bad ? 'neg' : null), title: d.src === 'seed_runs' ? '推算：seed_runs 配對差平均 ± 母體標準差' : (d.src === 'per_round_summary' ? '推算：per_round_summary 均值差' : '推算：該種子差值') },
            fmtDeltaByKind(d.mean, c.kind),
            isNum(d.std) ? h('span', { class: 'sub' }, fmtStdByKind(d.std, c.kind) + (d.diffs ? ' · ' + signsText(d.diffs) : '')) : null);
        }),
        h('td', null, ''), h('td', null, ''));
    }

    // 交叉核對（彙總模式）：seed_runs 配對平均 vs per_round_summary 均值差；末輪再比 conclusion_metrics
    var cross = null;
    var lastR = m.sea.rounds[m.sea.rounds.length - 1];
    var cmPaired = m.cm && isObj(m.cm.recursive_minus_fixed_last_round_paired_stats) ? m.cm.recursive_minus_fixed_last_round_paired_stats : null;
    if (!seedMode && seaHas(REC) && seaHas(FIX)) {
      var mismSummary = [], mismCm = [], checkedCm = 0, checkedSummary = 0;
      cols.forEach(function (c) {
        var d = seaDeltaAt(c.key, r);
        if (!d || d.src !== 'seed_runs') return;
        if (isNum(d.summaryDiff)) { checkedSummary++; if (Math.abs(d.summaryDiff - d.mean) > 1e-7) mismSummary.push(c.label); }
        if (r === lastR && cmPaired && isObj(cmPaired[c.key])) {
          var cs = stat(cmPaired[c.key]);
          if (isNum(cs.mean)) {
            checkedCm++;
            if (Math.abs(cs.mean - d.mean) > 1e-7 || (isNum(cs.std) && isNum(d.std) && Math.abs(cs.std - d.std) > 1e-7)) mismCm.push(c.label);
          }
        }
      });
      var msgs = [];
      if (mismSummary.length) msgs.push('seed_runs 配對平均與 per_round_summary 均值差不一致：' + mismSummary.join('、'));
      if (mismCm.length) msgs.push('與 conclusion_metrics.recursive_minus_fixed_last_round_paired_stats 不一致：' + mismCm.join('、'));
      if (msgs.length) cross = h('div', { class: 'callout callout--warn' }, icon('warn'), msgs.join('；'));
      else if (checkedSummary || checkedCm) cross = h('div', { class: 'callout callout--ok' }, icon('check'),
        '差值列的平均與標準差由 seed_runs 配對重算' + (checkedSummary ? '；與 per_round_summary 均值差一致（' + checkedSummary + ' 項）' : '') + (checkedCm ? '；與 conclusion_metrics.recursive_minus_fixed_last_round_paired_stats 一致（' + checkedCm + ' 項，誤差 < 1e-7）' : '') + '。');
    }

    // 穩定／坍塌條件
    var t = m.sea.thresholds;
    var condBlock;
    if (!m.sea.def) {
      condBlock = h('div', { class: 'callout' }, icon('info'), '這份檔案沒有 exp_se_a.stability_definition，僅顯示資料中的穩定／坍塌旗標。');
    } else if (!seedMode || !t || !run) {
      condBlock = h('div', null,
        h('ul', { class: 'cond-list' },
          h('li', null, h('b', null, '穩定（stable）'), m.sea.def.stable ? safeStr(m.sea.def.stable) : '—'),
          h('li', null, h('b', null, '坍塌（collapse）'), m.sea.def.collapse ? safeStr(m.sea.def.collapse) : '—'),
          m.sea.def.prior_target_empty ? h('li', null, h('b', null, '第 1 輪'), safeStr(m.sea.def.prior_target_empty)) : null
        ),
        h('div', { class: 'callout' }, icon('info'), seedMode ? '無法解析門檻數值，僅顯示原文定義。' : '切換到「單一種子」可逐條核對每個方法在此輪是否滿足條件。')
      );
    } else {
      var mismatch = [];
      condBlock = h('ul', { class: 'cond-list' }, m.sea.methods.map(function (k) {
        var row = findRound(run.methods[k], r);
        if (!row) return h('li', null, h('b', null, seaLabel(k)), '此種子沒有本輪資料');
        var ev = evalRules(row, t);
        if ((isBool(row.stable) && row.stable !== ev.stable) || (isBool(row.collapse) && row.collapse !== ev.collapse)) mismatch.push(k);
        return h('li', null,
          h('b', null, seaLabel(k) + '：' + (ev.stable ? '穩定' : '不穩定') + ' · ' + (ev.collapse ? '坍塌' : '未坍塌')),
          h('div', null, '穩定條件（須全部成立）：', ev.st.map(function (c, i) { return [i ? '；' : '', c.ok === null ? '— ' : (c.ok ? h('span', { class: 'ok' }, '✓ ') : h('span', { class: 'no' }, '✗ ')), c.label]; })),
          h('div', null, '坍塌條件（任一觸發即坍塌）：', ev.co.map(function (c, i) { return [i ? '；' : '', c.hit === null ? '— ' : (c.hit ? h('span', { class: 'no' }, '觸發 ') : h('span', { class: 'faint' }, '未觸發 ')), c.label]; }))
        );
      }));
      condBlock = h('div', null, condBlock, mismatch.length
        ? h('div', { class: 'callout callout--warn' }, icon('warn'), '依定義重算的結果與資料旗標不一致：' + mismatch.join('、'))
        : h('div', { class: 'callout callout--ok' }, icon('check'), '依 stability_definition 門檻重算，與資料中的 stable／collapse 旗標一致。'));
    }

    fill(card, 
      h('div', { class: 'card__head' },
        h('h3', { class: 'card__title' }, '第 ' + r + ' 輪明細 · ' + (seedMode ? seedLabelOf(m.sea.seeds, ui.seedIdx) : '跨種子彙總')),
        h('span', { class: 'card__hint' }, '準確率與舊能力下降以百分點（pp）表示差值；漂移類為 L2 原值；綠＝對遞歸有利、紅＝不利、漂移不著色')
      ),
      h('div', { class: 'table-wrap' },
        h('table', { class: 'data' },
          h('thead', null, h('tr', null, h('th', null, '方法'), cols.map(function (c) { return h('th', null, c.label); }), h('th', null, '穩定'), h('th', null, '坍塌'))),
          h('tbody', null, rows, deltaRow)
        )
      ),
      cross,
      h('h4', { class: 'eyebrow', style: { 'margin-top': '14px' } }, '穩定／坍塌條件'),
      condBlock
    );
  }

  /* ---------- SE-a 全輪穩定度 ---------- */
  function renderSeaStability() {
    var m = app.model;
    var card = $('#seaStability');
    if (!m.sea.final) { sectionEmpty(card, '全輪穩定度', 'exp_se_a.final_summary'); return; }
    var rows = m.sea.methods.map(function (k) {
      var a = getPath(m.sea.final[k], 'all_round_stability');
      if (!isObj(a) || !isNum(a.total_rounds) || a.total_rounds <= 0) {
        return h('div', { class: 'stab-row' }, h('span', null, seaLabel(k)), h('span', { class: 'na' }, '無 all_round_stability'), h('span'));
      }
      var st = isNum(a.stable_rounds) ? a.stable_rounds : null;
      var co = isNum(a.collapsed_rounds) ? a.collapsed_rounds : null;
      var mid = isNum(st) && isNum(co) ? Math.max(0, a.total_rounds - st - co) : null;
      var pct = function (n) { return (n / a.total_rounds * 100) + '%'; };
      var fmtC = function (n) { return isNum(n) ? String(n) : '—'; };
      return h('div', { class: 'stab-row', title: k + '：穩定 ' + fmtC(st) + '、坍塌 ' + fmtC(co) + '、其餘 ' + fmtC(mid) + '（共 ' + a.total_rounds + ' 個種子×輪次）' },
        h('span', { class: 'm-name' }, h('span', { class: 'm-sw', style: { background: seaColor(k) } }), seaLabel(k)),
        h('div', { class: 'stab-bar', role: 'img', 'aria-label': seaLabel(k) + ' 穩定 ' + fmtC(st) + '，坍塌 ' + fmtC(co) + '，共 ' + a.total_rounds },
          st ? h('span', { class: 's-stable', style: { width: pct(st) } }) : null,
          mid ? h('span', { class: 's-mid', style: { width: pct(mid) } }) : null,
          co ? h('span', { class: 's-coll', style: { width: pct(co) } }) : null),
        h('span', { class: 'stab-num' }, '穩 ' + fmtC(st) + ' · 塌 ' + fmtC(co) + ' / ' + a.total_rounds)
      );
    });
    fill(card, 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '全輪穩定度'), h('span', { class: 'card__hint' }, 'final_summary.*.all_round_stability（種子 × 輪次）')),
      rows,
      h('div', { class: 'stab-legend' },
        h('span', null, h('i', { style: { background: 'var(--good)' } }), '穩定'),
        h('span', null, h('i', { style: { background: 'var(--border-strong)' } }), '兩者皆非'),
        h('span', null, h('i', { style: { background: 'var(--bad)' } }), '坍塌')),
      (function () {
        var ar = getPath(m.sea.final[REC], 'all_round_stability');
        var af = getPath(m.sea.final[FIX], 'all_round_stability');
        var okNums = isObj(ar) && isObj(af) && [ar.stable_rounds, ar.collapsed_rounds, af.stable_rounds, af.collapsed_rounds, ar.total_rounds].every(isNum);
        if (!okNums) return h('p', { class: 'faint', style: { 'margin-top': '8px', 'font-size': '12px' } }, '穩定與坍塌採 stability_definition 的門檻。');
        return h('p', { class: 'faint', style: { 'margin-top': '8px', 'font-size': '12px' } },
          '穩定與坍塌採 stability_definition 的門檻。遞歸自編輯穩定 ' + ar.stable_rounds + '、坍塌 ' + ar.collapsed_rounds + '；固定編輯器序列穩定 ' + af.stable_rounds + '、坍塌 ' + af.collapsed_rounds + '（各 ' + ar.total_rounds + ' 個種子×輪次）。');
      })()
    );
  }

  /* ======================================================================
     九、SE-b/c
     ====================================================================== */
  // 合成教師設定的低頻能量占比（protocol_by_seed[0].teacher_prior）；缺漏回傳 null
  function teacherConf() {
    var p = app.model && app.model.bc.protocol[0];
    var v = p && isObj(p.teacher_prior) ? p.teacher_prior.configured_low_frequency_energy_fraction : null;
    return isNum(v) ? v : null;
  }
  function bcSeedOptions() {
    var m = app.model;
    var opts = [{ value: 'agg', label: '跨種子彙總' }];
    m.bc.seeds.forEach(function (run, i) { opts.push({ value: i, label: seedLabelOf(m.bc.seeds, i) }); });
    return opts;
  }
  function renderBcToolbar() {
    var m = app.model;
    var ui = app.ui.bc;
    // 區塊說明依資料生成（反傳方法不寫死）
    var bpList = m.bc.methods.filter(function (k) { return m.bc.bp[k].uses; });
    // 列在 exp_se_bc.methods 但沒有彙總資料的方法：一併說明，並依 meta.backprop_flags 指出其中是否有反傳方法
    var flagsAll = getPath(m.raw, 'meta.backprop_flags.se_bc');
    var missBp = m.bc.missingMethods.filter(function (k) {
      var f = isObj(flagsAll) && Object.prototype.hasOwnProperty.call(flagsAll, k) ? flagsAll[k] : null;
      return isObj(f) && (f.base_model_backprop === true || f.adapter_backprop_through_frozen_base === true);
    });
    fill($('#sebcDesc'), '同一自由度與同一寫入範數下比較 ' + m.bc.methods.length + ' 組方法。',
      bpList.length === 1 ? h('strong', null, bpList[0] + ' 是唯一對凍結底座做反傳的對照組') : (bpList.length ? h('strong', null, '使用反傳：' + bpList.join('、')) : '有資料的方法皆不反傳'),
      bpList.length ? '，其餘皆為黑盒查詢。' : '。',
      m.bc.missingMethods.length ? h('span', { class: 'neg' }, ' 另有 ' + m.bc.missingMethods.length + ' 個列出但缺彙總資料的方法：' + m.bc.missingMethods.join('、') + (missBp.length ? '（其中 ' + missBp.join('、') + ' 依旗標為反傳方法）' : '') + '。') : null);
    var b = m.bc.budget;
    var pills = [];
    if (b) {
      if (isArr(b.matrix_shape)) pills.push(['矩陣', b.matrix_shape.join('×')]);
      if (isNum(b.rank)) pills.push(['秩', b.rank]);
      if (isNum(b.parameter_dof)) pills.push(['參數 DOF', b.parameter_dof]);
      if (isNum(b.fixed_norm_dof)) pills.push(['固定範數 DOF', b.fixed_norm_dof]);
      if (isNum(b.frobenius_norm)) pills.push(['寫入範數', b.frobenius_norm]);
      if (isNum(b.support_queries_per_edit)) pills.push(['每次編輯前向查詢', b.support_queries_per_edit]);
      if (isNum(b.evaluation_examples_per_target)) pills.push(['評估樣本／目標', b.evaluation_examples_per_target]);
    }
    fill($('#sebcToolbar'), 
      h('div', { class: 'control' }, h('span', { class: 'control__label' }, '種子'),
        segButtons(bcSeedOptions(), ui.seed, function (v) { ui.seed = v; renderBc(); }, '選擇 SE-b/c 種子')),
      pills.length ? h('div', { class: 'budget-pills', 'aria-label': '預算設定（exp_se_bc.budget）' }, pills.map(function (p) { return h('span', { class: 'pill' }, p[0], h('b', null, String(p[1]))); }))
        : h('span', { class: 'faint' }, '缺少 exp_se_bc.budget'),
      ui.focus ? h('button', { type: 'button', class: 'btn btn--sm', onclick: function () { ui.focus = null; renderBc(); } }, '取消聚焦 ' + ui.focus) : null
    );
  }

  function shapePath(shape, cx, cy, r) {
    switch (shape) {
      case 'square': return 'M' + (cx - r) + ',' + (cy - r) + 'h' + 2 * r + 'v' + 2 * r + 'h' + (-2 * r) + 'Z';
      case 'diamond': return 'M' + cx + ',' + (cy - r * 1.35) + 'L' + (cx + r * 1.35) + ',' + cy + 'L' + cx + ',' + (cy + r * 1.35) + 'L' + (cx - r * 1.35) + ',' + cy + 'Z';
      case 'triUp': return 'M' + cx + ',' + (cy - r * 1.3) + 'L' + (cx + r * 1.2) + ',' + (cy + r * 0.9) + 'L' + (cx - r * 1.2) + ',' + (cy + r * 0.9) + 'Z';
      case 'triDown': return 'M' + cx + ',' + (cy + r * 1.3) + 'L' + (cx + r * 1.2) + ',' + (cy - r * 0.9) + 'L' + (cx - r * 1.2) + ',' + (cy - r * 0.9) + 'Z';
      default: return 'M' + (cx - r) + ',' + cy + 'a' + r + ',' + r + ' 0 1,0 ' + 2 * r + ',0a' + r + ',' + r + ' 0 1,0 ' + (-2 * r) + ',0';
    }
  }
  function marker(m, cx, cy, r) {
    var meta = bcMeta(m);
    return s('path', {
      d: shapePath(meta.shape, cx, cy, r),
      style: {
        fill: meta.hollow ? 'var(--surface)' : bcColor(m),
        stroke: meta.hollow ? bcColor(m) : 'var(--surface)',
        'stroke-width': meta.hollow ? 2 : 1.5
      }
    });
  }
  function miniMarker(m) {
    var svgEl = s('svg', { viewBox: '0 0 16 16', width: 14, height: 14, 'aria-hidden': 'true' });
    svgEl.appendChild(marker(m, 8, 8, 4.6));
    return svgEl;
  }

  function bcTooltip(m) {
    var ui = app.ui.bc;
    var bp = app.model.bc.bp[m];
    var nodes = [h('div', { class: 'tt-title' }, m + ' · ' + bcMeta(m).zh)];
    BC_METRICS.forEach(function (met) {
      var st = bcStat(m, met.key, ui.seed);
      nodes.push(h('div', { class: 'tt-row' }, h('span'), h('span', null, met.label), h('span', { class: 'v' }, fmtByKind(st.mean, met.kind) + (isNum(st.std) ? ' ' + fmtStdByKind(st.std, met.kind) : ''))));
    });
    nodes.push(h('div', { class: 'tt-div' }));
    [['參數 DOF', 'parameter_dof', 0], ['實際寫入範數', 'actual_delta_norm', 6], ['前向查詢次數', 'cost.support_forward_calls', 0], ['反傳次數', 'cost.backward_calls', 0]].forEach(function (x) {
      var st = bcStat(m, x[1], ui.seed);
      nodes.push(h('div', { class: 'tt-row' }, h('span'), h('span', null, x[0]), h('span', { class: 'v' }, x[2] ? fmtNum(st.mean, x[2]) : fmtInt(st.mean))));
    });
    nodes.push(h('div', { class: 'tt-note' }, bp && bp.uses ? '使用反傳（' + bp.source + '）' : '黑盒：不對底座反傳'));
    nodes.push(h('div', { class: 'tt-note' }, '點擊可在兩圖與規格表中聚焦此方法'));
    return nodes;
  }
  function toggleBcFocus(m) {
    app.ui.bc.focus = app.ui.bc.focus === m ? null : m;
    renderBc();
  }

  // 散佈圖註腳（推算）：實際數出有多少編輯方法落在不編輯基準左側
  function scatterSideNote(methods, seedSel) {
    var base = bcStat('no_edit', 'old_capability_acc', seedSel).mean;
    if (methods.indexOf('no_edit') < 0 || !isNum(base)) return h('span', { class: 'note' }, '右上方＝兩項皆優於基準；這份資料沒有 no_edit 舊能力基準，無法判斷左右。');
    var eds = methods.filter(function (k) { return k !== 'no_edit' && isNum(bcStat(k, 'old_capability_acc', seedSel).mean); });
    var left = eds.filter(function (k) { return bcStat(k, 'old_capability_acc', seedSel).mean < base - EPS; }).length;
    return h('span', { class: 'note' }, '右上方＝兩項皆優於不編輯；' + (left === eds.length && eds.length ? '全部 ' : '') + left + '/' + eds.length + ' 個編輯方法落在基準左側（舊能力下降，推算）。');
  }

  /* ---------- 權衡散佈圖 ---------- */
  function renderScatter() {
    var m = app.model;
    var ui = app.ui.bc;
    var card = $('#scatterCard');
    var methods = m.bc.methods;
    var errOn = ui.seed === 'agg' && ui.showErr;
    var wrap = h('div', { class: 'chart-wrap' });
    fill(card, 
      h('div', { class: 'card__head' },
        h('h3', { class: 'card__title' }, '新目標準確率 vs 舊能力保留'),
        switchCtl('±std 誤差線', errOn, function (v) { ui.showErr = v; renderBc(); }, ui.seed !== 'agg', ui.seed !== 'agg' ? '單一種子沒有標準差' : null)
      ),
      wrap,
      h('div', { class: 'legend', role: 'group', 'aria-label': '方法清單（點擊聚焦）', style: { 'margin-top': '8px' } },
        methods.map(function (k) {
          return h('button', {
            type: 'button', class: 'legend-chip', 'aria-pressed': String(!ui.focus || ui.focus === k), title: bcMeta(k).zh, 'data-fk': 'bc-leg:' + k,
            onclick: function () { toggleBcFocus(k); },
            onmouseenter: function (e) { var r = e.currentTarget.getBoundingClientRect(); showTooltip(bcTooltip(k), r.left + r.width / 2, r.top - 6, true); },
            onmouseleave: hideTooltip,
            onfocus: function (e) { showTooltipAt(bcTooltip(k), e.currentTarget); },
            onblur: hideTooltip
          }, miniMarker(k), h('span', { class: 'mono', style: { 'font-size': '11.5px' } }, k), m.bc.bp[k] && m.bc.bp[k].uses ? h('span', { class: 'tag tag--bp' }, '反傳') : null);
        })
      ),
      h('div', { class: 'chart-foot' },
        h('span', { class: 'note' }, '顏色＝方法家族（灰：基準、綠：隨機空間、橘：SE-b 低秩、藍：SE-c 傅立葉），形狀區分家族內方法；虛線十字＝不編輯基準。'),
        scatterSideNote(methods, ui.seed)
      )
    );

    var width = Math.max(300, Math.round(wrap.getBoundingClientRect().width) || 560);
    var H = Math.round(clamp(width * 0.68, 300, 420));
    var M = { l: 56, r: 16, t: 16, b: 40 };
    var pw = width - M.l - M.r;
    var ph = H - M.t - M.b;
    var pts = methods.map(function (k) {
      return { k: k, x: bcStat(k, 'old_capability_acc', ui.seed), y: bcStat(k, 'new_target_acc', ui.seed) };
    }).filter(function (p) { return isNum(p.x.mean) && isNum(p.y.mean); });
    if (!pts.length) { fill(wrap, h('p', { class: 'muted' }, '沒有可繪製的數值。')); return; }
    var xs = [], ys = [];
    pts.forEach(function (p) {
      xs.push(p.x.mean); ys.push(p.y.mean);
      if (errOn && isNum(p.x.std)) { xs.push(p.x.mean - p.x.std, p.x.mean + p.x.std); }
      if (errOn && isNum(p.y.std)) { ys.push(p.y.mean - p.y.std, p.y.mean + p.y.std); }
    });
    var xd = niceDomain(Math.min.apply(null, xs), Math.max.apply(null, xs), 5, 0, 1.0);
    var yd = niceDomain(Math.min.apply(null, ys), Math.max.apply(null, ys), 5, 0, 1.0);
    function X(v) { return M.l + (v - xd[0]) / (xd[1] - xd[0]) * pw; }
    function Y(v) { return M.t + ph - (v - yd[0]) / (yd[1] - yd[0]) * ph; }
    var svg = s('svg', { viewBox: '0 0 ' + width + ' ' + H, width: width, height: H, role: 'img', 'aria-label': '新目標準確率對舊能力保留的散佈圖' });
    var xt = makeTicks(xd[0], xd[1], 5), yt = makeTicks(yd[0], yd[1], 5);
    xt.ticks.forEach(function (t) {
      svg.appendChild(s('line', { class: 'gridline', x1: X(t), x2: X(t), y1: M.t, y2: M.t + ph }));
      svg.appendChild(s('text', { x: X(t), y: M.t + ph + 16, 'text-anchor': 'middle', text: fmtPct(t, xt.step < 0.01 ? 1 : 0) }));
    });
    yt.ticks.forEach(function (t) {
      svg.appendChild(s('line', { class: 'gridline', x1: M.l, x2: M.l + pw, y1: Y(t), y2: Y(t) }));
      svg.appendChild(s('text', { x: M.l - 8, y: Y(t) + 4, 'text-anchor': 'end', text: fmtPct(t, yt.step < 0.01 ? 1 : 0) }));
    });
    svg.appendChild(s('line', { class: 'axisline', x1: M.l, x2: M.l + pw, y1: M.t + ph, y2: M.t + ph }));
    svg.appendChild(s('text', { class: 'axis-title', x: M.l + pw, y: H - 4, 'text-anchor': 'end', text: '舊能力保留（old_capability_acc）→' }));
    svg.appendChild(s('text', { class: 'axis-title', x: M.l, y: 10, text: '↑ 新目標準確率（new_target_acc）' }));

    // 不編輯基準十字
    var base = pts.filter(function (p) { return p.k === 'no_edit'; })[0];
    if (base) {
      svg.appendChild(s('line', { class: 'ref-line', x1: X(base.x.mean), x2: X(base.x.mean), y1: M.t, y2: M.t + ph }));
      svg.appendChild(s('line', { class: 'ref-line', x1: M.l, x2: M.l + pw, y1: Y(base.y.mean), y2: Y(base.y.mean) }));
    }

    // 誤差線
    if (errOn) {
      pts.forEach(function (p) {
        var g = s('g', { 'data-method': p.k, style: { opacity: ui.focus && ui.focus !== p.k ? 0.12 : 0.5 } });
        if (isNum(p.x.std) && p.x.std > 0) g.appendChild(s('line', { x1: X(clamp(p.x.mean - p.x.std, xd[0], xd[1])), x2: X(clamp(p.x.mean + p.x.std, xd[0], xd[1])), y1: Y(p.y.mean), y2: Y(p.y.mean), style: { stroke: bcColor(p.k), 'stroke-width': 1.5 } }));
        if (isNum(p.y.std) && p.y.std > 0) g.appendChild(s('line', { x1: X(p.x.mean), x2: X(p.x.mean), y1: Y(clamp(p.y.mean - p.y.std, yd[0], yd[1])), y2: Y(clamp(p.y.mean + p.y.std, yd[0], yd[1])), style: { stroke: bcColor(p.k), 'stroke-width': 1.5 } }));
        svg.appendChild(g);
      });
    }

    // 點與標籤（標籤先放入 DOM 才能量寬度）
    var gPts = s('g');
    var gLab = s('g');
    svg.appendChild(gLab);
    svg.appendChild(gPts);
    fill(wrap, svg);
    var labels = [];
    pts.forEach(function (p) {
      var px = X(p.x.mean), py = Y(p.y.mean);
      var dim = ui.focus && ui.focus !== p.k;
      var g = s('g', { 'data-method': p.k, 'data-fk': 'pt:' + p.k, tabindex: '0', role: 'button', 'aria-label': p.k + '：新目標 ' + fmtPct(p.y.mean) + '，舊能力 ' + fmtPct(p.x.mean), style: { cursor: 'pointer', opacity: dim ? 0.18 : 1 } });
      if (m.bc.bp[p.k] && m.bc.bp[p.k].uses) {
        g.appendChild(s('circle', { cx: px, cy: py, r: 11, style: { fill: 'none', stroke: 'var(--bad)', 'stroke-width': 1.5, 'stroke-dasharray': '3 2' } }));
      }
      g.appendChild(marker(p.k, px, py, 5.5));
      g.appendChild(s('circle', { cx: px, cy: py, r: 14, class: 'hit' }));
      g.addEventListener('mousemove', function (e) { showTooltip(bcTooltip(p.k), e.clientX, e.clientY); });
      g.addEventListener('mouseleave', hideTooltip);
      g.addEventListener('focus', function () { showTooltipAt(bcTooltip(p.k), g); });
      g.addEventListener('blur', hideTooltip);
      g.addEventListener('click', function () { toggleBcFocus(p.k); });
      g.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleBcFocus(p.k); } });
      gPts.appendChild(g);
      var suffix = m.bc.bp[p.k] && m.bc.bp[p.k].uses ? '（反傳）' : '';
      var t = s('text', { class: 'pt-label', x: px + 10, y: py + 4, text: p.k + suffix, style: { opacity: dim ? 0.25 : 1 } });
      gLab.appendChild(t);
      var w = t.getComputedTextLength ? t.getComputedTextLength() : (p.k.length + suffix.length) * 6.5;
      labels.push({ el: t, px: px, py: py, w: w, y: py, side: px + 12 + w > M.l + pw ? 'left' : 'right' });
    });
    // 標籤擺放（貪婪法）：每個點嘗試多個候選位置，挑與既有標籤、所有標記重疊最少且不出界者
    var markerBoxes = labels.map(function (l) { return { x0: l.px - 9, x1: l.px + 9, y0: l.py - 9, y1: l.py + 9 }; });
    function overlap(a, b) {
      var ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
      var oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      return ox > 0 && oy > 0 ? ox * oy : 0;
    }
    var CANDS = [
      { dx: 11, dy: 0, anchor: 'start' }, { dx: -11, dy: 0, anchor: 'end' },
      { dx: 6, dy: -14, anchor: 'start' }, { dx: 6, dy: 15, anchor: 'start' },
      { dx: -6, dy: -14, anchor: 'end' }, { dx: -6, dy: 15, anchor: 'end' },
      { dx: 10, dy: -28, anchor: 'start' }, { dx: 10, dy: 29, anchor: 'start' },
      { dx: -10, dy: -28, anchor: 'end' }, { dx: -10, dy: 29, anchor: 'end' }
    ];
    var placed = [];
    labels.slice().sort(function (a, b) { return a.py - b.py; }).forEach(function (l) {
      var best = null;
      CANDS.forEach(function (c, ci) {
        var x0 = c.anchor === 'start' ? l.px + c.dx : l.px + c.dx - l.w;
        var box = { x0: x0 - 2, x1: x0 + l.w + 2, y0: l.py + c.dy - 9, y1: l.py + c.dy + 5 };
        var score = ci * 0.8;
        if (box.x0 < M.l - 4 || box.x1 > width - 2 || box.y0 < M.t || box.y1 > M.t + ph) score += 1e6;
        placed.forEach(function (pb) { score += overlap(box, pb) * 6; });
        markerBoxes.forEach(function (mb) { score += overlap(box, mb) * 4; });
        if (!best || score < best.score) best = { score: score, c: c, box: box };
      });
      placed.push(best.box);
      var lx = l.px + best.c.dx;
      var ly = l.py + best.c.dy;
      l.el.setAttribute('x', lx);
      l.el.setAttribute('y', ly + 4);
      l.el.setAttribute('text-anchor', best.c.anchor);
      if (Math.abs(best.c.dy) > 20) {
        gLab.insertBefore(s('line', { class: 'label-leader', x1: l.px, y1: l.py + (best.c.dy > 0 ? 7 : -7), x2: lx, y2: ly + (best.c.dy > 0 ? -8 : 2) }), gLab.firstChild);
      }
    });
  }

  /* ---------- 指標長條圖 ---------- */
  function renderBar() {
    var m = app.model;
    var ui = app.ui.bc;
    var card = $('#barCard');
    var metric = BC_METRICS.filter(function (x) { return x.key === ui.barMetric; })[0] || BC_METRICS[0];
    var hasBase = m.bc.methods.indexOf('no_edit') >= 0;
    if (!hasBase && ui.barMode === 'delta') ui.barMode = 'abs';
    var delta = ui.barMode === 'delta';
    var wrap = h('div', { class: 'chart-wrap' });

    // 與 conclusion_metrics.spatial_accuracy_changes_from_no_edit 交叉核對
    var crossNote = null;
    var sac = m.cm && isObj(m.cm.spatial_accuracy_changes_from_no_edit) ? m.cm.spatial_accuracy_changes_from_no_edit : null;
    if (delta && ui.seed === 'agg' && sac && metric.kind === 'acc') {
      var bad = [];
      m.bc.methods.forEach(function (k) {
        if (k === 'no_edit' || !isObj(sac[k]) || !isNum(sac[k][metric.key])) return;
        var d = bcStat(k, metric.key, 'agg').mean - bcStat('no_edit', metric.key, 'agg').mean;
        if (Math.abs(d - sac[k][metric.key]) > 1e-7) bad.push(k);
      });
      crossNote = bad.length
        ? h('div', { class: 'callout callout--warn' }, icon('warn'), '與 conclusion_metrics 不一致：' + bad.join('、'))
        : h('div', { class: 'callout callout--ok' }, icon('check'), '差值與 conclusion_metrics.spatial_accuracy_changes_from_no_edit 一致。');
    }

    fill(card, 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '指標長條圖')),
      h('div', { class: 'controls' },
        segButtons(BC_METRICS.map(function (x) { return { value: x.key, label: x.label }; }), ui.barMetric, function (v) { ui.barMetric = v; renderBc(); }, '切換長條圖指標'),
        segButtons([{ value: 'abs', label: '絕對值' }, { value: 'delta', label: '相對 no_edit 差值', disabled: !hasBase }], ui.barMode, function (v) { ui.barMode = v; renderBc(); }, '絕對值或差值')
      ),
      wrap,
      h('div', { class: 'chart-foot' },
        h('span', { class: 'note' }, delta
          ? (ui.seed === 'agg' ? '差值＝方法均值 − 不編輯均值；誤差線＝跨種子配對差的母體標準差（推算）。' : '單一種子差值。')
          : (ui.seed === 'agg' ? '長條＝跨種子均值；誤差線＝母體標準差。長條自 0 起算。' : '單一種子原始數值。')),
        (function () {
          var bpList = m.bc.methods.filter(function (k) { return m.bc.bp[k].uses; });
          return h('span', { class: 'note' }, bpList.length ? '斜線長條＝使用反傳（' + bpList.join('、') + '），其餘皆為黑盒查詢。' : '所有方法皆不反傳（無斜線長條）。');
        })()
      ),
      crossNote
    );

    var width = Math.max(300, Math.round(wrap.getBoundingClientRect().width) || 560);
    var narrow = width < 460;
    var labelW = narrow ? 150 : 190;
    var rowH = 34;
    var methods = m.bc.methods;
    var M = { l: labelW, r: 64, t: 8, b: 28 };
    var H = M.t + methods.length * rowH + M.b;
    var pw = width - M.l - M.r;
    var data = methods.map(function (k) {
      var st = bcStat(k, metric.key, ui.seed);
      var v = st.mean, sd = st.std;
      if (delta) {
        var b0 = bcStat('no_edit', metric.key, ui.seed).mean;
        v = isNum(v) && isNum(b0) ? v - b0 : null;
        sd = null;
        if (ui.seed === 'agg' && k !== 'no_edit') { var pr = bcPaired(k, 'no_edit', metric.key); if (pr.n) sd = pr.std; }
      }
      return { k: k, v: v, sd: ui.seed === 'agg' ? sd : null };
    });
    var vals = [0];
    data.forEach(function (d) { if (isNum(d.v)) { vals.push(d.v); if (isNum(d.sd)) vals.push(d.v + d.sd, d.v - d.sd); } });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    var dom;
    if (!delta && metric.kind === 'acc') dom = [0, 1];
    else if (!delta) { var nda = niceDomain(Math.min(0, lo), hi, 4); dom = [Math.min(0, nda[0]), Math.max(0, nda[1])]; }
    else { var nd = niceDomain(lo, hi, 4); dom = [Math.min(0, nd[0]), Math.max(0, nd[1])]; }
    function X(v) { return M.l + (v - dom[0]) / (dom[1] - dom[0]) * pw; }
    var svg = s('svg', { viewBox: '0 0 ' + width + ' ' + H, width: width, height: H, role: 'img', 'aria-label': metric.label + ' 長條圖' });
    var defs = s('defs');
    var pat = s('pattern', { id: 'hatchBP', patternUnits: 'userSpaceOnUse', width: 6, height: 6, patternTransform: 'rotate(45)' });
    pat.appendChild(s('line', { x1: 0, y1: 0, x2: 0, y2: 6, style: { stroke: 'var(--surface)', 'stroke-width': 2.2, 'stroke-opacity': 0.75 } }));
    defs.appendChild(pat);
    svg.appendChild(defs);
    var xt = makeTicks(dom[0], dom[1], narrow ? 3 : 5);
    xt.ticks.forEach(function (t) {
      svg.appendChild(s('line', { class: 'gridline', x1: X(t), x2: X(t), y1: M.t, y2: H - M.b }));
      svg.appendChild(s('text', { x: X(t), y: H - M.b + 16, 'text-anchor': 'middle', text: metric.kind === 'acc' ? (delta ? fmtPP(t, xt.step < 0.01 ? 1 : 0).replace(' pp', '') : fmtPct(t, 0)) : fmtSigned(t, 2).replace(/^\+/, '') }));
    });
    svg.appendChild(s('line', { class: 'zero-line', x1: X(0), x2: X(0), y1: M.t, y2: H - M.b }));
    data.forEach(function (d, i) {
      var cy = M.t + i * rowH + rowH / 2;
      var dim = ui.focus && ui.focus !== d.k;
      var isBp = m.bc.bp[d.k] && m.bc.bp[d.k].uses;
      var g = s('g', { 'data-method': d.k, style: { opacity: dim ? 0.2 : 1, cursor: 'pointer' } });
      g.appendChild(s('text', { x: M.l - 10, y: cy + 4, 'text-anchor': 'end', text: d.k, style: { 'font-family': 'var(--mono)', 'font-size': narrow ? '10px' : '11px', fill: 'var(--text)' } }));
      if (isNum(d.v)) {
        var x0 = X(Math.min(0, d.v)), x1 = X(Math.max(0, d.v));
        var bw = Math.max(1, x1 - x0);
        g.appendChild(s('rect', { x: x0, y: cy - 9, width: bw, height: 18, rx: 3, style: { fill: bcColor(d.k), 'fill-opacity': d.k === 'no_edit' ? 0.55 : 0.9 } }));
        if (isBp) g.appendChild(s('rect', { x: x0, y: cy - 9, width: bw, height: 18, rx: 3, fill: 'url(#hatchBP)' }));
        if (isNum(d.sd) && d.sd > 0) {
          var e0 = X(clamp(d.v - d.sd, dom[0], dom[1])), e1 = X(clamp(d.v + d.sd, dom[0], dom[1]));
          g.appendChild(s('line', { x1: e0, x2: e1, y1: cy, y2: cy, style: { stroke: 'var(--text)', 'stroke-width': 1.2 } }));
          g.appendChild(s('line', { x1: e0, x2: e0, y1: cy - 4, y2: cy + 4, style: { stroke: 'var(--text)', 'stroke-width': 1.2 } }));
          g.appendChild(s('line', { x1: e1, x2: e1, y1: cy - 4, y2: cy + 4, style: { stroke: 'var(--text)', 'stroke-width': 1.2 } }));
        }
        var label = delta ? (d.k === 'no_edit' ? '基準' : fmtDeltaByKind(d.v, metric.kind)) : fmtByKind(d.v, metric.kind);
        // 正值標在長條末端右側；負值標在零線右側（避免與左側方法名稱相撞）
        var endX = d.v >= 0 ? Math.max(x1, isNum(d.sd) ? X(clamp(d.v + d.sd, dom[0], dom[1])) : x1) + 6 : X(0) + 6;
        g.appendChild(s('text', { class: 'bar-value', x: endX, y: cy + 4, 'text-anchor': 'start', text: label }));
      } else {
        g.appendChild(s('text', { x: X(0) + 6, y: cy + 4, text: '—', class: 'bar-value' }));
      }
      g.appendChild(s('rect', { class: 'hit', x: 0, y: cy - rowH / 2, width: width, height: rowH }));
      g.addEventListener('mousemove', function (e) { showTooltip(bcTooltip(d.k), e.clientX, e.clientY); });
      g.addEventListener('mouseleave', hideTooltip);
      g.addEventListener('click', function () { toggleBcFocus(d.k); });
      svg.appendChild(g);
    });
    fill(wrap, svg);
  }

  /* ---------- 方法規格與成本表 ---------- */
  function renderMethodTable() {
    var m = app.model;
    var ui = app.ui.bc;
    var card = $('#methodTableCard');
    var cols = [
      { label: '參數 DOF', key: 'parameter_dof', d: 0 },
      { label: '固定範數 DOF', key: 'fixed_norm_dof', d: 0 },
      { label: '實際寫入範數', key: 'actual_delta_norm', d: 6 },
      { label: '前向查詢', key: 'cost.support_forward_calls', d: 0 },
      { label: '查詢樣本數', key: 'cost.support_example_queries', d: 0 },
      { label: '反傳次數', key: 'cost.backward_calls', d: 0 },
      { label: '最佳化秒數', key: 'cost.optimization_seconds', d: 3 }
    ];
    var rows = m.bc.methods.map(function (k) {
      var bp = m.bc.bp[k];
      var fam = FAMILY[bcFamily(k)];
      return h('tr', { class: ui.focus === k ? 'row-hl' : null, style: { opacity: ui.focus && ui.focus !== k ? 0.45 : 1 } },
        h('td', null, h('span', { class: 'm-name' }, miniMarker(k), h('span', { class: 'mono' }, k)), h('span', { class: 'sub' }, bcMeta(k).zh)),
        h('td', null, h('span', { class: 'm-name' }, h('span', { class: 'm-sw', style: { background: fam.color } }), fam.label)),
        h('td', null, bp.uses
          ? h('span', { class: 'tag tag--bp', title: '依據：' + bp.source }, m.bc.bpCount === 1 ? '反傳 · 唯一對照' : '反傳')
          : h('span', { class: 'tag tag--bb', title: '依據：' + bp.source }, '黑盒')),
        cols.map(function (c) {
          var st = bcStat(k, c.key, ui.seed);
          var v = c.d ? fmtNum(st.mean, c.d) : fmtInt(st.mean);
          return h('td', null, v, isNum(st.std) && st.std > 0 && c.d ? h('span', { class: 'sub' }, '±' + st.std.toFixed(c.d === 6 ? 8 : c.d)) : null);
        })
      );
    });
    // 預算一致性（推算）：所有非基準方法 DOF 與範數是否一致
    var nonBase = m.bc.methods.filter(function (k) { return k !== 'no_edit'; });
    var dofs = nonBase.map(function (k) { return bcStat(k, 'parameter_dof', 'agg').mean; }).filter(isNum);
    var norms = nonBase.map(function (k) { return bcStat(k, 'actual_delta_norm', 'agg').mean; }).filter(isNum);
    var sameDof = dofs.length && dofs.every(function (d) { return d === dofs[0]; });
    var normSpread = norms.length ? Math.max.apply(null, norms) - Math.min.apply(null, norms) : null;
    fill(card, 
      h('div', { class: 'card__head' },
        h('h3', { class: 'card__title' }, '方法規格與成本（' + (ui.seed === 'agg' ? '跨種子彙總' : seedLabelOf(m.bc.seeds, ui.seed)) + '）'),
        h('span', { class: 'card__hint' }, '反傳判定：meta.backprop_flags.se_bc，缺漏時以 cost.backward_calls > 0 推斷')
      ),
      h('div', { class: 'table-wrap' },
        h('table', { class: 'data spec-table' },
          h('thead', null, h('tr', null, h('th', null, '方法'), h('th', null, '家族'), h('th', null, '反傳'), cols.map(function (c) { return h('th', null, c.label); }))),
          h('tbody', null, rows)
        )
      ),
      h('div', { class: 'callout' + (sameDof && isNum(normSpread) && normSpread < 1e-5 ? ' callout--ok' : ' callout--warn') },
        icon(sameDof && isNum(normSpread) && normSpread < 1e-5 ? 'check' : 'warn'),
        '同預算核對（推算）：' + nonBase.length + ' 個編輯方法參數 DOF ' + (sameDof ? '皆為 ' + dofs[0] : '不一致') +
        '；實際寫入範數最大差 ' + fmtSci(normSpread) + '。' + (m.bc.bpCount === 1 ? '僅 ' + nonBase.filter(function (k) { return m.bc.bp[k].uses; })[0] + ' 使用反傳，比較時需計入其梯度成本。' : ''))
    );
  }

  /* ---------- 傅立葉防偽焦點卡 ---------- */
  function renderFourier() {
    var m = app.model;
    var ui = app.ui.bc;
    var card = $('#fourierCard');
    var trio = ['fourier_lowfreq', 'fourier_random_freq', 'fourier_lowfreq_permuted'];
    var missing = trio.filter(function (k) { return m.bc.methods.indexOf(k) < 0; });
    if (missing.length) { sectionEmpty(card, '傅立葉防偽焦點', 'exp_se_bc.methods_summary.' + missing[0]); return; }
    var bdof = m.bc.budget && isNum(m.bc.budget.parameter_dof) ? m.bc.budget.parameter_dof : null;
    var dofTxt = bdof !== null ? bdof + ' DOF' : '';
    var roles = {
      fourier_lowfreq: '原座標低頻基底' + (dofTxt ? '（' + dofTxt + '）' : ''),
      fourier_random_freq: '隨機頻點（共享 DC' + (dofTxt ? '，' + dofTxt : '') + '）',
      fourier_lowfreq_permuted: '行列一致置換後的低頻（控制組）'
    };
    var cols = trio.map(function (k) {
      return h('div', { class: 'focus-col', style: { 'border-top': '3px solid ' + bcColor(k) } },
        h('div', { class: 'm-name' }, miniMarker(k), h('span', { class: 'focus-col__name mono' }, k)),
        h('div', { class: 'focus-col__role' }, roles[k]),
        BC_METRICS.map(function (met) {
          var st = bcStat(k, met.key, ui.seed);
          return h('div', { class: 'focus-metric' }, h('span', { class: 'muted' }, met.label), h('span', null, fmtByKind(st.mean, met.kind), isNum(st.std) ? h('span', { class: 'faint', style: { 'font-weight': 400 } }, ' ' + fmtStdByKind(st.std, met.kind)) : null));
        })
      );
    });
    function diffRow(a, b, title, cmKey) {
      var dl = diff(bcStat(a, 'loss_reduction', ui.seed).mean, bcStat(b, 'loss_reduction', ui.seed).mean);
      var dn = diff(bcStat(a, 'new_target_acc', ui.seed).mean, bcStat(b, 'new_target_acc', ui.seed).mean);
      var prL = bcPaired(a, b, 'loss_reduction');
      var prN = bcPaired(a, b, 'new_target_acc');
      var dsL = dirSummary(prL.diffs), dsN = dirSummary(prN.diffs);
      var cmv = m.cm && isNum(m.cm[cmKey]) ? m.cm[cmKey] : null;
      var cmOk = ui.seed === 'agg' && isNum(cmv) && isNum(dl) ? Math.abs(cmv - dl) < 1e-7 : null;
      var tagText = null, tagCls = 'tag--unproven';
      if (ui.seed === 'agg') {
        if (!isNum(dl) || !isNum(dn)) tagText = '未證實：缺值';
        else if (dsL.kind === 'none' || dsN.kind === 'none') tagText = '缺逐種子資料';
        else if ((dl > 0) !== (dn > 0)) tagText = '未證實：損失與新目標方向相反';
        else if (dsL.strong && dsN.strong && dsL.sign === dsN.sign) { tagText = '兩指標 ' + dsL.n + '/' + dsL.n + ' 種子同向'; tagCls = 'tag--signal'; }
        else tagText = '未證實：' + (dsL.strong ? '新目標 ' + dsN.text : '損失 ' + dsL.text);
      }
      var meta = [];
      if (ui.seed === 'agg' && prL.n) meta.push('種子方向：損失下降 ' + signsText(prL.diffs) + '｜新目標 ' + signsText(prN.diffs));
      if (cmOk === true) meta.push('✓ 損失差與 conclusion_metrics.' + cmKey + ' 一致');
      if (cmOk === false) meta.push('⚠ 與 conclusion_metrics.' + cmKey + ' 不一致');
      meta.push('推算：' + a + ' − ' + b);
      return h('div', { class: 'diff-row' },
        h('div', { class: 'diff-row__top' },
          h('span', { class: 'diff-row__title' }, title),
          tagText ? h('span', { class: 'tag ' + tagCls }, tagText) : null),
        h('div', { class: 'diff-row__vals' },
          h('span', null, 'Δ損失下降 ', h('b', { class: 'num' }, fmtSigned(dl, 4))),
          h('span', null, 'Δ新目標 ', h('b', { class: 'num' }, fmtPP(dn)))),
        h('div', { class: 'diff-row__meta' }, meta.join(' · ')));
    }
    // 合成教師低頻前提（protocol_by_seed）
    var prot = m.bc.protocol.map(function (p) { return { seed: p.seed, tp: isObj(p.teacher_prior) ? p.teacher_prior : null }; }).filter(function (x) { return x.tp; });
    var premise;
    if (prot.length) {
      var conf = prot[0].tp.configured_low_frequency_energy_fraction;
      premise = h('div', { class: 'premise' },
        h('b', null, '構造前提：'), '合成教師在原座標預置 ', h('b', { class: 'num' }, fmtPct(conf, 0)), ' 低頻能量（configured_low_frequency_energy_fraction）；',
        '行列一致置換後，教師的低頻占比降為 ',
        prot.map(function (x, i) { return [i ? '、' : '', h('b', { class: 'num' }, fmtPct(x.tp.permuted_low_frequency_energy_fraction, 1)), '（seed ' + x.seed + '）']; }),
        '。因此「低頻 vs 置換」的差異只能說明這個人工構造是否被利用，不能用來推論真實權重具有低頻結構（真實權重見右側頻譜診斷）。');
    } else {
      premise = h('div', { class: 'premise' }, '這份檔案沒有 exp_se_bc.protocol_by_seed，無法顯示合成教師的低頻能量前提。');
    }
    fill(card, 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '傅立葉防偽焦點'), h('span', { class: 'card__hint' }, ui.seed === 'agg' ? '跨種子彙總' : seedLabelOf(m.bc.seeds, ui.seed))),
      h('div', { class: 'focus-grid' }, cols),
      h('div', { class: 'diff-list' },
        diffRow('fourier_lowfreq', 'fourier_random_freq', '低頻 − 隨機頻點', 'lowfreq_minus_random_freq_mean_loss_reduction'),
        diffRow('fourier_lowfreq', 'fourier_lowfreq_permuted', '低頻 − 行列置換', 'lowfreq_minus_permuted_mean_loss_reduction')
      ),
      premise
    );
  }

  /* ---------- 真實模型權重頻譜診斷 ---------- */
  function renderSpectrum() {
    var m = app.model;
    var card = $('#spectrumCard');
    var sp = m.bc.spectrum;
    if (!sp) { sectionEmpty(card, '真實模型權重頻譜診斷', 'exp_se_bc.real_weight_spectrum', '（這是唯讀的單層權重頻譜檢查，屬可選欄位）'); return; }
    if (sp.status && sp.status !== 'completed') {
      sectionEmpty(card, '真實模型權重頻譜診斷', 'exp_se_bc.real_weight_spectrum（status = ' + safeStr(sp.status) + '）', '');
      return;
    }
    var spec = spectrumStats(sp);
    var shapeOk = spec.shapeOk, dof = spec.dof, expct = spec.expct;
    var dofTxt = isNum(dof) ? String(dof) : '?';

    var prot = m.bc.protocol.map(function (p) { return isObj(p.teacher_prior) ? p.teacher_prior : null; }).filter(Boolean);
    var tOrig = prot.map(function (t) { return t.original_low_frequency_energy_fraction; }).filter(isNum);
    var tPerm = prot.map(function (t) { return t.permuted_low_frequency_energy_fraction; }).filter(isNum);
    var rows = [];
    if (tOrig.length) rows.push({ label: '合成教師 · 原座標', v: mean(tOrig), lo: Math.min.apply(null, tOrig), hi: Math.max.apply(null, tOrig), kind: 'teacher', src: 'protocol_by_seed[].teacher_prior.original_low_frequency_energy_fraction（' + tOrig.length + ' 種子均值）' });
    if (tPerm.length) rows.push({ label: '合成教師 · 行列置換', v: mean(tPerm), lo: Math.min.apply(null, tPerm), hi: Math.max.apply(null, tPerm), kind: 'teacher', src: 'protocol_by_seed[].teacher_prior.permuted_low_frequency_energy_fraction（' + tPerm.length + ' 種子均值與範圍）' });
    [['original', '原排列'], ['row_column_permuted', '行列置換']].forEach(function (o) {
      [['lowfreq', '低頻'], ['random_freq', '隨機頻點']].forEach(function (f) {
        var v = getPath(sp, o[0] + '.' + f[0] + '.energy_fraction');
        if (isNum(v)) rows.push({ label: '權重 ' + o[1] + ' · ' + f[1], v: v, kind: o[0] === 'original' ? 'real' : 'realPerm', src: 'real_weight_spectrum.' + o[0] + '.' + f[0] + '.energy_fraction' });
      });
    });

    var wrap = h('div', { class: 'chart-wrap' });
    var ratio = spec.ratio, ratioP = spec.ratioP;
    // 說明句完全由數值決定（不預設結論）
    var calloutText;
    if (!isNum(ratio)) calloutText = '缺少 shape、DOF 或能量占比，無法計算白噪聲期望與比值。';
    else {
      var errO = getPath(sp, 'original.lowfreq.relative_reconstruction_frobenius_error');
      calloutText = '原排列低頻 ' + dofTxt + ' DOF 捕捉 ' + fmtSci(spec.eo) + ' 的能量，為白噪聲期望的 ' + ratio.toFixed(2) + ' 倍（行列置換後 ' + (isNum(ratioP) ? ratioP.toFixed(2) + ' 倍' : '—') + '；白噪聲 3σ 上界約 ' + spec.band.toFixed(2) + ' 倍）';
      calloutText += ratio > spec.band ? '，高於白噪聲期望。' : '，與白噪聲期望相當，未見低頻集中。';
      if (isNum(errO)) calloutText += '相對重構誤差 ' + fmtNum(errO, 6) + (spec.eo < 0.01 ? '，幾乎所有能量都不在這組低頻。' : '。');
      if (tOrig.length && isNum(spec.eo) && spec.eo > 0) {
        var orders = Math.round(Math.log10(mean(tOrig) / spec.eo));
        calloutText += orders >= 1 ? '合成教師原座標低頻占比 ' + fmtPct(mean(tOrig), 0) + ' 是人工構造，與這層真實權重相差約 ' + orders + ' 個數量級。' : '合成教師低頻占比與這層真實權重同量級。';
      }
    }

    var tbl = h('table', { class: 'data' },
      h('thead', null, h('tr', null, h('th', null, '排列 × 頻點集（' + (isNum(dof) ? dof + ' DOF' : 'DOF 未知') + '）'), h('th', null, '能量占比'), h('th', null, '相對重構誤差'), h('th', null, '÷ 白噪聲期望'))),
      h('tbody', null, [['original', '原排列'], ['row_column_permuted', '行列置換']].map(function (o) {
        return [['lowfreq', '低頻'], ['random_freq', '隨機頻點']].map(function (f) {
          var e = getPath(sp, o[0] + '.' + f[0] + '.energy_fraction');
          var err = getPath(sp, o[0] + '.' + f[0] + '.relative_reconstruction_frobenius_error');
          return h('tr', null, h('td', null, o[1] + ' · ' + f[1]), h('td', null, fmtSci(e)), h('td', null, fmtNum(err, 7)), h('td', null, isNum(e) && isNum(expct) ? (e / expct).toFixed(2) + '×' : '—'));
        });
      }))
    );

    function kv(k, v) { return h('div', { class: 'kv' }, h('span', { class: 'kv__k' }, k), h('span', { class: 'kv__v' }, v)); }
    fill(card, 
      h('div', { class: 'card__head' }, h('h3', { class: 'card__title' }, '真實模型權重頻譜診斷'), h('span', { class: 'card__hint' }, sp.offline ? '離線讀取本機快取 · 唯讀' : '唯讀')),
      h('div', { class: 'spec-meta' },
        kv('模型', sp.cache_repository ? safeStr(sp.cache_repository) : '—'),
        kv('張量', sp.tensor ? safeStr(sp.tensor) : '—'),
        kv('dtype · shape', (sp.dtype ? safeStr(sp.dtype) : '—') + ' · [' + (shapeOk ? sp.shape.join(', ') : '—') + ']'),
        kv('等量實自由度', isNum(dof) ? String(dof) : '—'),
        kv('快照', typeof sp.snapshot === 'string' ? sp.snapshot.slice(0, 12) + '…' : '—'),
        kv('讀取位元組', fmtBytes(sp.tensor_bytes_read))
      ),
      wrap,
      h('div', { class: 'callout' + (isNum(ratio) ? '' : ' callout--warn') }, icon('info'), calloutText),
      h('div', { class: 'table-wrap', style: { 'margin-top': '10px' } }, tbl),
      h('p', { class: 'faint', style: { 'font-size': '11.5px', 'margin-top': '8px' } }, '白噪聲期望（推算）＝ 等量實自由度 ÷ 矩陣元素數 ＝ ' + dofTxt + ' ÷ (' + (shapeOk ? sp.shape.join('×') : '?') + ')；依 Parseval 定理，各向同性白噪聲在任一固定 ' + dofTxt + ' 維正交子空間的期望能量占比即為此值，其相對標準差約 √(2/DOF)。')
    );
    drawSpectrumChart(wrap, rows, expct, dof);
  }

  function drawSpectrumChart(wrap, rows, expct, dof) {
    if (!rows.length) { fill(wrap, h('p', { class: 'muted' }, '沒有可繪製的能量占比。')); return; }
    var width = Math.max(300, Math.round(wrap.getBoundingClientRect().width) || 560);
    var narrow = width < 460;
    var labelW = narrow ? 128 : 150;
    var rowH = 28;
    var M = { l: labelW, r: 70, t: 44, b: 30 };
    var H = M.t + rows.length * rowH + M.b;
    var pw = width - M.l - M.r;
    var all = rows.map(function (r) { return r.lo !== undefined ? r.lo : r.v; }).concat(rows.map(function (r) { return r.hi !== undefined ? r.hi : r.v; }));
    if (isNum(expct)) all.push(expct);
    all = all.filter(function (v) { return isNum(v) && v > 0; });
    var e0 = Math.floor(Math.log10(Math.min.apply(null, all)));
    var e1 = Math.ceil(Math.log10(Math.max.apply(null, all)));
    if (e1 <= e0) e1 = e0 + 1;
    function X(v) { return M.l + (Math.log10(v) - e0) / (e1 - e0) * pw; }
    var svg = s('svg', { viewBox: '0 0 ' + width + ' ' + H, width: width, height: H, role: 'img', 'aria-label': '能量占比對數刻度點圖' });
    svg.appendChild(s('text', { class: 'axis-title', x: M.l, y: 12, text: '低頻（或隨機頻點）能量占比 · 對數刻度' }));
    for (var e = e0; e <= e1; e++) {
      svg.appendChild(s('line', { class: 'gridline', x1: X(Math.pow(10, e)), x2: X(Math.pow(10, e)), y1: M.t, y2: H - M.b }));
      svg.appendChild(s('text', { x: X(Math.pow(10, e)), y: H - M.b + 16, 'text-anchor': 'middle', text: e === 0 ? '1' : '10' + supNum(e) }));
    }
    if (isNum(expct)) {
      svg.appendChild(s('line', { class: 'ref-line', x1: X(expct), x2: X(expct), y1: M.t - 6, y2: H - M.b, style: { stroke: 'var(--warn)', 'stroke-dasharray': '4 3', 'stroke-width': 1.4 } }));
      var refRight = X(expct) + 4 + 150 > width;
      svg.appendChild(s('text', { class: 'ref-text', x: refRight ? X(expct) - 4 : X(expct) + 4, y: M.t - 10, 'text-anchor': refRight ? 'end' : 'start', text: '白噪聲期望 ' + dof + '/N（推算）', style: { fill: 'var(--warn-ink)' } }));
    }
    rows.forEach(function (r, i) {
      var cy = M.t + i * rowH + rowH / 2;
      var color = r.kind === 'teacher' ? 'var(--text-3)' : 'var(--f-fourier)';
      svg.appendChild(s('text', { x: M.l - 10, y: cy + 4, 'text-anchor': 'end', text: r.label, style: { fill: 'var(--text)', 'font-size': narrow ? '10.5px' : '11.5px' } }));
      svg.appendChild(s('line', { x1: M.l, x2: X(r.v), y1: cy, y2: cy, style: { stroke: 'var(--grid)', 'stroke-width': 1 } }));
      if (r.lo !== undefined && r.hi !== undefined && r.hi > r.lo) {
        svg.appendChild(s('line', { x1: X(r.lo), x2: X(r.hi), y1: cy, y2: cy, style: { stroke: color, 'stroke-width': 3, 'stroke-opacity': 0.35, 'stroke-linecap': 'round' } }));
      }
      var g = s('g', { tabindex: '0', role: 'img', 'aria-label': r.label + ' ' + fmtSci(r.v) });
      g.appendChild(s('circle', { cx: X(r.v), cy: cy, r: 5.5, style: { fill: r.kind === 'realPerm' ? 'var(--surface)' : color, stroke: color, 'stroke-width': 2 } }));
      g.appendChild(s('circle', { cx: X(r.v), cy: cy, r: 12, class: 'hit' }));
      var tt = [h('div', { class: 'tt-title' }, r.label), h('div', { class: 'tt-row' }, h('span'), h('span', null, '能量占比'), h('span', { class: 'v' }, fmtSci(r.v, 3)))];
      if (r.lo !== undefined) tt.push(h('div', { class: 'tt-row' }, h('span'), h('span', null, '種子範圍'), h('span', { class: 'v' }, fmtSci(r.lo, 3) + ' – ' + fmtSci(r.hi, 3))));
      if (isNum(expct)) tt.push(h('div', { class: 'tt-row' }, h('span'), h('span', null, '÷ 白噪聲期望'), h('span', { class: 'v' }, (r.v / expct).toFixed(2) + '×')));
      tt.push(h('div', { class: 'tt-note' }, r.src));
      g.addEventListener('mousemove', function (ev) { showTooltip(tt, ev.clientX, ev.clientY); });
      g.addEventListener('mouseleave', hideTooltip);
      g.addEventListener('focus', function () { showTooltipAt(tt, g); });
      g.addEventListener('blur', hideTooltip);
      svg.appendChild(g);
      svg.appendChild(s('text', { class: 'bar-value', x: X(r.v) + 10, y: cy + 4, text: fmtSci(r.v) }));
    });
    fill(wrap, svg);
  }

  /* ---------- 頁尾：資料來源 ---------- */
  function renderProvenance() {
    var m = app.model;
    var meta = m.meta;
    fill($('#provenance'), 
      h('span', null, '資料：', h('code', null, m.source.kind === 'default' ? DEFAULT_URL : m.source.name)),
      meta.timestamp ? h('span', null, '產出時間：', h('code', null, String(meta.timestamp))) : null,
      meta.standard_deviation ? h('span', null, '標準差：', h('code', null, String(meta.standard_deviation))) : null,
      meta.evaluation_mode ? h('span', null, '評估模式：', h('code', null, String(meta.evaluation_mode))) : null,
      meta.evaluation_replay_key_hex ? h('span', null, '重播金鑰：', h('code', null, String(meta.evaluation_replay_key_hex).slice(0, 16) + '…')) : null,
      h('span', null, '標示「推算」者為儀表板依 JSON 欄位計算的衍生值，公式見各處說明。')
    );
  }

  /* ======================================================================
     十、門禁抽屜
     ====================================================================== */
  function openDrawer(cat) {
    if (!app.model) return;
    app.lastFocus = document.activeElement;
    app.ui.gates.cat = cat || 'all';
    app.ui.gates.status = 'all';
    $('#gateDrawer').hidden = false;
    $('#drawerBackdrop').hidden = false;
    document.body.style.overflow = 'hidden';
    renderGateDrawer();
    var input = $('#gateSearch');
    input.value = app.ui.gates.q;
    setTimeout(function () { input.focus(); }, 0);
  }
  function closeDrawer(silent) {
    var d = $('#gateDrawer');
    if (!d || d.hidden) return;
    d.hidden = true;
    $('#drawerBackdrop').hidden = true;
    document.body.style.overflow = '';
    if (!silent && app.lastFocus && typeof app.lastFocus.focus === 'function') app.lastFocus.focus();
  }
  function gateMatches(g, ui) {
    if (ui.cat !== 'all' && g.cat !== ui.cat) return false;
    if (ui.status === 'pass' && !g.pass) return false;
    if (ui.status === 'fail' && g.pass) return false;
    var q = ui.q.trim().toLowerCase();
    if (!q) return true;
    // 「seed 2」「seed:2」「seed2」視為種子篩選，而非全文比對數字 2
    var seedWant = null;
    q = q.replace(/seed\s*[:：]?\s*(\d+)/g, function (all, n) { seedWant = Number(n); return ' '; }).trim();
    if (seedWant !== null && g.seed !== seedWant) return false;
    if (!q) return true;
    return q.split(/\s+/).every(function (tok) { return g.hay.indexOf(tok) >= 0; });
  }
  function renderGateDrawer() { withFocus(renderGateDrawerInner); }
  function renderGateDrawerInner() {
    var m = app.model;
    var ui = app.ui.gates;
    var c = gateCounts();
    $('#drawerSub').textContent = c.pass + ' / ' + c.total + ' 項通過 · 點擊項目展開實測數值';
    // 分類晶片（計數為總數，不隨搜尋變化）
    var catChips = [{ id: 'all', label: '全部', n: c.total }].concat(GATE_CATS.filter(function (x) { return c.byCat[x.id].total > 0; }).map(function (x) { return { id: x.id, label: x.label, n: c.byCat[x.id].total }; }));
    fill($('#gateCats'), catChips.map(function (x) {
      return h('button', { type: 'button', class: 'chip', 'data-fk': 'gcat:' + x.id, 'aria-pressed': String(ui.cat === x.id), onclick: function () { ui.cat = x.id; renderGateDrawer(); } }, x.label, h('span', { class: 'count' }, String(x.n)));
    }));
    var failN = c.total - c.pass;
    fill($('#gateStatus'), [
      { id: 'all', label: '全部狀態' }, { id: 'pass', label: '✓ 通過 ' + c.pass }, { id: 'fail', label: '✗ 未通過 ' + failN }
    ].map(function (x) {
      return h('button', { type: 'button', class: 'chip', 'data-fk': 'gstat:' + x.id, 'aria-pressed': String(ui.status === x.id), onclick: function () { ui.status = x.id; renderGateDrawer(); } }, x.label);
    }));
    var list = m.gates.filter(function (g) { return gateMatches(g, ui); });
    $('#gateCount').textContent = '顯示 ' + list.length + ' / ' + c.total + ' 項' + (ui.q.trim() ? '（搜尋「' + ui.q.trim() + '」）' : '');
    var body = $('#gateList');
    if (!list.length) {
      fill(body, h('div', { class: 'gate-empty', role: 'status' },
        icon('search'),
        h('strong', null, '沒有符合條件的門禁項目'),
        h('p', null, ui.q.trim() ? '找不到符合「' + ui.q.trim() + '」的項目' + (ui.cat !== 'all' || ui.status !== 'all' ? '（並受分類／狀態篩選限制）' : '') + '。' : '目前的分類與狀態篩選沒有結果。'),
        h('button', { type: 'button', class: 'btn btn--primary', onclick: resetGateFilters }, '重設篩選')
      ));
      return;
    }
    fill(body, list.map(gateItem));
  }
  function resetGateFilters() {
    app.ui.gates.q = '';
    app.ui.gates.cat = 'all';
    app.ui.gates.status = 'all';
    $('#gateSearch').value = '';
    renderGateDrawer();
    $('#gateSearch').focus();
  }
  function gateItem(g) {
    var ui = app.ui.gates;
    var open = !!ui.open[g.key];
    var wrap = h('div', { class: 'gate-item', 'data-open': String(open) });
    var detailId = 'gd-' + g.key.replace(/[^a-zA-Z0-9_-]/g, '_');
    var mm = g.headline.margin;
    var btn = h('button', { type: 'button', class: 'gate-item__btn', 'aria-expanded': String(open), 'aria-controls': detailId },
      h('span', { class: g.pass ? 'ok' : 'no', 'aria-label': g.pass ? '通過' : '未通過' }, g.pass ? '✓' : '✗'),
      h('span', null,
        h('div', { class: 'gate-item__key' }, g.key),
        h('div', { class: 'gate-item__head' }, g.headline.text,
          mm && isNum(mm.value) && isNum(mm.tol) && mm.tol > 0 ? h('span', { class: 'margin-meter', style: { 'margin-left': '8px' }, title: '推算：誤差 ÷ 容差' },
            h('span', { class: 'margin-meter__bar' }, h('i', { style: { width: (clamp(1 - mm.value / mm.tol, 0, 1) * 100) + '%', background: mm.value <= mm.tol ? 'var(--good)' : 'var(--bad)' } })),
            mm.value === 0 ? '誤差 0' : '用掉容差 ' + (mm.value / mm.tol * 100).toFixed(mm.value / mm.tol < 0.01 ? 3 : 1) + '%') : null)
      ),
      h('span', { style: { display: 'flex', 'align-items': 'center', gap: '6px' } }, h('span', { class: 'gate-item__cat' }, g.catLabel), icon('chev'))
    );
    btn.addEventListener('click', function () {
      ui.open[g.key] = !ui.open[g.key];
      var nowOpen = !!ui.open[g.key];
      wrap.dataset.open = String(nowOpen);
      btn.setAttribute('aria-expanded', String(nowOpen));
      var existing = wrap.querySelector('.gate-detail');
      if (nowOpen && !existing) wrap.appendChild(gateDetail(g, detailId));
      if (!nowOpen && existing) existing.remove();
    });
    wrap.appendChild(btn);
    if (open) wrap.appendChild(gateDetail(g, detailId));
    return wrap;
  }
  // 展開時才建立（split_disjointness、scoring_data_flow 內容很大）
  function gateDetail(g, id) {
    var d = g.data;
    var rows = [];
    function walk(obj, prefix, depth) {
      Object.keys(obj).forEach(function (k) {
        if (rows.length >= 120) return;
        var v = obj[k];
        var p = prefix ? prefix + '.' + k : k;
        if (isObj(v) && depth < 2) walk(v, p, depth + 1);
        else if (Array.isArray(v) || isObj(v)) rows.push([p, Array.isArray(v) ? '[陣列，' + v.length + ' 項，見下方原始 JSON]' : '{物件，' + Object.keys(v).length + ' 個鍵，見下方原始 JSON}']);
        else rows.push([p, v === null ? 'null' : String(v)]);
      });
    }
    if (isObj(d)) walk(d, '', 0);
    var raw = '';
    try { raw = JSON.stringify(d, null, 2); } catch (e) { raw = String(d); }
    var truncated = raw.length > 20000;
    var pre = h('pre', null, truncated ? raw.slice(0, 20000) + '\n…（已截斷，共 ' + raw.length + ' 字元）' : raw);
    var showRaw = h('button', { type: 'button', class: 'btn btn--sm btn--ghost', style: { 'margin-top': '6px' } }, '顯示原始 JSON');
    pre.hidden = true;
    showRaw.addEventListener('click', function () { pre.hidden = !pre.hidden; showRaw.textContent = pre.hidden ? '顯示原始 JSON' : '隱藏原始 JSON'; });
    return h('div', { class: 'gate-detail', id: id },
      h('table', null, h('tbody', null, rows.map(function (r) { return h('tr', null, h('td', null, r[0]), h('td', null, r[1])); }))),
      rows.length >= 120 ? h('p', { class: 'faint' }, '欄位過多，僅列前 120 項。') : null,
      showRaw, pre);
  }

  /* ======================================================================
     十一、浮動提示、Toast、檔案選擇、拖放、主題
     ====================================================================== */
  var tooltipEl = null;
  var ttAnchor = null; // 由鍵盤聚焦觸發時的錨點元素
  function showTooltip(nodes, x, y, above, anchor) {
    tooltipEl = tooltipEl || $('#tooltip');
    fill(tooltipEl, nodes);
    tooltipEl.hidden = false;
    ttAnchor = anchor || null;
    placeTooltip(x, y, above);
  }
  function showTooltipAt(nodes, el) {
    var r = el.getBoundingClientRect();
    showTooltip(nodes, r.left + r.width / 2, r.top - 6, true, el);
  }
  function placeTooltip(x, y, above) {
    tooltipEl = tooltipEl || $('#tooltip');
    var r = tooltipEl.getBoundingClientRect();
    var vw = window.innerWidth, vh = window.innerHeight;
    var left, top;
    if (above) {
      left = x - r.width / 2;
      top = y - r.height - 8;
      if (top < 8) top = y + 28;
    } else {
      left = x + 14;
      top = y + 14;
      if (left + r.width > vw - 8) left = x - 14 - r.width;
      if (top + r.height > vh - 8) top = y - 14 - r.height;
    }
    tooltipEl.style.left = clamp(left, 8, Math.max(8, vw - r.width - 8)) + 'px';
    tooltipEl.style.top = clamp(top, 8, Math.max(8, vh - r.height - 8)) + 'px';
  }
  function hideTooltip() { var t = $('#tooltip'); if (t) t.hidden = true; ttAnchor = null; }
  function onScrollTooltip() {
    var t = $('#tooltip');
    if (!t || t.hidden) return;
    if (ttAnchor && document.activeElement === ttAnchor && document.body.contains(ttAnchor)) {
      var r = ttAnchor.getBoundingClientRect();
      placeTooltip(r.left + r.width / 2, r.top - 6, true);
    } else hideTooltip();
  }

  var toastTimer = null;
  function toast(msg) {
    var t = $('#toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.hidden = true; }, 2600);
  }

  function openFilePicker() {
    var input = $('#fileInput');
    input.value = '';
    input.click();
  }

  function setupDragDrop() {
    var overlay = $('#dropOverlay');
    var depth = 0;
    function hasFiles(e) {
      var types = e.dataTransfer && e.dataTransfer.types;
      if (!types) return false;
      for (var i = 0; i < types.length; i++) if (types[i] === 'Files') return true;
      return false;
    }
    window.addEventListener('dragenter', function (e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth++;
      overlay.hidden = false;
    });
    window.addEventListener('dragover', function (e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    });
    window.addEventListener('dragleave', function (e) {
      if (!hasFiles(e)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) overlay.hidden = true;
    });
    window.addEventListener('drop', function (e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      overlay.hidden = true;
      var f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) loadFile(f);
    });
  }

  function currentTheme() {
    var forced = document.documentElement.getAttribute('data-theme');
    if (forced === 'light' || forced === 'dark') return forced;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  function toggleTheme() {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('se-dash-theme', next); } catch (e) { /* 忽略儲存失敗 */ }
    toast(next === 'dark' ? '已切換為暗色主題' : '已切換為亮色主題');
  }

  /* ======================================================================
     十二、事件綁定與啟動
     ====================================================================== */
  function init() {
    $('#btnImport').addEventListener('click', openFilePicker);
    $('#btnReloadDefault').addEventListener('click', loadDefault);
    $('#btnPreviewEmpty').addEventListener('click', function () { app.loadToken++; renderState('empty', { preview: true }); });
    $('#btnTheme').addEventListener('click', toggleTheme);
    $('#fileInput').addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0];
      if (f) loadFile(f);
    });
    $('#btnCloseDrawer').addEventListener('click', function () { closeDrawer(); });
    $('#drawerBackdrop').addEventListener('click', function () { closeDrawer(); });
    var searchTimer = null;
    $('#gateSearch').addEventListener('input', function (e) {
      clearTimeout(searchTimer);
      var v = e.target.value;
      searchTimer = setTimeout(function () { app.ui.gates.q = v; renderGateDrawer(); }, 120);
    });
    document.addEventListener('keydown', function (e) {
      var drawer = $('#gateDrawer');
      if (e.key === 'Escape') {
        if (!drawer.hidden) { closeDrawer(); return; }
        hideTooltip();
      }
      // 抽屜內焦點循環
      if (e.key === 'Tab' && !drawer.hidden) {
        var f = drawer.querySelectorAll('button:not([disabled]), input, [tabindex="0"]');
        if (!f.length) return;
        var first = f[0], last = f[f.length - 1];
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
      }
    });
    window.addEventListener('scroll', onScrollTooltip, { passive: true });
    setupDragDrop();

    // 寬度改變時重繪圖表
    var resizeTimer = 0;
    function onResize() {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        if (!app.model || $('#dashboard').hidden) return;
        var w = document.documentElement.clientWidth;
        if (Math.abs(w - app.renderedW) < 4) return;
        app.renderedW = w;
        renderSea();
        renderBc();
      }, 120);
    }
    window.addEventListener('resize', onResize);

    // 最後防線：任何未預期錯誤都不白屏，改以 toast 告知
    window.addEventListener('error', function (e) {
      toast('介面發生未預期錯誤：' + (e && e.message ? e.message : '未知') + '。可按「載入預設真實結果」復原。');
    });
    window.addEventListener('unhandledrejection', function (e) {
      if (e && typeof e.preventDefault === 'function') e.preventDefault();
      toast('非同步作業失敗：' + String(e && e.reason && e.reason.message || e && e.reason || '未知'));
    });

    loadDefault();
  }

  // 對外暴露少量唯讀資訊，方便自動化驗收與除錯（不影響功能）
  window.__seDashboard = {
    state: function () {
      return {
        view: app.view,
        source: app.model ? app.model.source : null,
        gates: app.model ? gateCounts() : null,
        missingOptional: app.model ? app.model.validation.missingOptional.map(function (f) { return f.path; }) : null,
        quality: app.model ? app.model.quality.slice() : null,
        missingBcMethods: app.model ? app.model.bc.missingMethods.slice() : null,
        ui: app.ui ? { sea: { metric: app.ui.sea.metric, mode: app.ui.sea.mode, seedIdx: app.ui.sea.seedIdx, round: app.ui.sea.round, hidden: Object.keys(app.ui.sea.hidden).filter(function (k) { return app.ui.sea.hidden[k]; }) }, bc: app.ui.bc, gates: { cat: app.ui.gates.cat, q: app.ui.gates.q, status: app.ui.gates.status } } : null
      };
    },
    loadFile: loadFile,
    loadDefault: loadDefault
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
