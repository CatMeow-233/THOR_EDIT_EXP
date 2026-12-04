/* ==========================================================================
   藍圖看板 · 主程式
   - 資料來源：data/blueprint-data.js 設定的 window.BLUEPRINT_DATA（由打包工具產生）
   - 頁面狀態：empty（沒有資料包）／partial（缺部分資料集）／ready／error（資料包格式錯誤）
   - 錯誤復原：匯入失敗時保留目前畫面；可重新匯入或回到內建資料
   - 每個區塊各自重畫，並在重畫後把鍵盤焦點放回原本的控制項
   ========================================================================== */
(function () {
  'use strict';
  var C = window.BPCharts, U = window.BPUI, K = window.BPContent, P = window.BPPanels;
  var el = C.el, fill = C.fill, fmt = C.fmt, fmtPct = C.fmtPct, isNum = C.isNum;
  var get = U.get, arr = U.arr;

  var DATASET_KEYS = ['traditional', 'network', 'network_formula', 'RL', 'RSI'];
  var CMD_BUILD = P.CMD_BUILD;
  var CMD_FULL = 'python3 -B dashboard/tools/build_blueprint_data.py --run-demos --run-tests';

  var main = document.getElementById('main');

  /* ---------- 狀態 ---------- */
  var state = {
    treeSel: 'network.formula',
    kcVerdict: 'all', kcChapter: 'all', kcQuery: '',
    caseId: null, step: 0, hiddenSeries: {},
    round: 0, ctlSplit: 'heldout', routerMode: 'soft', supportTab: 'RL'
  };
  var builtin = null;       // 頁面內建的資料包（可能不存在）
  var data = null;          // 目前顯示的資料包（已補齊缺少的鍵）
  var origin = 'none';      // 'builtin' | 'imported' | 'none'
  var importError = null;   // 最近一次匯入失敗的原因
  var bootProblems = [];    // 內建資料包的格式問題
  var sections = {};        // 區塊 id → 節點
  var mounts = [];          // 節點放進頁面後才執行的工作
  var timers = {};          // 自動播放的計時器（每個區塊最多一個）

  /* ---------- 資料包檢查與補齊 ---------- */

  /** 檢查資料包的基本結構。回傳問題清單；空陣列代表可以使用。 */
  function validate(b) {
    var problems = [];
    if (!b || typeof b !== 'object' || Array.isArray(b)) return ['最外層不是物件'];
    if (b.schema !== 1) problems.push('schema 應該是 1，實際是 ' + JSON.stringify(b.schema === undefined ? null : b.schema));
    if (!b.datasets || typeof b.datasets !== 'object') problems.push('缺少 datasets 物件');
    if (b.sources !== undefined && !Array.isArray(b.sources)) problems.push('sources 不是陣列');
    if (b.keep_cut && !Array.isArray(b.keep_cut.rounds)) problems.push('keep_cut.rounds 不是陣列');
    return problems;
  }

  /** 補齊缺少的鍵，讓後面的畫面程式不必到處判斷 undefined。 */
  function normalize(b) {
    var out = b || {};
    var ds = out.datasets || {};
    var norm = {};
    DATASET_KEYS.forEach(function (k) {
      var d = ds[k];
      norm[k] = d && typeof d === 'object' && d.results && typeof d.results === 'object' ? d : null;
    });
    return {
      schema: out.schema, built_at: out.built_at || null, sources: arr(out.sources), datasets: norm,
      keep_cut: out.keep_cut && Array.isArray(out.keep_cut.rounds) ? out.keep_cut : null,
      keep_cut_check: out.keep_cut_check || null, framework: out.framework || null,
      tests: out.tests || null, integrity: out.integrity || null
    };
  }

  function presentCount() { return DATASET_KEYS.filter(function (k) { return data.datasets[k]; }).length; }

  /** 頁面整體狀態。 */
  function pageStatus() {
    if (origin === 'none') return bootProblems.length ? 'error' : 'empty';
    var n = presentCount();
    if (n === 0 && !data.keep_cut) return 'empty';
    return n === DATASET_KEYS.length && data.keep_cut ? 'ready' : 'partial';
  }

  function srcError(key) {
    var s = data.sources.filter(function (x) { return x.key === key; })[0];
    return s && s.error ? s.error : null;
  }

  /* ---------- 區塊重畫（保留鍵盤焦點） ---------- */

  var ctx = {
    get data() { return data; },
    state: state,
    mount: function (fn) { mounts.push(fn); },
    srcError: srcError,
    set: function (patch, sectionId, focusId) {
      Object.keys(patch || {}).forEach(function (k) { state[k] = patch[k]; });
      renderSection(sectionId, focusId);
    },
    isPlaying: function (id) { return !!timers[id]; },
    stopPlay: function (id) { if (timers[id]) { clearInterval(timers[id]); delete timers[id]; } },
    /** 開始自動播放。tick 回傳 false 代表播完；同一個區塊重複呼叫只會保留一個計時器。 */
    startPlay: function (id, ms, tick) {
      ctx.stopPlay(id);
      timers[id] = setInterval(function () {
        var more = false;
        try { more = tick(); } catch (e) { more = false; }
        if (!more) { ctx.stopPlay(id); renderSection(id); }
      }, ms);
    }
  };

  var RENDERERS = {
    overview: renderOverview, framework: renderFramework, keepcut: renderKeepCut,
    formula: function () { return P.renderFormula(ctx); },
    rsi: function () { return P.renderRSI(ctx); },
    support: function () { return P.renderSupport(ctx); },
    roadmap: renderRoadmap, sources: renderSources
  };
  var ORDER = ['overview', 'framework', 'keepcut', 'formula', 'rsi', 'support', 'roadmap', 'sources'];

  function runMounts() {
    var todo = mounts; mounts = [];
    todo.forEach(function (fn) {
      try { fn(); } catch (e) { if (window.console) console.error('圖表繪製失敗', e); }
    });
  }

  /** 畫出一個區塊；任何例外都收斂成該區塊的錯誤狀態，不讓整頁壞掉。 */
  function buildSection(id) {
    var body;
    try { body = RENDERERS[id](); }
    catch (e) {
      if (window.console) console.error('區塊「' + id + '」繪製失敗', e);
      mounts = [];
      body = [U.errorState('這個區塊畫不出來', '資料的格式和預期不同（' + (e && e.message ? e.message : '未知錯誤') + '）。其他區塊不受影響；可以重新產生資料後再試。',
        [el('button', { type: 'button', class: 'btn', onclick: function () { renderSection(id); } }, '再試一次')])];
    }
    return body;
  }

  function renderSection(id, focusId) {
    var node = sections[id];
    if (!node) return;
    // 記住目前焦點所在的控制項，重畫後放回去
    var active = document.activeElement;
    var fid = focusId || (active && node.contains(active) && active.getAttribute ? active.getAttribute('data-fid') : null);
    var selStart = active && active.tagName === 'INPUT' && active.type === 'search' ? active.selectionStart : null;
    fill(node, buildSection(id));
    runMounts();
    if (fid) {
      var target = node.querySelector('[data-fid="' + fid.replace(/"/g, '\\"') + '"]');
      if (target && !target.disabled) {
        target.focus({ preventScroll: true });
        if (selStart !== null && target.setSelectionRange) { try { target.setSelectionRange(selStart, selStart); } catch (e) { /* 部分輸入類型不支援 */ } }
      }
    }
  }

  function renderAll() {
    Object.keys(timers).forEach(ctx.stopPlay);
    sections = {};
    var nodes = [renderStatusBanner()];
    ORDER.forEach(function (id) {
      var sec = el('section', { class: 'section', id: id, 'aria-label': id });
      sections[id] = sec;
      nodes.push(sec);
    });
    fill(main, nodes);
    ORDER.forEach(function (id) { fill(sections[id], buildSection(id)); });
    runMounts();
    updateTopbar();
    observeSections();
  }

  /* ---------- 頂部列：資料時間、匯入、主題 ---------- */

  function updateTopbar() {
    var label = document.getElementById('buildLabel');
    var st = pageStatus();
    var text = st === 'empty' ? '尚未產生資料' : st === 'error' ? '資料包格式錯誤'
      : (origin === 'imported' ? '匯入的資料 · ' : '') + '打包時間 ' + (data.built_at ? String(data.built_at).replace('T', ' ').slice(0, 19) : '不明')
        + ' · 示範資料 ' + presentCount() + '/' + DATASET_KEYS.length;
    label.textContent = text;
    document.getElementById('btnReset').hidden = origin !== 'imported';
  }

  function renderStatusBanner() {
    var st = pageStatus();
    var box = el('div', { id: 'statusBanner', class: 'stack' });
    if (importError) {
      box.appendChild(U.errorState('匯入失敗，畫面維持原本的資料', importError, [
        el('button', { type: 'button', class: 'btn btn--primary', onclick: pickFile }, '重新選擇檔案'),
        el('button', { type: 'button', class: 'btn', onclick: function () { importError = null; renderAll(); } }, '關閉這則訊息')
      ]));
    }
    if (st === 'error') {
      box.appendChild(U.errorState('內建的資料包讀不懂', '問題：' + bootProblems.join('；') + '。請重新產生資料，或匯入另一份資料檔。', [
        el('button', { type: 'button', class: 'btn btn--primary', onclick: pickFile }, '匯入資料檔')]));
      box.appendChild(el('code', { class: 'state__cmd', text: CMD_FULL }));
    } else if (st === 'empty') {
      box.appendChild(el('div', { class: 'state', role: 'status' }, [
        el('div', { class: 'state__title', text: '還沒有看板資料' }),
        el('p', { class: 'muted', text: '這一頁的數字都來自四個套件的示範輸出。在專案根目錄執行下面的指令產生資料，然後重新整理；或是匯入一份已經產生好的 blueprint-data.json。下方的章節摘要與路線圖不需要資料也能閱讀。' }),
        el('code', { class: 'state__cmd', text: CMD_FULL }),
        el('div', { class: 'row' }, [el('button', { type: 'button', class: 'btn btn--primary', onclick: pickFile }, '匯入資料檔')])
      ]));
    } else if (st === 'partial') {
      var miss = DATASET_KEYS.filter(function (k) { return !data.datasets[k]; }).map(function (k) { return k + (srcError(k) ? '（' + srcError(k) + '）' : ''); });
      if (!data.keep_cut) miss.push('18 輪留存／淘汰資料' + (get(data, 'keep_cut_check.error') ? '（' + data.keep_cut_check.error + '）' : ''));
      box.appendChild(el('div', { class: 'banner banner--warn', role: 'status' }, [
        el('span', { class: 'banner__icon' }, U.icon('warn')),
        el('div', { class: 'banner__body' }, [
          el('strong', { text: '部分資料缺少，對應的區塊會顯示空白狀態' }),
          el('div', { class: 'small', text: '缺少：' + miss.join('、') }),
          el('code', { class: 'state__cmd', style: { 'margin-top': '6px' }, text: CMD_BUILD })
        ])
      ]));
    }
    if (!box.firstChild) box.hidden = true;   // 沒有要提示的事就不佔版面
    return box;
  }

  function pickFile() { document.getElementById('fileInput').click(); }

  function onFile(e) {
    var file = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!file) return;
    var reader = new FileReader();
    reader.onerror = function () { importError = '讀不到檔案「' + file.name + '」。'; renderAll(); };
    reader.onload = function () {
      var parsed;
      try { parsed = JSON.parse(String(reader.result)); }
      catch (err) { importError = '「' + file.name + '」不是合法的 JSON（' + err.message + '）。請選擇打包工具產生的 blueprint-data.json。'; renderAll(); return; }
      var problems = validate(parsed);
      if (problems.length) { importError = '「' + file.name + '」不是看板資料包：' + problems.join('；') + '。'; renderAll(); return; }
      importError = null;
      data = normalize(parsed); origin = 'imported';
      resetSelection();
      renderAll();
      main.focus({ preventScroll: true });
    };
    reader.readAsText(file);
  }

  function resetSelection() { state.caseId = null; state.step = 0; state.round = 0; state.hiddenSeries = {}; state.kcVerdict = 'all'; state.kcChapter = 'all'; state.kcQuery = ''; }

  function toggleTheme() {
    var root = document.documentElement;
    var cur = root.getAttribute('data-theme');
    if (!cur) cur = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('blueprint-theme', next); } catch (e) { /* 無法儲存時只在本次有效 */ }
  }

  /* ---------- 總覽 ---------- */

  function renderOverview() {
    var t = data.tests, kc = data.keep_cut_check, integ = data.integrity;
    var fcases = arr(get(data.datasets.network_formula, 'results.cases'));
    var fcount = { ok: 0, imperfect: 0, failed: 0 };
    fcases.forEach(function (c) { if (fcount[c.status] !== undefined) fcount[c.status]++; });
    var rs = get(data.datasets.RSI, 'results.loop.summary');
    var counts = get(kc, 'counts') || {};

    var tiles = el('div', { class: 'tiles' }, [
      t && isNum(t.ran)
        ? U.tile('藍圖單元測試', fmt(t.ran) + ' 項', t.ok ? [U.pill('good', '全數通過', 'check'), ' ' + fmt(t.seconds) + ' 秒'] : [U.pill('bad', '有失敗', 'cross'), ' 失敗 ' + fmt(t.failures) + '、錯誤 ' + fmt(t.errors)], { kind: t.ok ? 'good' : 'bad' })
        : U.tile('藍圖單元測試', '—', '打包時沒有執行測試'),
      data.keep_cut
        ? U.tile('18 輪實測', fmt(arr(data.keep_cut.rounds).length) + ' 輪', '留存 ' + fmt(counts.keep || 0) + ' · 混合 ' + fmt(counts.mixed || 0) + ' · 淘汰 ' + fmt(counts.cut || 0))
        : U.tile('18 輪實測', '—', '還沒有資料'),
      fcases.length
        ? U.tile('第五章案例', fmt(fcases.length) + ' 個', '成功 ' + fcount.ok + ' · 不完美 ' + fcount.imperfect + ' · 失敗 ' + fcount.failed)
        : U.tile('第五章案例', '—', '還沒有資料'),
      rs
        ? U.tile('第六章閉環', C.fmt(rs.score_initial, 3) + ' → ' + C.fmt(rs.score_final, 3), '接受 ' + fmt(rs.accepted) + ' · 回滾 ' + fmt(rs.rolled_back) + ' · 攔截 ' + fmt(rs.cheat_blocked))
        : U.tile('第六章閉環', '—', '還沒有資料'),
      integ && integ.manifest
        ? U.tile('既有檔案零改動', (integ.manifest.files - integ.manifest.mismatch) + ' / ' + integ.manifest.files, integ.manifest.mismatch === 0 ? U.pill('good', '雜湊全部相同', 'check') : U.pill('bad', integ.manifest.mismatch + ' 個檔案不同', 'cross'), { kind: integ.manifest.mismatch === 0 ? 'good' : 'bad' })
        : U.tile('既有檔案零改動', '—', '打包時沒有附基線清單')
    ]);

    var chapters = el('div', { class: 'chapters' }, K.CHAPTERS.map(function (c) {
      return el('article', { class: 'card chapter' }, [
        el('div', { class: 'row' }, [el('span', { class: 'chapter__n', text: '第 ' + c.n + ' 章' }), c.star ? U.pill('accent', '重點', null) : null]),
        el('h3', { class: 'chapter__name', text: c.name }),
        el('p', { class: 'small', text: c.idea }),
        el('p', { class: 'chapter__fix', text: '實測校準：' + c.fix }),
        el('div', { class: 'row' }, c.lands.map(function (id) {
          return el('button', { type: 'button', class: 'chip', title: '在框架樹中查看 ' + id, onclick: function () { state.treeSel = id; renderSection('framework'); document.getElementById('framework').scrollIntoView(); } }, el('span', { class: 'mono', text: id }));
        }))
      ]);
    }));

    return [
      U.sectionHead('總覽', null, '把研究思想落成四個可執行的套件：一個獨立對照區加三大支柱。這一頁展示的是實際執行的量測結果。'),
      el('div', { class: 'banner' }, [el('span', { class: 'banner__icon' }, U.icon('info')), el('div', { class: 'banner__body' }, [
        el('strong', { text: '規模聲明' }),
        el('div', { class: 'small', text: '四個套件是小規模的機制示範（小型網路、合成資料、少量種子），用來確認每個環節真的能在 PyTorch 張量上運作並通過對照，不是研究結論。各示範自己回報的限制列在對應區塊的下方。' })
      ])]),
      tiles, chapters
    ];
  }

  /* ---------- 框架樹 ---------- */

  function pkgInfo(id) {
    return arr(get(data, 'framework.packages')).filter(function (p) { return p.name === id; })[0] || null;
  }

  function headline(node) {
    // 每個套件挑一兩個最能代表它的實測數字（都取自示範輸出）
    var d = data.datasets;
    if (node.id === 'network.formula') {
      var cs = arr(get(d.network_formula, 'results.cases'));
      if (!cs.length) return null;
      var ok = cs.filter(function (c) { return c.status === 'ok'; }).length;
      return [['案例', cs.length + ' 個，其中 ' + ok + ' 個成功'], ['最高壓縮比', (function () { var v = cs.map(function (c) { return get(c, 'plugback.compression_ratio'); }).filter(isNum); return v.length ? fmt(Math.max.apply(null, v), 3) + ' 倍' : '—'; })()]];
    }
    if (node.id === 'RSI') { var s = get(d.RSI, 'results.loop.summary'); return s ? [['留出分數', fmt(s.score_initial, 3) + ' → ' + fmt(s.score_final, 3)], ['接受 / 回滾 / 攔截', fmt(s.accepted) + ' / ' + fmt(s.rolled_back) + ' / ' + fmt(s.cheat_blocked)]] : null; }
    if (node.id === 'RL') { var o = arr(get(d.RL, 'results.optimizers')); return o.length ? o.slice(0, 3).map(function (x) { return [x.name + ' 的狀態', C.fmtBytes(x.state_bytes)]; }) : null; }
    if (node.id === 'network.utils' || node.id === 'network') { var b = get(d.network, 'results.bpb'); return b ? [['BPB（較粗 → 切碎）', fmt(get(b, 'coarse.bpb')) + ' → ' + fmt(get(b, 'fine.bpb'))], ['候選架構', arr(get(d.network, 'results.arch_candidates')).length + ' 種']] : null; }
    if (node.id === 'traditional') { var l = get(d.traditional, 'results.litmus'); return l ? [['同預算對照', (get(l, 'candidate.name') || '候選') + ' ' + fmt(get(l, 'candidate.score')) + ' ／ ' + (get(l, 'baseline.name') || '基線') + ' ' + fmt(get(l, 'baseline.score'))]] : null; }
    return null;
  }

  /** 這個套件加上所有子套件的公開介面數。 */
  function subtreeSymbols(id) {
    return arr(get(data, 'framework.packages')).filter(function (p) { return p.name === id || p.name.indexOf(id + '.') === 0; })
      .reduce(function (a, p) { return a + arr(p.symbols).length; }, 0);
  }

  function symbolList(list) {
    return el('ul', { class: 'symlist' }, list.map(function (s) {
      return el('li', null, [el('span', { class: 'kind', text: s.kind === 'class' ? '類別' : '函式' }), el('span', { class: 'sym', text: s.name }),
        el('span', { class: 'doc', text: (s.doc || '（沒有說明文字）') + '　' + s.file + ':' + s.line })]);
    }));
  }

  function renderFramework() {
    var nodes = K.TREE.filter(function (n) { return n.id; });
    var sel = nodes.filter(function (n) { return n.id === state.treeSel; })[0] || nodes[0];
    var tree = el('div', { class: 'tree', role: 'tree', 'aria-label': '四大分區框架樹' });
    K.TREE.forEach(function (n) {
      if (n.group) { tree.appendChild(el('div', { class: 'tree__group', text: n.group })); return; }
      var info = pkgInfo(n.id);
      var idx = nodes.indexOf(n);
      var symCount = subtreeSymbols(n.id);
      tree.appendChild(el('button', {
        type: 'button', class: 'tree__node', role: 'treeitem', 'data-depth': n.depth, 'aria-selected': String(n.id === sel.id), 'aria-level': n.depth + 1,
        tabindex: n.id === sel.id ? 0 : -1, 'data-fid': 'tree:' + n.id,
        onclick: function () { ctx.set({ treeSel: n.id }, 'framework', 'tree:' + n.id); },
        onkeydown: function (e) {
          var d = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0;
          if (!d) return;
          e.preventDefault();
          var nx = nodes[Math.max(0, Math.min(nodes.length - 1, idx + d))];
          ctx.set({ treeSel: nx.id }, 'framework', 'tree:' + nx.id);
        }
      }, [
        el('span', { class: 'tree__name', text: n.id.split('.').pop() + '/' }),
        el('span', { class: 'tree__role', text: n.role }),
        n.star ? el('span', { class: 'tree__badge' }, U.pill('accent', '重點', null)) : null,
        el('span', { class: 'tree__badge' }, info && info.present ? U.pill('', symCount + ' 個介面', null) : U.pill('warn', '尚未落地', 'warn'))
      ]));
    });

    var info = pkgInfo(sel.id);
    var tests = arr(get(data, 'framework.test_files')).filter(function (t) { return t.path.split('/').pop().indexOf(sel.testPrefix) === 0; });
    var src = data.sources.filter(function (s) { return s.key === sel.dataset; })[0];
    var hl = headline(sel);
    var detail = [
      el('div', { class: 'row' }, [el('h3', { class: 'card__title mono', text: sel.id.replace(/\./g, '/') + '/' })].concat(sel.chapters.map(function (c) { return U.pill('', '第 ' + c + ' 章', null); }))),
      el('p', { class: 'muted', text: sel.role })
    ];
    if (!info || !info.present) {
      detail.push(U.emptyState('這個套件還沒有落地，或資料包裡沒有它的原始碼資訊', '重新打包後這裡會列出實際的類別與函式。', CMD_BUILD));
    } else {
      if (info.doc) detail.push(el('p', { class: 'small', text: info.doc.split('\n\n')[0].replace(/\s*\n\s*/g, '') }));
      detail.push(el('div', { class: 'tiles' }, [
        U.tile('原始碼', fmt(arr(info.files).length) + ' 個檔', fmt(info.lines) + ' 行'),
        U.tile('公開介面', fmt(subtreeSymbols(sel.id)) + ' 個', arr(info.symbols).length === subtreeSymbols(sel.id) ? '類別 ' + arr(info.symbols).filter(function (s) { return s.kind === 'class'; }).length + ' · 函式 ' + arr(info.symbols).filter(function (s) { return s.kind === 'function'; }).length : '含子套件'),
        U.tile('測試', tests.length ? fmt(tests.reduce(function (a, t) { return a + t.cases; }, 0)) + ' 項' : '—', tests.length ? tests.length + ' 個測試檔' : '沒有找到對應前綴的測試檔'),
        U.tile('示範資料', src && src.present ? '已產生' : '缺少', src && src.present ? (src.elapsed_sec !== null && src.elapsed_sec !== undefined ? '耗時 ' + fmt(src.elapsed_sec, 3) + ' 秒 · ' : '') + '種子 ' + fmt(src.seed) : (src && src.error) || '尚未執行', { kind: src && src.present ? null : 'warn' })
      ]));
      if (hl) detail.push(U.kv(hl));
      var classes = arr(info.symbols).filter(function (s) { return s.kind === 'class'; });
      var funcs = arr(info.symbols).filter(function (s) { return s.kind !== 'class'; });
      var children = nodes.filter(function (n) { return n.id.indexOf(sel.id + '.') === 0; });
      if (children.length) {
        // 上層套件本身只有說明，介面都在子套件裡
        detail.push(el('h4', { class: 'card__title', text: '子套件' }));
        detail.push(el('div', { class: 'row' }, children.map(function (c) {
          return el('button', { type: 'button', class: 'chip', onclick: function () { ctx.set({ treeSel: c.id }, 'framework', 'tree:' + c.id); } },
            [el('span', { class: 'mono', text: c.id.split('.').pop() + '/' }), el('span', { class: 'chip__count', text: subtreeSymbols(c.id) + ' 個介面' })]);
        })));
      }
      if (classes.length) {
        detail.push(el('h4', { class: 'card__title', text: '公開類別（直接由原始碼讀出）' }));
        detail.push(symbolList(classes));
      }
      if (funcs.length) {
        detail.push(el('details', { class: 'symmore', open: classes.length ? null : true }, [el('summary', { text: '公開函式 ' + funcs.length + ' 個' }), symbolList(funcs)]));
      }
      detail.push(el('p', { class: 'muted small' }, ['重跑這個套件的示範：', el('code', { text: 'python3 -B -m ' + sel.demo + ' --out <路徑>' })]));
    }
    return [
      U.sectionHead('四大分區框架樹', '第七章', '一個獨立對照區加三大支柱。點選節點可以看到這個套件實際落地了哪些類別、有幾項測試、示範量到什麼。'),
      el('div', { class: 'grid grid--side' }, [el('div', { class: 'card card--sticky' }, tree), el('div', { class: 'card stack' }, detail)])
    ];
  }

  /* ---------- 18 輪留存／淘汰 ---------- */

  var VERDICT = {
    keep: { kind: 'good', label: '留存', icon: 'check' },
    mixed: { kind: 'warn', label: '部分留存', icon: 'split' },
    cut: { kind: 'bad', label: '淘汰', icon: 'cross' }
  };
  var CLAIM = {
    supported: ['good', '封存檔支持需求書的說法', 'check'],
    partly: ['warn', '封存檔只部分支持', 'warn'],
    not_found: ['bad', '封存檔裡找不到依據', 'cross']
  };

  function kcCard(r) {
    var v = VERDICT[r.verdict] || { kind: '', label: String(r.verdict || '未判定'), icon: 'info' };
    var ev = arr(r.evidence);
    var claim = CLAIM[r.claim_check];
    var audited = get(r, 'audit.status') === 'independently_audited';
    return el('article', { class: 'card kc' }, [
      el('div', { class: 'kc__head' }, [
        el('div', null, [el('h3', { class: 'kc__title', text: r.title || r.id }), el('div', { class: 'kc__id', text: r.run_dir || r.id })]),
        U.pill(v.kind, v.label, v.icon)
      ]),
      r.question ? el('p', { class: 'kc__q', text: r.question }) : null,
      el('div', { class: 'kc__cols' }, [
        el('div', { class: 'kc__col kc__col--keep' }, [el('h4', null, [U.icon('check'), '留下來的']), arr(r.kept).length ? el('ul', null, arr(r.kept).map(function (t) { return el('li', { text: String(t) }); })) : el('p', { class: 'muted small', text: '沒有' })]),
        el('div', { class: 'kc__col kc__col--cut' }, [el('h4', null, [U.icon('cross'), '被淘汰的']), arr(r.cut).length ? el('ul', null, arr(r.cut).map(function (t) { return el('li', { text: String(t) }); })) : el('p', { class: 'muted small', text: '沒有' })])
      ]),
      el('div', { class: 'row' }, arr(r.blueprint_chapters).map(function (c) { return U.pill('', '第 ' + c + ' 章', null); })
        .concat(arr(r.lands_in).map(function (p) { return el('span', { class: 'pill mono', text: String(p) }); }))
        .concat([claim ? U.pill(claim[0], claim[1], claim[2]) : null,
                 audited ? U.pill('accent', '已獨立審計', 'shield') : U.pill('', '未獨立審計', null)])),
      el('details', null, [
        el('summary', { text: '證據 ' + ev.length + ' 筆與核對說明' }),
        el('div', { class: 'kc__ev' }, ev.map(function (e) {
          return el('div', { class: 'kc__evrow' }, [
            el('span', { text: e.label || '' }),
            el('span', { class: 'kc__evval', text: fmt(e.value, 6) + (e.unit ? ' ' + e.unit : '') }),
            el('span', { class: 'kc__evpath' }, [
              e.verified === true ? U.pill('good', '與封存檔相符', 'check') : e.verified === false ? U.pill('bad', '與封存檔不符', 'cross', e.verify_note) : U.pill('', '未核對', null),
              ' ' + (e.file || '') + ' › ' + (e.path || '')
            ])
          ]);
        })),
        r.request_claim ? el('p', { class: 'small', style: { 'margin-top': '8px' } }, [el('span', { class: 'muted', text: '需求書的說法：' }), String(r.request_claim)]) : null,
        r.claim_check_note ? el('p', { class: 'small' }, [el('span', { class: 'muted', text: '核對結果：' }), String(r.claim_check_note)]) : null,
        get(r, 'audit.note') ? el('p', { class: 'small' }, [el('span', { class: 'muted', text: '獨立審計的意見：' }), String(r.audit.note)]) : null
      ])
    ]);
  }

  function renderKeepCut() {
    var head = U.sectionHead('18 輪實測：留存與淘汰', '全部章節的實測校準', '每一輪對應 runs/ 底下一個封存的實驗目錄。判定以封存結果自己記錄的結論為準；每一筆證據都標明取自哪個檔案的哪個欄位，並在打包時逐筆拿回封存檔核對。');
    var kc = data.keep_cut;
    if (!kc) return [head, U.emptyState('還沒有 18 輪留存／淘汰資料', (get(data, 'keep_cut_check.error') ? '原因：' + data.keep_cut_check.error + '。' : '') + '這份資料放在 dashboard/data/keep_cut.json，有了之後重新打包即可。', CMD_BUILD)];
    var rounds = arr(kc.rounds);
    var chk = data.keep_cut_check || {};
    var counts = { keep: 0, mixed: 0, cut: 0 };
    rounds.forEach(function (r) { if (counts[r.verdict] !== undefined) counts[r.verdict]++; });

    var chapters = {};
    rounds.forEach(function (r) { arr(r.blueprint_chapters).forEach(function (c) { chapters[c] = true; }); });
    var q = state.kcQuery.trim().toLowerCase();
    var shown = rounds.filter(function (r) {
      if (state.kcVerdict !== 'all' && r.verdict !== state.kcVerdict) return false;
      if (state.kcChapter !== 'all' && arr(r.blueprint_chapters).map(String).indexOf(String(state.kcChapter)) < 0) return false;
      if (q) {
        var hay = [r.id, r.title, r.question, r.run_dir].concat(arr(r.kept), arr(r.cut), arr(r.lands_in)).join(' ').toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });

    // 篩選列：放在它所影響的內容上方，同一列
    var filters = el('div', { class: 'row' }, [
      U.chipGroup('依判定篩選', [
        { id: 'all', label: '全部', count: rounds.length }, { id: 'keep', label: '留存', count: counts.keep, icon: 'check' },
        { id: 'mixed', label: '部分留存', count: counts.mixed, icon: 'split' }, { id: 'cut', label: '淘汰', count: counts.cut, icon: 'cross' }
      ], state.kcVerdict, function (id) { ctx.set({ kcVerdict: id }, 'keepcut', 'kcv:' + id); }, 'kcv'),
      el('label', { class: 'row small' }, [el('span', { class: 'muted', text: '章節' }), (function () {
        var s = el('select', { class: 'btn btn--sm', 'data-fid': 'kc-chapter', onchange: function (e) { ctx.set({ kcChapter: e.target.value }, 'keepcut', 'kc-chapter'); } },
          [el('option', { value: 'all', text: '全部章節' })].concat(Object.keys(chapters).sort().map(function (c) { return el('option', { value: c, text: '第 ' + c + ' 章' }); })));
        s.value = String(state.kcChapter);
        return s;
      })()]),
      el('input', { type: 'search', class: 'btn btn--sm', style: { 'min-width': '180px', cursor: 'text' }, placeholder: '搜尋名稱或做法', 'aria-label': '搜尋輪次', value: state.kcQuery, 'data-fid': 'kc-q',
        oninput: function (e) { ctx.set({ kcQuery: e.target.value }, 'keepcut', 'kc-q'); } }),
      el('span', { class: 'spacer' }),
      el('span', { class: 'muted small num', 'aria-live': 'polite', text: '顯示 ' + shown.length + ' / ' + rounds.length + ' 輪' })
    ]);

    // 判定分佈（整體的一條分段長條；點選即篩選）
    var total = rounds.length || 1;
    var seg = el('div', { class: 'segbar', role: 'group', 'aria-label': '判定分佈' }, ['keep', 'mixed', 'cut'].map(function (k) {
      if (!counts[k]) return null;
      return el('button', { type: 'button', class: 'segbar__seg segbar__seg--' + k, style: { flex: counts[k] + ' 0 0' }, title: VERDICT[k].label + ' ' + counts[k] + ' 輪（' + fmtPct(counts[k] / total, 0) + '）',
        onclick: function () { ctx.set({ kcVerdict: state.kcVerdict === k ? 'all' : k }, 'keepcut'); } }, VERDICT[k].label + ' ' + counts[k]);
    }));

    var checkBanner = null;
    if (isNum(chk.evidence_total)) {
      var okAll = chk.evidence_verified === chk.evidence_total && !arr(chk.sha_mismatch).length;
      checkBanner = el('div', { class: 'banner ' + (okAll ? 'banner--good' : 'banner--bad') }, [
        el('span', { class: 'banner__icon' }, U.icon(okAll ? 'check' : 'cross')),
        el('div', { class: 'banner__body' }, [
          el('strong', { text: '證據核對：' + chk.evidence_verified + ' / ' + chk.evidence_total + ' 筆與封存 JSON 完全相符' }),
          arr(chk.evidence_failed).length ? el('ul', null, arr(chk.evidence_failed).slice(0, 8).map(function (f) { return el('li', { text: (f.round || '') + '｜' + (f.label || '') + '：' + (f.note || '') }); })) : null,
          arr(chk.sha_mismatch).length ? el('div', { class: 'small', text: '來源檔雜湊不符：' + arr(chk.sha_mismatch).map(function (s) { return s.file; }).join('、') }) : null
        ])
      ]);
    }

    var list = shown.length
      ? el('div', { class: 'kc-list' }, shown.map(kcCard))
      : el('div', { class: 'state', role: 'status' }, [
          el('div', { class: 'state__title', text: '沒有符合條件的輪次' }),
          el('p', { class: 'muted', text: '目前的篩選條件把 ' + rounds.length + ' 輪全部排除了。' }),
          el('button', { type: 'button', class: 'btn', 'data-fid': 'kc-clear', onclick: function () { ctx.set({ kcVerdict: 'all', kcChapter: 'all', kcQuery: '' }, 'keepcut', 'kcv:all'); } }, '清除篩選')
        ]);

    return [head, checkBanner, el('div', { class: 'card stack' }, [seg, filters]), list,
      get(kc, 'meta.note') ? el('p', { class: 'muted small', text: String(kc.meta.note) }) : null];
  }

  /* ---------- 路線與紅線 ---------- */

  function renderRoadmap() {
    return [
      U.sectionHead('演進路線與紅線', null, '從現在的主線到最終的閉環，分三個階段；每個階段都受同一組工程紅線約束。'),
      el('div', { class: 'road' }, K.ROADMAP.map(function (s) {
        return el('article', { class: 'card road__stage' }, [
          el('div', { class: 'row' }, [el('span', { class: 'road__tag', text: s.tag }), U.pill('', s.chapter, null)]),
          el('h3', { class: 'card__title', text: s.name }),
          el('dl', null, [
            el('dt', { text: '要回答的問題' }), el('dd', { text: s.question }),
            el('dt', { text: '完成條件' }), el('dd', { text: s.done }),
            el('dt', { text: '主要風險' }), el('dd', { text: s.risk }),
            el('dt', { text: '這次落地到哪裡' }), el('dd', { text: s.here })
          ])
        ]);
      })),
      U.card('紅線與工程防坑檢核表', '每一條約束都有負責執行它的位置', el('ul', { class: 'checklist' }, K.REDLINES.map(function (r) {
        return el('li', null, [U.icon('shield'), el('div', null, [el('div', { text: r.rule }), el('div', { class: 'where', text: r.where })])]);
      })))
    ];
  }

  /* ---------- 資料來源與自檢 ---------- */

  function renderSources() {
    var t = data.tests, integ = data.integrity;
    var srcCards = data.sources.length ? el('div', { class: 'srcgrid' }, data.sources.map(function (s) {
      return el('div', { class: 'src' }, [
        el('div', { class: 'row' }, [el('span', { class: 'src__name', text: s.module || s.key }), s.present ? U.pill('good', '已載入', 'check') : U.pill('warn', '缺少', 'warn')]),
        el('div', { class: 'muted', text: s.file || '' }),
        s.present ? el('div', { text: '產生時間 ' + (s.generated_at ? String(s.generated_at).replace('T', ' ').slice(0, 19) : '不明') + ' · 種子 ' + fmt(s.seed) + ' · ' + (s.device || '裝置不明') + ' · ' + fmt(s.elapsed_sec, 3) + ' 秒' }) : el('div', { text: s.error || '' }),
        s.scale_note ? el('div', { class: 'muted', text: '規模：' + s.scale_note }) : null,
        s.sha256 ? el('div', { class: 'muted mono', title: s.sha256, text: 'sha256 ' + String(s.sha256).slice(0, 16) + '…' }) : null
      ]);
    })) : U.emptyState('資料包裡沒有來源清單', null, CMD_BUILD);

    var testCard = U.card('單元測試', t && t.command ? t.command : 'tests/blueprint', t && isNum(t.ran) ? [
      el('div', { class: 'row' }, [t.ok ? U.pill('good', '全數通過', 'check') : U.pill('bad', '有失敗', 'cross'), el('span', { class: 'num', text: '共 ' + fmt(t.ran) + ' 項 · ' + fmt(t.seconds) + ' 秒' + (t.skipped ? ' · 略過 ' + t.skipped : '') })]),
      Object.keys(t.by_prefix || {}).length ? C.dataTable(null, [{ label: '測試檔前綴' }, { label: '通過', num: true }, { label: '總數', num: true }], Object.keys(t.by_prefix).sort().map(function (k) { return [k, fmt(t.by_prefix[k].ok), fmt(t.by_prefix[k].total)]; })) : null,
      arr(t.failed_tests).length ? el('ul', null, arr(t.failed_tests).map(function (x) { return el('li', { class: 'small', text: x }); })) : null
    ] : U.emptyState('打包時沒有執行測試', '加上 --run-tests 重新打包，結果就會出現在這裡。', CMD_FULL));

    var integCard = U.card('既有檔案零改動檢查', '動工前留下的基線與現在逐檔比對', integ ? [
      U.kv([
        integ.manifest ? ['雜湊清單', el('span', null, [(integ.manifest.files - integ.manifest.mismatch) + ' / ' + integ.manifest.files + ' 個檔案相同（其中封存 JSON ' + fmt(integ.manifest.sealed_json) + ' 份）　', integ.manifest.mismatch === 0 ? U.pill('good', '零改動', 'check') : U.pill('bad', '有改動', 'cross')])] : null,
        integ.snapshot ? ['原始碼快照 source_snapshot()', integ.snapshot.error ? integ.snapshot.error : el('span', null, [(integ.snapshot.files - integ.snapshot.mismatch) + ' / ' + integ.snapshot.files + ' 個檔案相同　', integ.snapshot.mismatch === 0 ? U.pill('good', '零改動', 'check') : U.pill('bad', '有改動', 'cross')])] : null,
        integ.git ? ['git 工作區', integ.git.error ? integ.git.error : el('span', null, ['HEAD ' + String(integ.git.head || '').slice(0, 7) + '；新增的檔案 ' + fmt(integ.git.untracked) + ' 個；既有檔案被改動 ' + arr(integ.git.modified_or_deleted).length + ' 項　', arr(integ.git.modified_or_deleted).length === 0 ? U.pill('good', '沒有改動既有檔案', 'check') : U.pill('bad', '有既有檔案被改動', 'cross')])] : null,
        ['檢查時間', integ.checked_at ? String(integ.checked_at).replace('T', ' ').slice(0, 19) : null]
      ]),
      integ.manifest && arr(integ.manifest.details).length ? el('ul', null, integ.manifest.details.map(function (d) { return el('li', { class: 'small', text: d.file + '：' + d.problem }); })) : null
    ] : U.emptyState('打包時沒有附基線', '加上 --manifest 與 --snapshot 兩個基線檔重新打包，結果就會出現在這裡。'));

    return [
      U.sectionHead('資料來源與自檢', null, '這一頁每個數字的出處。全部資料都可以用一條指令重新產生。'),
      srcCards,
      el('div', { class: 'grid grid--2' }, [testCard, integCard]),
      U.card('重新產生這一頁的資料', '在專案根目錄執行；只會寫入 dashboard/data/', [
        el('code', { class: 'state__cmd', text: CMD_FULL }),
        el('p', { class: 'muted small', text: '產生後重新整理這一頁即可。完整設計請讀專案根目錄的 BLUEPRINT.md 與 docs/BLUEPRINT_SPEC.md。' })
      ])
    ];
  }

  /* ---------- 章節導覽：捲動時標示目前所在的區塊 ---------- */

  var observer = null;
  function observeSections() {
    var links = {};
    Array.prototype.forEach.call(document.querySelectorAll('#sectionNav a'), function (a) { links[a.getAttribute('href').slice(1)] = a; });
    if (observer) observer.disconnect();
    if (!('IntersectionObserver' in window)) return;
    var visible = {};
    observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { visible[en.target.id] = en.isIntersecting; });
      var cur = ORDER.filter(function (id) { return visible[id]; })[0];
      Object.keys(links).forEach(function (id) { if (id === cur) links[id].setAttribute('aria-current', 'true'); else links[id].removeAttribute('aria-current'); });
    }, { rootMargin: '-110px 0px -55% 0px' });
    ORDER.forEach(function (id) { if (sections[id]) observer.observe(sections[id]); });
  }

  /* ---------- 視窗尺寸改變時重畫圖表（寬度變了才重畫） ---------- */
  var lastWidth = window.innerWidth, resizeTimer = null;
  window.addEventListener('resize', function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      if (window.innerWidth === lastWidth) return;
      lastWidth = window.innerWidth;
      ['formula', 'rsi', 'support'].forEach(function (id) { renderSection(id); });
    }, 160);
  });

  /* ---------- 啟動 ---------- */

  function boot() {
    document.getElementById('btnImport').addEventListener('click', pickFile);
    document.getElementById('fileInput').addEventListener('change', onFile);
    document.getElementById('btnTheme').addEventListener('click', toggleTheme);
    document.getElementById('btnReset').addEventListener('click', function () {
      importError = null; origin = builtin ? 'builtin' : 'none'; data = normalize(builtin); resetSelection(); renderAll();
    });

    var raw = window.BLUEPRINT_DATA;
    if (raw === undefined) {            // 資料檔不存在：空白狀態
      origin = 'none'; data = normalize(null);
    } else {
      bootProblems = validate(raw);
      if (bootProblems.length) { origin = 'none'; data = normalize(null); }
      else { builtin = raw; origin = 'builtin'; data = normalize(raw); }
    }
    renderAll();
  }

  try { boot(); }
  catch (e) {
    // 最後一道防線：啟動本身失敗時，至少告訴使用者發生了什麼、可以怎麼辦
    fill(main, U.errorState('看板啟動失敗', (e && e.message ? e.message : '未知錯誤') + '。請重新整理；若持續發生，重新產生資料：' + CMD_FULL,
      [el('button', { type: 'button', class: 'btn', onclick: function () { location.reload(); } }, '重新整理')]));
    if (window.console) console.error(e);
  }
})();
