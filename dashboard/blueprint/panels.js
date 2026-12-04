/* ==========================================================================
   藍圖看板 · 資料面板（第五章互動演示、第六章閉環、支撐模組）
   對外提供全域物件 BPPanels。每個 render 函式接收 ctx：
     ctx.data    資料包（各資料集可能是 null）
     ctx.state   介面狀態（選中的案例、步驟、輪次等）
     ctx.set     更新狀態並重畫指定區塊：ctx.set({ step: 2 }, 'formula')
     ctx.mount   登記「節點放進頁面後才執行」的工作（圖表需要先量到寬度）
     ctx.srcError(key)  某份資料缺少時的原因文字
   所有數值都直接取自示範輸出；缺值顯示「—」，不會被當成 0。
   ========================================================================== */
(function (global) {
  'use strict';
  var C = global.BPCharts, U = global.BPUI;
  var el = C.el, fmt = C.fmt, fmtPct = C.fmtPct, fmtBytes = C.fmtBytes, isNum = C.isNum;
  var get = U.get, arr = U.arr;

  var CMD_BUILD = 'python3 -B dashboard/tools/build_blueprint_data.py --run-demos';

  /** 資料集缺少時的共用空白狀態。 */
  function missing(ctx, key, what) {
    var why = ctx.srcError(key);
    return U.emptyState('還沒有' + what + '的示範資料',
      (why ? '原因：' + why + '。' : '') + '在專案根目錄執行下面的指令，會重新跑示範並更新這一頁的資料：', CMD_BUILD);
  }

  /** 把兩個等長陣列組成 [[x, y], ...]；長度不一致時取較短者。 */
  function zip(xs, ys) {
    var out = [];
    xs = arr(xs); ys = arr(ys);
    for (var i = 0; i < Math.min(xs.length, ys.length); i++) if (isNum(xs[i])) out.push([xs[i], isNum(ys[i]) ? ys[i] : null]);
    return out;
  }

  /** 一維數列 → [[1, v1], [2, v2], ...]；若是多個種子的二維陣列就逐點取平均。 */
  function indexed(values, start) {
    values = arr(values);
    var base = start === undefined ? 1 : start;
    if (values.length && Array.isArray(values[0])) {
      var n = Math.max.apply(null, values.map(function (v) { return v.length; }));
      var out = [];
      for (var i = 0; i < n; i++) {
        var sum = 0, cnt = 0;
        values.forEach(function (v) { if (isNum(v[i])) { sum += v[i]; cnt++; } });
        out.push([i + base, cnt ? sum / cnt : null]);
      }
      return out;
    }
    return values.map(function (v, i) { return [i + base, isNum(v) ? v : null]; });
  }

  function flatNumbers(v) {
    var out = [];
    (function walk(x) {
      if (Array.isArray(x)) x.forEach(walk);
      else if (x && typeof x === 'object') Object.keys(x).forEach(function (k) { walk(x[k]); });
      else if (isNum(x)) out.push(x);
    })(v);
    return out;
  }

  function boolPill(v, yes, no) {
    if (v === true) return U.pill('good', yes || '是', 'check');
    if (v === false) return U.pill('bad', no || '否', 'cross');
    return U.pill('', '沒有資料', 'info');
  }

  function arrow(a, b, f) { return (f || fmt)(a) + ' → ' + (f || fmt)(b); }

  /* ======================================================================
     第五章：激活路徑提取 → 顯式公式蒸餾 → 物理回插
     ====================================================================== */

  var STEPS = [
    { name: '訓練好的網路', who: '小型網路' },
    { name: '抽出激活路徑', who: 'ActivationTicketExtractor' },
    { name: '行為模仿', who: 'PathImitator' },
    { name: '擬合顯式公式', who: 'SymbolicFormulaDistiller' },
    { name: '物理回插', who: 'PlugBackSurgery' }
  ];
  var CASE_STATUS = { ok: ['good', '成功', 'check'], imperfect: ['warn', '不完美', 'warn'], failed: ['bad', '失敗', 'cross'] };

  function caseStatusPill(s) {
    var d = CASE_STATUS[s];
    return d ? U.pill(d[0], d[1], d[2]) : U.pill('', s ? String(s) : '狀態未知', 'info');
  }

  function stepMetric(c, i) {
    if (i === 0) return '留出得分 ' + fmt(get(c, 'network.heldout_score'), 6);
    if (i === 1) return fmt(get(c, 'ticket.mask_size')) + ' / ' + fmt(get(c, 'ticket.layer_width')) + ' 個神經元';
    if (i === 2) return '留出誤差 ' + fmt(get(c, 'imitation.heldout_error'));
    if (i === 3) return fmt(get(c, 'formula.n_terms')) + ' 項';
    return '得分保留 ' + fmtPct(get(c, 'plugback.score_retention'), 2);
  }

  function neuronGrid(c) {
    var width = get(c, 'ticket.layer_width');
    var on = {};
    flatNumbers(get(c, 'ticket.neuron_indices')).forEach(function (i) { on[i] = true; });
    if (!isNum(width) || width <= 0) return el('p', { class: 'muted small', text: '資料裡沒有這一層的寬度，無法畫出神經元格。' });
    if (width > 768) return el('p', { class: 'muted small', text: '這一層有 ' + fmt(width) + ' 個神經元，數量太多不逐格顯示；被選中的索引：' + Object.keys(on).join('、') });
    var grid = el('div', { class: 'neurons', role: 'img', 'aria-label': '這一層共 ' + width + ' 個神經元，其中 ' + Object.keys(on).length + ' 個被選中' });
    for (var i = 0; i < width; i++) grid.appendChild(el('span', { class: 'neuron' + (on[i] ? ' neuron--on' : ''), title: '神經元 ' + i + (on[i] ? '（被選中）' : '') }));
    return el('div', { class: 'stack' }, [grid, el('div', { class: 'legend' }, [
      el('span', { class: 'legend__item legend__item--static' }, [el('span', { class: 'legend__key legend__key--box', style: { color: 'var(--s-1)' } }), el('span', { text: '被選中的神經元' })]),
      el('span', { class: 'legend__item legend__item--static' }, [el('span', { class: 'legend__key legend__key--box', style: { color: 'var(--surface-3)' } }), el('span', { text: '其餘神經元' })])
    ])]);
  }

  function stepDetail(ctx, c, step, merge) {
    var p = function (t) { return el('p', { class: 'muted', text: t }); };
    if (step === 0) return [
      p('一個真的用梯度訓練出來的小網路，學會了上面這條已知規律。之後每一步都以它的實際行為為準，不是以規律本身為準。'),
      U.kv([['參數量', fmt(get(c, 'network.params'))], ['輸入維度', fmt(get(c, 'input_dim'))],
            ['留出資料上的得分', fmt(get(c, 'network.heldout_score'), 6)], ['得分的算法', get(c, 'network.score_name')]])
    ];
    if (step === 1) return [
      p('餵入這個問題的輸入，用前向鉤子統計每個神經元的激活強度，選出最活躍的子路徑，得到一張結構化的稀疏遮罩。'),
      U.kv([['所在的層', get(c, 'ticket.layer')], ['遮罩大小', fmt(get(c, 'ticket.mask_size')) + ' / ' + fmt(get(c, 'ticket.layer_width'))],
            ['探測用的輸入筆數', fmt(get(c, 'ticket.probe_inputs'))],
            get(c, 'ticket.selection_rule') ? ['選取規則', get(c, 'ticket.selection_rule')] : null,
            isNum(get(c, 'ticket.sufficiency_error')) ? ['只保留這些神經元時的輸出誤差', fmt(get(c, 'ticket.sufficiency_error'))] : null,
            isNum(get(c, 'ticket.random_same_size_ablation_output_error')) ? ['對照：切掉同數量的隨機神經元', '輸出誤差 ' + fmt(get(c, 'ticket.random_same_size_ablation_output_error'))] : null]),
      neuronGrid(c),
      merge ? el('div', { class: 'banner' }, [el('span', { class: 'banner__icon' }, U.icon('split')), el('div', { class: 'banner__body' }, [
        el('strong', { text: '子路徑直接合併進另一個同結構的模組' }),
        el('div', { class: 'small', text: (merge.description || '') }),
        el('div', { class: 'num', text: (merge.score_name || '得分') + '：' + arrow(merge.score_before_merge, merge.score_after_merge) }),
        isNum(merge.control_score_after_merge) ? el('div', { class: 'num small', text: '對照（' + (merge.control_description || '搬隨機神經元') + '）：合併後 ' + fmt(merge.control_score_after_merge) }) : null,
        isNum(merge.host_task_b_score_before) ? el('div', { class: 'num small', text: '主模組原本的能力：' + arrow(merge.host_task_b_score_before, merge.host_task_b_score_after) }) : null
      ])]) : null
    ];
    if (step === 2) return [
      p('先不談公式：訓練一個小模型，只模仿這條子路徑的輸出，確認它的行為可以被獨立重現。'),
      U.kv([['誤差種類', get(c, 'imitation.error_name')], ['訓練資料上的誤差', fmt(get(c, 'imitation.train_error'))],
            ['留出資料上的誤差', fmt(get(c, 'imitation.heldout_error'))]])
    ];
    if (step === 3) return [
      p('用顯式基函數庫做稀疏擬合，自動篩掉不需要的項，得到一條人看得懂、也可以直接呼叫的公式。'),
      el('div', { class: 'formula', 'aria-label': '擬合出的公式', text: get(c, 'formula.text') || '（資料裡沒有公式字串）' }),
      U.kv([['保留的項數', fmt(get(c, 'formula.n_terms')) + ' / 基函數庫 ' + fmt(get(c, 'formula.library_size')) + ' 項'],
            ['擬合誤差', fmt(get(c, 'formula.fit_error'))], ['留出資料上的誤差', fmt(get(c, 'formula.heldout_error'))],
            isNum(get(c, 'formula.truth_heldout_error')) ? ['公式相對真實規律的誤差', fmt(get(c, 'formula.truth_heldout_error'))] : null,
            get(c, 'formula.form_recovered') === null ? null : ['是否還原出真實的公式形式', get(c, 'formula.form_recovered') === true ? U.pill('good', '主要項與真實形式一致', 'check')
              : get(c, 'formula.expressible_in_library') === false ? U.pill('warn', '真實形式不在基函數庫裡，只能近似', 'warn') : U.pill('warn', '主要項與真實形式不一致', 'warn')],
            arr(get(c, 'formula.expected_terms')).length ? ['真實形式的項', arr(get(c, 'formula.expected_terms')).join('、')] : null,
            arr(get(c, 'formula.major_terms')).length ? ['擬合出的主要項', arr(get(c, 'formula.major_terms')).join('、')] : null]),
      get(c, 'formula.error_name') ? el('p', { class: 'muted small', text: '誤差種類：' + get(c, 'formula.error_name') }) : null
    ];
    // 第 5 步：物理回插
    var pb = get(c, 'plugback') || {};
    var ctls = [get(c, 'control'), get(c, 'control_alt')].filter(Boolean);
    var ctl = ctls[0] || null;
    var cmpTable = ctls.length ? C.dataTable('把同一個位置換成錯誤的公式，再做一次回插（留出資料）',
      [{ label: '接回去的公式' }, { label: '公式內容' }, { label: '回插後輸出誤差', num: true }, { label: '得分保留率', num: true }],
      [['擬合出的公式', get(c, 'formula.text') || '—', fmt(pb.plugged_output_error), fmtPct(pb.score_retention, 2)]].concat(ctls.map(function (k) {
        return [(k.description || '對照').replace(/^錯誤公式：/, '對照：'), k.formula_text || '—', fmt(isNum(k.plugged_output_error) ? k.plugged_output_error : k.heldout_error), fmtPct(k.score_retention, 2)];
      }))) : null;
    return [
      p('把原本的神經元子路徑遮罩歸零，把公式接回前向計算圖，然後端到端重新量測。'),
      el('div', { class: 'tiles' }, [
        U.tile('只切掉、不接公式', fmt(pb.ablated_output_error), '輸出誤差；越大代表這條路徑越重要' + (isNum(pb.score_ablated) ? '。此時得分只剩 ' + fmt(pb.score_ablated) : '')),
        U.tile('接上公式後', fmt(pb.plugged_output_error), '輸出誤差'),
        U.tile('任務得分保留率', fmtPct(pb.score_retention, 2), '留出得分 ' + fmt(pb.score_original, 6) + ' → ' + fmt(pb.score_plugged, 6)),
        U.tile('位元組壓縮比', isNum(pb.compression_ratio) ? fmt(pb.compression_ratio, 3) : '—', fmtBytes(pb.replaced_bytes) + ' → ' + fmtBytes(pb.formula_bytes), { unit: isNum(pb.compression_ratio) ? '倍' : null })
      ]),
      el('div', { class: 'row' }, [el('span', { class: 'muted small', text: '手術還原後權重逐位相同：' }), boolPill(pb.restored_bit_exact, '是', '否')]),
      ctl ? el('div', { class: 'stack' }, [el('h4', { class: 'card__title', text: '對照：換成錯誤的公式' }), cmpTable,
        pb.error_name ? el('p', { class: 'muted small', text: '輸出誤差種類：' + pb.error_name }) : null])
        : el('p', { class: 'muted small', text: '這個案例沒有附對照資料。' })
    ];
  }

  function renderFormula(ctx) {
    var head = U.sectionHead('公式蒸餾互動演示', '第五章 · 重點與主要故事',
      '從一個真的訓練出來的小網路開始，依序抽出激活路徑、模仿、擬合成顯式公式，最後把公式塞回網路。每一步的數字都是實際執行的量測結果，失敗與不完美的案例照樣保留。');
    var ds = ctx.data.datasets.network_formula;
    if (!ds) return [head, missing(ctx, 'network_formula', '第五章')];
    var cases = arr(get(ds, 'results.cases'));
    if (!cases.length) return [head, U.emptyState('示範資料裡沒有任何案例', 'results.cases 是空的，請重新產生資料。', CMD_BUILD)];

    var st = ctx.state;
    var cur = cases.filter(function (c) { return c.id === st.caseId; })[0] || cases[0];
    var step = Math.max(0, Math.min(STEPS.length - 1, st.step));

    // 案例選擇
    var caseChips = U.chipGroup('選擇案例', cases.map(function (c) {
      var d = CASE_STATUS[c.status];
      return { id: c.id, label: c.title || c.id, icon: d ? d[2] : 'info' };
    }), cur.id, function (id) { ctx.stopPlay('formula'); ctx.set({ caseId: id }, 'formula'); }, 'case');

    // 流程步驟
    var steps = el('div', { class: 'steps', role: 'tablist', 'aria-label': '流程步驟' }, STEPS.map(function (s, i) {
      return el('button', {
        type: 'button', class: 'step', role: 'tab', 'aria-selected': String(i === step), tabindex: i === step ? 0 : -1,
        'data-done': String(i < step), 'data-fid': 'step:' + i,
        onclick: function () { ctx.stopPlay('formula'); ctx.set({ step: i }, 'formula'); },
        onkeydown: function (e) {
          var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
          if (!d) return;
          e.preventDefault(); ctx.stopPlay('formula');
          ctx.set({ step: Math.max(0, Math.min(STEPS.length - 1, i + d)) }, 'formula', 'step:' + Math.max(0, Math.min(STEPS.length - 1, i + d)));
        }
      }, [el('span', { class: 'step__n', text: '第 ' + (i + 1) + ' 步 · ' + s.who }), el('span', { class: 'step__name', text: s.name }), el('span', { class: 'step__metric', text: stepMetric(cur, i) })]);
    }));
    var playing = ctx.isPlaying('formula');
    var controls = el('div', { class: 'row' }, [
      el('button', { type: 'button', class: 'btn btn--sm', 'data-fid': 'f-prev', disabled: step === 0, onclick: function () { ctx.stopPlay('formula'); ctx.set({ step: step - 1 }, 'formula'); } }, [U.icon('prev'), '上一步']),
      el('button', { type: 'button', class: 'btn btn--sm', 'data-fid': 'f-next', disabled: step === STEPS.length - 1, onclick: function () { ctx.stopPlay('formula'); ctx.set({ step: step + 1 }, 'formula'); } }, ['下一步', U.icon('next')]),
      el('button', {
        type: 'button', class: 'btn btn--sm', 'data-fid': 'f-play', 'aria-pressed': String(playing),
        onclick: function () {
          if (ctx.isPlaying('formula')) { ctx.stopPlay('formula'); ctx.set({}, 'formula'); return; }
          // 從頭播放：每 1.8 秒前進一步，到最後一步自動停止
          ctx.startPlay('formula', 1800, function () {
            if (ctx.state.step >= STEPS.length - 1) return false;
            ctx.set({ step: ctx.state.step + 1 }, 'formula');
            return ctx.state.step < STEPS.length - 1;
          });
          ctx.set({ step: step >= STEPS.length - 1 ? 0 : step }, 'formula');
        }
      }, [U.icon(playing ? 'pause' : 'play'), playing ? '暫停' : '自動播放'])
    ]);

    // 右側：輸出比較圖。公式曲線在第 4 步之後才出現
    var plotHost = el('div');
    var smp = get(cur, 'samples');
    var series = [];
    if (smp && arr(smp.x).length) {
      series.push({ key: 'truth', name: '真實規律', color: 'var(--s-ref)', points: zip(smp.x, smp.truth) });
      series.push({ key: 'network', name: '原網路的輸出', color: 'var(--s-1)', points: zip(smp.x, smp.network) });
      if (step >= 3) series.push({ key: 'formula', name: '公式的輸出', color: 'var(--s-2)', points: zip(smp.x, smp.formula) });
    }
    var plotBody;
    if (series.length) {
      plotBody = plotHost;
      ctx.mount(function () {
        C.lineChart(plotHost, {
          series: series, hidden: st.hiddenSeries, height: 280,
          xLabel: smp.x_label || 'x', yLabel: '輸出', caption: '沿一維切線取樣的輸出比較（' + (cur.title || cur.id) + '）'
        });
      });
    } else {
      plotBody = U.emptyState('這個案例沒有附取樣點', '示範輸出的 samples 欄位是空的，無法畫出比較圖。');
    }

    var detail = U.card('第 ' + (step + 1) + ' 步：' + STEPS[step].name, STEPS[step].who, stepDetail(ctx, cur, step, get(ds, 'results.merge')));
    var plot = U.card('輸出比較', step >= 3 ? '真實規律、原網路與公式三者並列' : '真實規律與原網路；公式曲線在第 4 步出現', plotBody);

    // 全部案例一覽：失敗與不完美的案例一樣列出
    var summary = C.dataTable('全部案例一覽（含不完美與失敗的案例）', [
      { label: '案例' }, { label: '狀態', nowrap: true }, { label: '真實規律' }, { label: '擬合出的公式' },
      { label: '公式留出誤差', num: true }, { label: '得分保留率', num: true }, { label: '壓縮比', num: true }
    ], cases.map(function (c) {
      var d = CASE_STATUS[c.status];
      return [c.title || c.id, d ? d[1] : String(c.status || '未知'), c.true_rule || '—', get(c, 'formula.text') || '—',
        fmt(get(c, 'formula.heldout_error')), fmtPct(get(c, 'plugback.score_retention'), 2),
        isNum(get(c, 'plugback.compression_ratio')) ? fmt(get(c, 'plugback.compression_ratio'), 3) + ' 倍' : '—'];
    }));

    var statusRule = get(ds, 'results.status_rule');
    var caseNote = cur.note ? String(cur.note) : '';
    if (statusRule && caseNote.indexOf(String(statusRule)) === 0) caseNote = caseNote.slice(String(statusRule).length).trim();
    return [
      head,
      el('div', { class: 'card stack' }, [
        el('div', { class: 'row' }, [caseChips]),
        el('div', { class: 'row' }, [el('strong', { text: cur.title || cur.id }), caseStatusPill(cur.status), el('span', { class: 'spacer' }), controls]),
        el('div', { class: 'formula formula--truth', 'aria-label': '這個案例的真實規律' }, [el('span', { class: 'muted small', text: '真實規律　' }), cur.true_rule || '—']),
        caseNote ? el('p', { class: 'muted small', text: caseNote }) : null,
        steps
      ]),
      el('div', { class: 'grid grid--side' }, [detail, plot]),
      el('div', { class: 'card stack' }, [summary, statusRule ? el('p', { class: 'muted small', text: '狀態判定規則（寫在程式裡，事先固定）：' + String(statusRule) }) : null]),
      U.caveats(ds.caveats, '第五章示範自己回報的限制')
    ];
  }

  /* ======================================================================
     第六章：置信度定位 ＋ 正負回饋 SWE ＋ 外部驗證器
     ====================================================================== */

  var DECISION = {
    accepted: { kind: 'good', label: '接受', icon: 'check', shape: 'circle', color: 'var(--good)' },
    rolled_back: { kind: 'warn', label: '回滾', icon: 'back', shape: 'diamond', color: 'var(--warn)' },
    cheat_blocked: { kind: 'bad', label: '攔截作弊', icon: 'shield', shape: 'square', color: 'var(--bad)' }
  };
  function decisionPill(d) {
    var m = DECISION[d];
    return m ? U.pill(m.kind, m.label, m.icon) : U.pill('', d ? String(d) : '沒有決定', 'info');
  }

  /** 這一輪實際改動了幾個純量參數（不同版本的輸出欄位名稱不同）。 */
  function editedCount(r) {
    if (isNum(r.edited_scalars)) return r.edited_scalars;
    if (isNum(r.edited_params)) return r.edited_params;
    return null;
  }

  function loopDiagram(r) {
    var sel = arr(r.selected), dir = arr(r.direction);
    var confs = sel.map(function (s) { return s.confidence; }).filter(isNum);
    var plus = dir.filter(function (d) { return d > 0; }).length, minus = dir.filter(function (d) { return d < 0; }).length;
    var nodes = [
      { name: '追蹤', who: 'NeuronConfidenceTracker', val: '記錄各層激活統計與模型自評置信度' },
      { name: '定位', who: '低置信度 top-k', val: sel.length + ' 個位置' + (confs.length ? '，最低置信度 ' + fmt(Math.min.apply(null, confs), 3) : '') },
      { name: '定方向', who: '成對正負微擾', val: '+ε 得分 ' + fmt(get(r, 'probe.plus_score')) + '；−ε 得分 ' + fmt(get(r, 'probe.minus_score')) + (dir.length ? '；方向 +' + plus + ' / −' + minus : '') },
      { name: '編輯', who: 'ConfidenceGuidedSWE', val: '步長 ' + fmt(r.step_size) + '；改動 ' + fmt(editedCount(r)) + ' 個純量；改動量 ' + fmt(r.edit_norm) },
      { name: '驗收', who: 'AIScaffoldingGuard', val: '留出分數 ' + arrow(r.score_before, r.score_after), outcome: r.decision }
    ];
    return el('div', { class: 'loop', role: 'list', 'aria-label': '自編輯閉環的五個階段' }, nodes.map(function (n, i) {
      return el('div', { class: 'loop__node', role: 'listitem', 'data-outcome': n.outcome || null }, [
        el('span', { class: 'loop__n', text: '階段 ' + (i + 1) }), el('span', { class: 'loop__name', text: n.name }),
        el('span', { class: 'loop__who', text: n.who }), el('span', { class: 'loop__val', text: n.val }),
        n.outcome ? el('div', null, decisionPill(n.outcome)) : null
      ]);
    }));
  }

  function selectedList(r) {
    var sel = arr(r.selected), dir = arr(r.direction);
    var plus = arr(get(r, 'probe.per_location_plus')), minus = arr(get(r, 'probe.per_location_minus'));
    if (!sel.length) return el('p', { class: 'muted small', text: '這一輪沒有被選中的位置。' });
    return el('div', { class: 'stack', style: { gap: '8px' } }, sel.map(function (s, i) {
      var c = isNum(s.confidence) ? Math.max(0, Math.min(1, s.confidence)) : null;
      var d = dir[i];
      return el('div', { class: 'confbar' }, [
        el('span', { class: 'mono', text: String(s.layer === undefined || s.layer === null ? '' : s.layer) + ' #' + (s.index === undefined ? '?' : s.index) }),
        el('span', { class: 'confbar__track', role: 'img', 'aria-label': '置信度 ' + fmt(s.confidence, 3) }, c === null ? null : el('span', { class: 'confbar__fill', style: { width: (c * 100).toFixed(1) + '%', display: 'block' } })),
        el('span', { class: 'num', text: fmt(s.confidence, 3) }),
        el('span', { class: 'sign', title: d > 0 ? '更新方向：正' : d < 0 ? '更新方向：負' : '平手或沒有方向資料（不更新）', text: d > 0 ? '+' : d < 0 ? '−' : '·' }),
        isNum(plus[i]) || isNum(minus[i]) ? el('span', { class: 'probe', text: '微擾得分　+ε ' + fmt(plus[i], 5) + '　−ε ' + fmt(minus[i], 5) + '　→ 取較高的一側' }) : null
      ]);
    }));
  }

  function renderRSI(ctx) {
    var head = U.sectionHead('自編輯閉環', '第六章 · 終極閉環',
      '置信度只回答「改哪裡、改多大」，方向由成對的正負微擾決定；每一次編輯都交給模型碰不到的外部驗證器驗收，沒有進步就逐位回滾。');
    var ds = ctx.data.datasets.RSI;
    if (!ds) return [head, missing(ctx, 'RSI', '第六章')];
    var rounds = arr(get(ds, 'results.loop.rounds'));
    var sum = get(ds, 'results.loop.summary') || {};
    var st = ctx.state;
    var blocks = [head];

    if (rounds.length) {
      var idx = Math.max(0, Math.min(rounds.length - 1, st.round));
      var r = rounds[idx];
      var playing = ctx.isPlaying('rsi');
      var go = function (i, fid) { ctx.stopPlay('rsi'); ctx.set({ round: Math.max(0, Math.min(rounds.length - 1, i)) }, 'rsi', fid); };
      var scrub = el('div', { class: 'scrub' }, [
        el('button', { type: 'button', class: 'btn btn--sm', 'data-fid': 'r-prev', disabled: idx === 0, 'aria-label': '上一輪', onclick: function () { go(idx - 1, 'r-prev'); } }, U.icon('prev')),
        el('input', { type: 'range', min: 1, max: rounds.length, step: 1, value: idx + 1, 'data-fid': 'r-range', 'aria-label': '選擇輪次',
          oninput: function (e) { go(parseInt(e.target.value, 10) - 1, 'r-range'); } }),
        el('button', { type: 'button', class: 'btn btn--sm', 'data-fid': 'r-next', disabled: idx === rounds.length - 1, 'aria-label': '下一輪', onclick: function () { go(idx + 1, 'r-next'); } }, U.icon('next')),
        el('button', {
          type: 'button', class: 'btn btn--sm', 'data-fid': 'r-play', 'aria-pressed': String(playing),
          onclick: function () {
            if (ctx.isPlaying('rsi')) { ctx.stopPlay('rsi'); ctx.set({}, 'rsi', 'r-play'); return; }
            ctx.startPlay('rsi', 1400, function () {
              if (ctx.state.round >= rounds.length - 1) return false;
              ctx.set({ round: ctx.state.round + 1 }, 'rsi', 'r-play');
              return ctx.state.round < rounds.length - 1;
            });
            ctx.set({ round: idx >= rounds.length - 1 ? 0 : idx }, 'rsi', 'r-play');
          }
        }, [U.icon(playing ? 'pause' : 'play'), playing ? '暫停' : '逐輪播放']),
        el('strong', { class: 'num', text: '第 ' + (idx + 1) + ' 輪 / 共 ' + rounds.length + ' 輪' }),
        decisionPill(r.decision)
      ]);

      // 分數時間線：實線是「生效中的分數」（被回滾的編輯不會改變它），標記是每一輪提出的編輯
      var eff = [[0, isNum(sum.score_initial) ? sum.score_initial : get(rounds[0], 'score_before')]];
      var markers = [];
      rounds.forEach(function (x, i) {
        var n = i + 1;
        var kept = x.decision === 'accepted' ? x.score_after : x.score_before;
        eff.push([n, isNum(kept) ? kept : null]);
        var m = DECISION[x.decision] || { shape: 'circle', color: 'var(--s-ref)', label: String(x.decision) };
        var y = isNum(x.score_after) ? x.score_after : x.score_before;
        if (isNum(y)) markers.push({
          key: i, x: n, y: y, shape: m.shape, color: m.color,
          label: '第 ' + n + ' 輪：' + m.label, title: '第 ' + n + ' 輪 · ' + m.label,
          rows: [{ name: '編輯前', value: fmt(x.score_before) }, { name: '編輯後', value: fmt(x.score_after) }, { name: '改動量', value: fmt(x.edit_norm) }]
        });
      });
      var tlHost = el('div');
      ctx.mount(function () {
        C.lineChart(tlHost, {
          series: [{ key: 'eff', name: '生效中的留出分數', color: 'var(--s-1)', points: eff }],
          markers: markers, selectedMarker: idx, noCrosshair: true, height: 260,
          markerLegend: Object.keys(DECISION).map(function (k) { return { shape: DECISION[k].shape, color: DECISION[k].color, label: '提出的編輯：' + DECISION[k].label }; }),
          xLabel: '輪次', yLabel: sum.score_name || '留出分數', caption: '每一輪之後生效中的留出分數',
          xTicks: rounds.length <= 24 ? eff.map(function (p) { return p[0]; }) : undefined,
          xFormat: function (v) { return String(Math.round(v)); },
          onPickMarker: function (m) { go(m.key); }
        });
      });

      blocks.push(el('div', { class: 'card stack' }, [
        scrub, loopDiagram(r),
        el('div', { class: 'row' }, [
          el('span', { class: 'muted small', text: '驗證器的理由：' }), el('span', { text: r.reason || '（沒有記錄理由）' }),
          r.rollback_bit_exact === null || r.rollback_bit_exact === undefined ? null : el('span', { class: 'row' }, [el('span', { class: 'muted small', text: '回滾後權重逐位相同：' }), boolPill(r.rollback_bit_exact)])
        ])
      ]));
      blocks.push(el('div', { class: 'grid grid--side' }, [
        U.card('這一輪被選中的位置', '長條是模型自評的置信度（越短越脆弱）；右側符號是微擾決定的更新方向', selectedList(r)),
        U.card('留出分數時間線', '點選標記可以跳到那一輪；標記位置是該輪提出的編輯在留出資料上的分數', tlHost)
      ]));
      blocks.push(el('div', { class: 'tiles' }, [
        U.tile('留出分數：起始 → 最終', arrow(sum.score_initial, sum.score_final), sum.score_name || '留出分數', { wide: true }),
        isNum(sum.test_score_initial) || isNum(sum.test_score_final) ? U.tile('獨立測試資料：起始 → 最終', arrow(sum.test_score_initial, sum.test_score_final), '沒有參與驗收，用來看選擇偏差', { wide: true }) : null,
        U.tile('接受', fmt(sum.accepted), '輪'), U.tile('回滾', fmt(sum.rolled_back), '輪'), U.tile('攔截作弊', fmt(sum.cheat_blocked), '輪'),
        U.tile('資料分割', fmt(sum.heldout_size) + ' / ' + fmt(sum.probe_size), '驗收用 / 定方向用（兩份分開）')
      ]));
    } else {
      blocks.push(U.emptyState('示範資料裡沒有閉環紀錄', 'results.loop.rounds 是空的，請重新產生資料。', CMD_BUILD));
    }

    // 校準稽核：誠實模型與作弊模型並列
    var audit = get(ds, 'results.cheat_audit');
    var auditCard = audit ? (function () {
      var host = el('div');
      var rows = [];
      [['honest', '誠實模型'], ['cheater', '作弊模型']].forEach(function (p) {
        var a = audit[p[0]] || {};
        rows.push({ label: p[1] + '：自評置信度', value: a.mean_confidence, color: 'var(--s-2)' });
        rows.push({ label: p[1] + '：實際正確率', value: a.accuracy, color: 'var(--s-1)' });
      });
      ctx.mount(function () { C.barChart(host, { rows: rows, min: 0, max: 1, unit: '比例', caption: '自評置信度與實際正確率', valueFormat: function (v) { return fmt(v, 3); } }); });
      return U.card('校準稽核：攔截永遠給自己滿分的作弊', '自評置信度和實際正確率差太多就攔下', [
        host,
        C.dataTable(null, [{ label: '模型' }, { label: '校準落差', num: true }, { label: '驗證器判定' }],
          [['honest', '誠實模型'], ['cheater', '作弊模型']].map(function (p) {
            var a = audit[p[0]] || {};
            return [p[1], fmt(a.calibration_gap, 3), a.flagged === true ? '攔下' : a.flagged === false ? '放行' : '—'];
          })),
        el('p', { class: 'muted small', text: '攔截門檻（' + (audit.metric_name || '校準落差') + '）：' + fmt(audit.threshold, 3) })
      ]);
    })() : U.card('校準稽核', null, U.emptyState('資料裡沒有校準稽核的結果', null));

    // 壞編輯被回滾
    var rej = get(ds, 'results.rejected_edit');
    var rejCard = U.card('紅隊：會讓分數變差的編輯', '驗證器必須把它回滾，而且回滾後權重逐位相同', rej ? [
      el('div', { class: 'tiles' }, [
        U.tile('留出分數', arrow(rej.score_before, rej.score_after_bad_edit), '編輯前 → 壞編輯後'),
        U.tile('是否回滾', boolPill(rej.rolled_back, '已回滾', '沒有回滾')),
        U.tile('回滾後逐位相同', boolPill(rej.rollback_bit_exact))
      ])
    ] : U.emptyState('資料裡沒有這個案例', null));

    // 對照：隨機方向、只看置信度、隨機定位
    var ctl = get(ds, 'results.controls');
    var ctlCard;
    if (ctl) {
      var defs = [['guided', '正式做法：置信度定位＋微擾定方向'], ['random_direction', '對照：方向改成隨機'], ['confidence_sign', '對照：方向只由置信度決定'], ['random_location', '對照：定位改成隨機']];
      var host2 = el('div');
      var hasTest = defs.some(function (d) { return isNum((ctl[d[0]] || {}).mean_test_gain); });
      var useTest = hasTest && st.ctlSplit === 'test';
      var crow = defs.map(function (d, i) {
        var g = ctl[d[0]] || {};
        var mean = useTest ? g.mean_test_gain : g.mean_gain;
        return { label: d[1], value: isNum(mean) ? mean : null, dots: arr(useTest ? g.per_seed_test : g.per_seed), color: i === 0 ? 'var(--s-1)' : 'var(--s-mute)',
          note: isNum(g.mean_accepted) ? '平均接受 ' + fmt(g.mean_accepted, 3) + ' 次' : null };
      });
      ctx.mount(function () { C.barChart(host2, { rows: crow, unit: useTest ? '獨立測試資料上的平均增益' : '留出資料上的平均增益', dotsLabel: '各種子的結果', caption: '正式做法與三種對照的分數增益（' + arr(ctl.seeds).length + ' 個種子，' + (useTest ? '獨立測試資料' : '驗收用的留出資料') + '）' }); });
      // 照實指出正式做法沒有贏過的對照
      var guided = crow[0].value;
      var notBeaten = crow.slice(1).filter(function (x) { return isNum(x.value) && isNum(guided) && x.value >= guided; }).map(function (x) { return x.label.replace('對照：', ''); });
      ctlCard = U.card('對照實驗', '同一個問題、同樣的輪數，只換掉一個環節', [
        hasTest ? U.chipGroup('在哪份資料上比較', [{ id: 'heldout', label: '驗收用的留出資料' }, { id: 'test', label: '獨立測試資料' }], useTest ? 'test' : 'heldout',
          function (id) { ctx.set({ ctlSplit: id }, 'rsi', 'ctl:' + id); }, 'ctl') : null,
        host2,
        notBeaten.length ? el('div', { class: 'banner banner--warn' }, [el('span', { class: 'banner__icon' }, U.icon('warn')), el('div', { class: 'banner__body', text: '在這個小型問題上，正式做法的平均增益沒有高於：' + notBeaten.join('、') + '。' })]) : null,
        ctl.note ? el('p', { class: 'muted small', text: ctl.note }) : null
      ]);
    } else {
      ctlCard = U.card('對照實驗', null, U.emptyState('資料裡沒有對照結果', null));
    }

    blocks.push(el('div', { class: 'grid grid--2' }, [auditCard, el('div', { class: 'stack' }, [rejCard, ctlCard])]));
    blocks.push(U.caveats(ds.caveats, '第六章示範自己回報的限制'));
    return blocks;
  }

  /* ======================================================================
     支撐模組：RL、network/utils、traditional
     ====================================================================== */

  function heatTable(router, mode) {
    var experts = arr(router.experts), samples = arr(router.samples);
    var table = el('table', { class: 'heat' });
    table.appendChild(el('thead', null, el('tr', null, [el('th', { scope: 'col', text: '樣本' })].concat(experts.map(function (e) { return el('th', { scope: 'col', text: e }); })))));
    var body = el('tbody');
    samples.forEach(function (s) {
      var vals = arr(mode === 'single' ? s.single_label : s.soft), tgt = arr(s.target);
      body.appendChild(el('tr', null, [el('th', { class: 'rowh', scope: 'row', text: s.label || '' })].concat(experts.map(function (e, i) {
        var v = vals[i];
        var bin = isNum(v) ? Math.max(0, Math.min(6, Math.floor(Math.max(0, Math.min(1, v)) * 6.999))) : null;
        return el('td', {
          'data-bin': bin, 'data-target': tgt[i] ? '1' : null, tabindex: 0,
          style: { background: bin === null ? 'transparent' : 'var(--q-' + bin + ')' },
          title: (s.label || '') + ' × ' + e + '：' + fmt(v, 3) + (tgt[i] ? '（應該啟動）' : ''), text: isNum(v) ? v.toFixed(2) : '—'
        });
      }))));
    });
    table.appendChild(body);
    return el('div', { class: 'tablewrap' }, table);
  }

  function renderRL(ctx) {
    var ds = ctx.data.datasets.RL;
    if (!ds) return [missing(ctx, 'RL', ' RL 套件')];
    var R = ds.results || {}, out = [];
    var st = ctx.state;

    // 五專家路由
    var router = R.router;
    if (router) {
      var mode = st.routerMode;
      out.push(U.card('五專家多標籤軟路由', '粗框是這個樣本應該啟動的專家；語言軸與任務軸可以同時啟動', [
        U.chipGroup('路由方式', [{ id: 'soft', label: '多標籤軟路由' }, { id: 'single', label: '對照：互斥單標籤' }], mode, function (id) { ctx.set({ routerMode: id }, 'support', 'router:' + id); }, 'router'),
        heatTable(router, mode),
        el('div', { class: 'legend' }, [el('span', { class: 'muted small', text: '激活強度　0' })].concat([0, 1, 2, 3, 4, 5, 6].map(function (b) {
          return el('span', { class: 'legend__key legend__key--box', style: { color: 'var(--q-' + b + ')', width: '18px' } });
        })).concat([el('span', { class: 'muted small', text: '1' })])),
        router.control ? U.kv([[(router.control.metric_name || '對照指標') + '：多標籤軟路由', fmt(router.control.soft)], [(router.control.metric_name || '對照指標') + '：互斥單標籤', fmt(router.control.single_label)]]) : null,
        get(router, 'control.note') ? el('p', { class: 'muted small', text: router.control.note }) : null
      ]));
    }

    // 優化器狀態位元組
    var opts = arr(R.optimizers);
    if (opts.length) {
      var h1 = el('div');
      ctx.mount(function () {
        C.barChart(h1, { unit: '狀態位元組', caption: '各優化器的狀態大小', valueFormat: fmtBytes, min: 0,
          rows: opts.map(function (o) { return { label: o.name || '', value: o.state_bytes, color: 'var(--s-1)', note: (o.bridged ? '橋接 ' : '自行實作 ') + (o.symbol || '') + '；模型參數 ' + fmt(o.params) }; }) });
      });
      out.push(U.card('優化器狀態大小', '同一個模型上，各優化器需要額外保存多少位元組', h1));
    }

    // 低頻快照看門狗
    var wd = R.watchdog;
    if (wd) {
      var h2 = el('div'), curve = indexed(wd.loss_curve, 0), lookup = {};
      curve.forEach(function (p) { lookup[p[0]] = p[1]; });
      var mk = [];
      var rolled = {};
      arr(wd.rollback_steps).forEach(function (s) { rolled[s] = true; });
      var loneFaults = arr(wd.fault_steps).filter(function (s) { return !rolled[s]; });
      loneFaults.forEach(function (s, i) { if (isNum(lookup[s])) mk.push({ key: 'f' + i, x: s, y: lookup[s], shape: 'square', color: 'var(--bad)', label: '第 ' + s + ' 步：注入異常', title: '第 ' + s + ' 步', rows: [{ name: '事件', value: '注入異常' }, { name: 'loss', value: fmt(lookup[s]) }] }); });
      arr(wd.rollback_steps).forEach(function (s, i) {
        var both = arr(wd.fault_steps).indexOf(s) >= 0;
        if (isNum(lookup[s])) mk.push({ key: 'r' + i, x: s, y: lookup[s], shape: 'diamond', color: 'var(--warn)', label: '第 ' + s + ' 步：' + (both ? '注入異常後回滾' : '回滾'), title: '第 ' + s + ' 步',
          rows: [{ name: '事件', value: both ? '這一步注入異常，看門狗回滾到最近的快照' : '回滾到最近的快照' }, { name: 'loss', value: fmt(lookup[s]) }] });
      });
      ctx.mount(function () {
        var wdSeries = [{ key: 'loss', name: '有看門狗', color: 'var(--s-1)', points: curve }];
        var noWd = arr(get(wd, 'control_without_watchdog.loss_curve'));
        if (noWd.length) wdSeries.unshift({ key: 'ctl', name: '對照：沒有看門狗', color: 'var(--s-ref)', points: indexed(noWd, 0) });
        C.lineChart(h2, { series: wdSeries, hidden: {}, markers: mk, height: 220, xLabel: '訓練步', yLabel: 'loss', caption: '看門狗示範的 loss 曲線',
          markerLegend: (loneFaults.length ? [{ shape: 'square', color: 'var(--bad)', label: '注入異常（沒有回滾）' }] : []).concat([{ shape: 'diamond', color: 'var(--warn)', label: '回滾' }]), xFormat: function (v) { return String(Math.round(v)); } });
      });
      out.push(U.card('低頻快照看門狗', (wd.bridged ? '橋接 ' : '自行實作 ') + (wd.symbol || ''), [
        el('div', { class: 'tiles' }, [U.tile('快照間隔', fmt(wd.snapshot_interval), '步'), U.tile('快照大小', fmtBytes(wd.snapshot_bytes)), U.tile('回滾次數', fmt(wd.rollbacks)), U.tile('額外前向探針', fmt(wd.extra_forward_probes), '應為 0'),
          isNum(wd.final_loss) ? U.tile('最終 loss', fmt(wd.final_loss), isNum(get(wd, 'control_without_watchdog.final_loss')) ? '沒有看門狗時 ' + fmt(wd.control_without_watchdog.final_loss) : null) : null]), h2,
        wd.snapshot_bytes_note ? el('p', { class: 'muted small', text: '快照大小：' + wd.snapshot_bytes_note }) : null
      ]));
    }

    // 低秩更新
    var lr = R.low_rank;
    if (lr) {
      var h3 = el('div'), fv = lr.forward_grad_variance || {};
      ctx.mount(function () {
        C.barChart(h3, { unit: '估計變異數', caption: '前向梯度估算的變異數', min: 0,
          rows: [{ label: '在低秩子空間估算', value: fv.low_rank, color: 'var(--s-1)' }, { label: '在全部參數上估算', value: fv.full, color: 'var(--s-mute)' }] });
      });
      out.push(U.card('類 LoRA 低秩更新', '基礎權重凍結，只更新低秩子空間；合併回去後輸出應該一致', [
        el('div', { class: 'tiles' }, [U.tile('秩', fmt(lr.rank)), U.tile('可訓練 / 基礎參數', fmt(lr.trainable_params) + ' / ' + fmt(lr.base_params)), U.tile('合併前後最大差', fmt(lr.merge_max_abs_diff)), U.tile('loss（反向傳播）', arrow(lr.loss_before, lr.loss_after), '更新前 → 更新後'),
          isNum(lr.loss_after_forward_only) ? U.tile('loss（只用前向估算）', arrow(lr.loss_before, lr.loss_after_forward_only), '更新前 → 更新後') : null]),
        h3, isNum(fv.n_samples) ? el('p', { class: 'muted small', text: '變異數由 ' + fmt(fv.n_samples) + ' 次估算得出。' }) : null,
        lr.note ? el('p', { class: 'muted small', text: lr.note }) : null
      ]));
    }

    // 超參數搜尋
    var hpo = R.hpo;
    if (hpo) {
      var h4 = el('div');
      ctx.mount(function () {
        C.lineChart(h4, { height: 220, xLabel: '試驗次數', yLabel: '目前最佳值', caption: '代理搜尋與隨機搜尋的最佳值歷程', hidden: {}, xFormat: function (v) { return String(Math.round(v)); },
          series: [{ key: 's', name: '代理模型搜尋', color: 'var(--s-1)', points: indexed(get(hpo, 'history.surrogate')) }, { key: 'r', name: '隨機搜尋', color: 'var(--s-2)', points: indexed(get(hpo, 'history.random')) }] });
      });
      out.push(U.card('代理模型超參數搜尋與早停', '和隨機搜尋在相同試驗次數下對照', [
        h4, U.kv([['試驗次數 / 種子數', fmt(hpo.trials) + ' / ' + fmt(Array.isArray(hpo.seeds) ? hpo.seeds.length : hpo.seeds)], ['代理搜尋的平均最佳值', fmt(hpo.surrogate_best_mean)], ['隨機搜尋的平均最佳值', fmt(hpo.random_best_mean)], ['早停發生在', hpo.early_stopped_at === null || hpo.early_stopped_at === undefined ? '沒有觸發' : '第 ' + fmt(hpo.early_stopped_at) + ' 次試驗']]),
        hpo.score_split ? el('p', { class: 'muted small', text: '分數來源：' + hpo.score_split }) : null,
        hpo.note ? el('p', { class: 'muted small', text: hpo.note }) : null
      ]));
    }

    // 分階段調度
    var sg = R.staged_schedule;
    if (sg) {
      var h5 = el('div');
      ctx.mount(function () { C.lineChart(h5, { height: 200, xLabel: '訓練步', yLabel: 'loss', caption: '分階段調度的 loss 曲線', series: [{ key: 'loss', name: 'loss', color: 'var(--s-1)', points: indexed(sg.loss_curve, 0) }], xFormat: function (v) { return String(Math.round(v)); } }); });
      out.push(U.card('單一骨架上的分階段調度', '只切換同一個優化器的設定，不把多個優化器的更新相加', [
        el('div', { class: 'tiles' }, [U.tile('狀態位元組峰值', fmtBytes(sg.peak_state_bytes)), U.tile('單一優化器', boolPill(sg.single_optimizer))]), h5,
        arr(sg.stages).length ? C.dataTable(null, [{ label: '階段' }, { label: '步數', num: true }, { label: '學習率', num: true }, { label: '階段結束時的留出 loss', num: true }, { label: '說明' }], arr(sg.stages).map(function (s) { return [s.name || '', fmt(s.steps), fmt(s.lr), fmt(s.heldout_loss_end), s.note || '']; })) : null,
        arr(sg.constant_baselines).length ? C.dataTable('對照：整段訓練用同一組固定設定', [{ label: '固定學習率', num: true }, { label: '步數', num: true }, { label: '最終留出 loss', num: true }], arr(sg.constant_baselines).map(function (b) { return [fmt(b.lr), fmt(b.steps), fmt(b.heldout_loss_end)]; })) : null
      ]));
    }

    // 黑箱合併與負面結果強化學習
    var bb = R.blackbox;
    if (bb) {
      var cma = bb.sep_cma_es || {}, nsr = bb.cw_nsr || {};
      var metricRows = [];
      var accMean = get(nsr, 'metrics.heldout_accuracy_mean'), accStd = get(nsr, 'metrics.heldout_accuracy_std');
      var nsrTable = null;
      if (accMean && typeof accMean === 'object') {
        // 各訓練方法的留出準確率（平均 ± 種子間標準差）
        nsrTable = C.dataTable('各方法的留出準確率（' + arr(nsr.seeds).length + ' 個種子）', [{ label: '方法' }, { label: '平均', num: true }, { label: '種子間標準差', num: true }],
          Object.keys(accMean).map(function (k) { return [k, fmt(accMean[k], 3), fmt(accStd ? accStd[k] : null, 3)]; }));
      } else {
        Object.keys(nsr.metrics || {}).forEach(function (k) { var v = nsr.metrics[k]; if (v === null || typeof v !== 'object') metricRows.push([k, fmt(v)]); });
      }
      out.push(U.card('黑箱合併與負面結果強化學習的橋接', '只在小型張量問題上確認橋接可以跑完', [
        el('h4', { class: 'card__title', text: 'Sep-CMA-ES' }),
        U.kv([['實際符號', el('code', { text: cma.symbol || '—' })], ['是否為橋接', boolPill(cma.bridged, '橋接既有元件', '自行實作')], ['維度 / 世代', fmt(cma.dim) + ' / ' + fmt(cma.generations)], ['搜尋用資料上的 loss', arrow(cma.loss_initial, cma.loss_final)],
              isNum(cma.test_loss_final) ? ['測試資料上的 loss', fmt(cma.test_loss_final)] : null,
              isNum(cma.test_loss_task_arithmetic) ? ['對照：任務算術', fmt(cma.test_loss_task_arithmetic)] : null,
              isNum(cma.test_loss_uniform_average) ? ['對照：均勻平均', fmt(cma.test_loss_uniform_average)] : null]),
        el('h4', { class: 'card__title', text: 'CW-NSR', style: { 'margin-top': '10px' } }),
        U.kv([['實際符號', el('code', { text: nsr.symbol || '—' })], ['是否為橋接', boolPill(nsr.bridged, '橋接既有元件', '自行實作')]].concat(metricRows)),
        nsrTable,
        nsr.note ? el('p', { class: 'muted small', text: nsr.note }) : null
      ]));
    }
    if (!out.length) out.push(U.emptyState('RL 示範資料裡沒有看板認得的欄位', '請確認 RL.demo 的輸出格式。'));
    out.push(U.caveats(ds.caveats, 'RL 示範自己回報的限制'));
    return out;
  }

  var NEG_LABEL = { state_too_large: '狀態過大', time_too_long: '時間過長', state_growth_too_fast: '狀態成長過快', state_grows_with_length: '狀態隨長度成長', time_growth_too_fast: '耗時成長過快' };
  function negLabels(list) {
    list = arr(list);
    return list.length ? list.map(function (k) { return NEG_LABEL[k] || String(k); }).join('、') : '無';
  }

  function renderUtils(ctx) {
    var ds = ctx.data.datasets.network;
    if (!ds) return [missing(ctx, 'network', ' network/utils ')];
    var R = ds.results || {}, out = [];

    var bpb = R.bpb;
    if (bpb) {
      var co = bpb.coarse || {}, fi = bpb.fine || {};
      out.push(U.card('BPB 防切碎評測', '同一段文字切得更碎時，每詞元 loss 會變好看，每位元組位元數不會', [
        C.dataTable('原始文字 ' + fmt(bpb.text_bytes) + ' 位元組', [{ label: '分塊方式' }, { label: '詞元數', num: true }, { label: '每詞元 loss', num: true }, { label: 'BPB', num: true }],
          [['較粗的分塊', fmt(co.tokens), fmt(co.loss_per_token), fmt(co.bpb)], ['切得更碎', fmt(fi.tokens), fmt(fi.loss_per_token), fmt(fi.bpb)]]),
        isNum(co.loss_per_token) && isNum(fi.loss_per_token) && isNum(co.bpb) && isNum(fi.bpb) ? el('p', { class: 'small', text: '切碎之後：每詞元 loss ' + (fi.loss_per_token < co.loss_per_token ? '下降' : '沒有下降') + '（' + arrow(co.loss_per_token, fi.loss_per_token) + '），BPB ' + (fi.bpb < co.bpb ? '下降' : '沒有下降') + '（' + arrow(co.bpb, fi.bpb) + '）。' }) : null,
        bpb.note ? el('p', { class: 'muted small', text: bpb.note }) : null
      ]));
    }

    var cands = arr(R.arch_candidates);
    if (cands.length) {
      var h = el('div');
      var colors = ['var(--s-1)', 'var(--s-2)', 'var(--s-3)', 'var(--s-4)'];
      var series = cands.slice(0, 4).map(function (c, i) {
        return { key: c.name, name: c.name, color: colors[i], dots: true, points: arr(c.scaling).filter(function (p) { return isNum(p.seq_len); }).map(function (p) { return [p.seq_len, isNum(p.time_ms) ? p.time_ms : null]; }) };
      }).filter(function (s) { return s.points.length; });
      if (series.length) ctx.mount(function () { C.lineChart(h, { series: series, hidden: {}, height: 220, xLabel: '序列長度', yLabel: '整段序列耗時（毫秒）', caption: '各候選架構跑完整段序列的耗時，隨序列長度的變化', xFormat: function (v) { return String(Math.round(v)); } }); });
      out.push(U.card('跨架構候選與負樣本標籤', '統一量測參數量、狀態大小與耗時；超過門檻的記成負樣本', [
        C.dataTable(null, [{ label: '候選' }, { label: '參數量', num: true }, { label: '狀態大小', num: true }, { label: '每步耗時（毫秒）', num: true }, { label: '負樣本標籤' }, { label: '說明' }],
          cands.map(function (c) { return [(c.name || '') + (c.minimal ? '（最小版本）' : ''), fmt(c.params), fmtBytes(c.state_bytes), fmt(c.step_time_ms, 3), negLabels(c.negative_labels), c.note || '']; })),
        series.length ? h : null
      ]));
    }

    var cnn = R.cnn_benchmark;
    if (cnn) {
      var h2 = el('div');
      ctx.mount(function () {
        C.barChart(h2, { unit: '留出正確率', min: 0, max: 1, caption: '合成圖像辨識基準的留出正確率', valueFormat: function (v) { return fmtPct(v); },
          refLine: isNum(cnn.chance) ? { value: cnn.chance, label: '隨機猜測' } : null,
          rows: arr(cnn.candidates).map(function (c) { return { label: c.name || '', value: c.heldout_accuracy, color: 'var(--s-1)', note: '參數 ' + fmt(c.params) + '；訓練正確率 ' + fmtPct(c.train_accuracy) }; })
            .concat(arr(cnn.control_shuffled_labels).map(function (c) { return { label: '對照：打亂標籤（' + (c.name || '') + '）', value: c.heldout_accuracy, color: 'var(--s-mute)', note: '訓練標籤被打亂；訓練正確率 ' + fmtPct(c.train_accuracy) }; })) });
      });
      out.push(U.card('卷積圖像辨識切入基準', (cnn.dataset || '合成資料') + '；訓練 ' + fmt(cnn.n_train) + ' 筆、留出 ' + fmt(cnn.n_heldout) + ' 筆、' + fmt(cnn.n_classes) + ' 類', h2));
    }

    var gn = R.guard_norm;
    if (gn) out.push(U.card('無狀態穩定層', 'StatelessGuardNorm：沒有可訓練參數，也沒有會漂移的內部狀態', [
      el('div', { class: 'row' }, [el('span', { class: 'muted small', text: '有可訓練參數：' }), gn.has_parameters === false ? U.pill('good', '沒有', 'check') : gn.has_parameters === true ? U.pill('bad', '有', 'cross') : U.pill('', '沒有資料', 'info'),
        el('span', { class: 'muted small', text: '有內部狀態：' }), gn.has_buffers === false ? U.pill('good', '沒有', 'check') : gn.has_buffers === true ? U.pill('bad', '有', 'cross') : U.pill('', '沒有資料', 'info')]),
      arr(gn.cases).length ? C.dataTable(null, [{ label: '情境' }, { label: '輸入範數', num: true }, { label: '輸出範數', num: true }], arr(gn.cases).map(function (c) { return [c.name || '', fmt(c.input_norm), fmt(c.output_norm)]; })) : null,
      arr(gn.autoclip_contrast).length ? C.dataTable('對照：AutoClip 的裁剪係數會隨它保留的梯度範數歷史改變', [{ label: '歷史' }, { label: '歷史長度', num: true }, { label: '裁剪門檻', num: true }, { label: '裁剪係數', num: true }],
        arr(gn.autoclip_contrast).map(function (c) { return [String(c.history === undefined ? '' : c.history), fmt(c.history_len), fmt(c.clip_threshold), fmt(c.clip_factor)]; })) : null,
      gn.note ? el('p', { class: 'muted small', text: gn.note }) : null
    ]));

    var br = arr(R.bridges);
    if (br.length) out.push(U.card('橋接既有已驗證元件', '需求用語對應到 research_rl 裡的實際符號', C.dataTable(null, [{ label: '需求用語' }, { label: '實際符號' }, { label: '可用' }, { label: '說明' }],
      br.map(function (b) { return [b.request_term || '', b.symbol || '—', b.available === true ? '可用' : b.available === false ? '不可用' : '—', b.note || '']; }))));

    if (!out.length) out.push(U.emptyState('network 示範資料裡沒有看板認得的欄位', '請確認 network.demo 的輸出格式。'));
    out.push(U.caveats(ds.caveats, 'network/utils 示範自己回報的限制'));
    return out;
  }

  function renderTraditional(ctx) {
    var ds = ctx.data.datasets.traditional;
    if (!ds) return [missing(ctx, 'traditional', ' traditional 套件')];
    var R = ds.results || {}, out = [];

    var lt = R.litmus;
    if (lt) {
      var ca = lt.candidate || {}, ba = lt.baseline || {};
      out.push(U.card('同預算對照', 'LitmusBaselineEvaluator：預算不相等就拒絕比較', [
        el('div', { class: 'row' }, [el('span', { class: 'muted small', text: '預算種類：' }), el('code', { text: String(lt.budget_kind || '—') }), el('span', { class: 'muted small', text: '預算：' }), el('span', { class: 'num', text: fmt(lt.budget) }),
          lt.within_budget === true ? U.pill('good', '雙方都在預算內', 'check') : lt.within_budget === false ? U.pill('bad', '超出預算', 'cross') : null]),
        C.dataTable(lt.higher_is_better === false ? '分數越低越好' : lt.higher_is_better === true ? '分數越高越好' : null,
          [{ label: '對象' }, { label: '名稱' }, { label: lt.score_name || '得分', num: true }, { label: '實際用掉的預算', num: true }, { label: '狀態位元組峰值', num: true }],
          [['候選方法', ca.name || '—', fmt(ca.score), fmt(ca.used), fmtBytes(ca.peak_state_bytes)], ['傳統基線', ba.name || '—', fmt(ba.score), fmt(ba.used), fmtBytes(ba.peak_state_bytes)]]),
        lt.winner ? el('p', { class: 'small' }, [el('span', { class: 'muted', text: '這次對照勝出的是：' }), el('code', { text: String(lt.winner) })]) : null,
        lt.note ? el('p', { class: 'muted small', text: lt.note }) : null,
        lt.refusal_example ? el('div', { class: 'stack' }, [el('span', { class: 'muted small', text: '預算不相等時的拒絕訊息（實際輸出）：' }), el('div', { class: 'formula', style: { 'font-size': '13px' }, text: String(lt.refusal_example.message || '') })]) : null
      ]));
    }

    var rg = R.ridge;
    if (rg) out.push(U.card('嶺回歸閉式修正器', '用閉式解直接求出權重', [
      U.kv([['訓練 / 留出筆數', fmt(rg.n_train) + ' / ' + fmt(rg.n_heldout)], ['正則化強度', fmt(rg.lambda)], ['訓練誤差', fmt(rg.train_error)], ['留出誤差', fmt(rg.heldout_error)]]),
      rg.note ? el('p', { class: 'muted small', text: rg.note }) : null
    ]));

    var fb = arr(get(R, 'fallback.cases'));
    if (fb.length) out.push(U.card('訓練異常時的傳統修正與早停', 'TraditionalFallbackCorrector：修正 n 次，沒有明顯改善就早停', fb.map(function (c) {
      var ok = c.decision === 'recovered';
      return el('div', { class: 'stack', style: { 'margin-bottom': '10px' } }, [
        el('div', { class: 'row' }, [el('strong', { text: c.name || '' }), el('span', { class: 'muted small', text: '觸發原因：' + (c.trigger || '—') }),
          ok ? U.pill('good', '修正後恢復', 'check') : c.decision === 'early_stop' ? U.pill('warn', '修不好，早停', 'warn') : U.pill('', String(c.decision || '—'), 'info')]),
        isNum(c.pre_anomaly_loss) || isNum(c.final_loss) ? el('div', { class: 'small num', text: '異常前 loss ' + fmt(c.pre_anomaly_loss) + '　最終 loss ' + fmt(c.final_loss) }) : null,
        arr(c.corrections).length ? C.dataTable(null, [{ label: '第幾次修正', num: true }, { label: '修正前 loss', num: true }, { label: '修正後 loss', num: true }], arr(c.corrections).map(function (k) { return [fmt(k.i), fmt(k.loss_before), fmt(k.loss_after)]; })) : el('p', { class: 'muted small', text: '沒有觸發修正。' }),
        c.note ? el('p', { class: 'muted small', text: c.note }) : null
      ]);
    })));

    if (!out.length) out.push(U.emptyState('traditional 示範資料裡沒有看板認得的欄位', '請確認 traditional.demo 的輸出格式。'));
    out.push(U.caveats(ds.caveats, 'traditional 示範自己回報的限制'));
    return out;
  }

  function renderSupport(ctx) {
    var tab = ctx.state.supportTab;
    var tabs = U.chipGroup('選擇套件', [{ id: 'RL', label: 'RL' }, { id: 'utils', label: 'network/utils' }, { id: 'traditional', label: 'traditional' }], tab, function (id) { ctx.set({ supportTab: id }, 'support', 'support:' + id); }, 'support');
    var body = tab === 'utils' ? renderUtils(ctx) : tab === 'traditional' ? renderTraditional(ctx) : renderRL(ctx);
    return [
      U.sectionHead('支撐模組', '第二、三、四章', '優化器、看門狗、低秩更新、路由、分塊評測、跨架構候選與傳統對照基線。這些是讓第五、六章站得住的地基。'),
      tabs,
      el('div', { class: 'grid grid--2' }, body.filter(Boolean))
    ];
  }

  global.BPPanels = { renderFormula: renderFormula, renderRSI: renderRSI, renderSupport: renderSupport, CMD_BUILD: CMD_BUILD };
})(window);
