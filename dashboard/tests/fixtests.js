/* ==========================================================================
   儀表板「異常匯入檔」針對性測試（在瀏覽器 Console 或自動化工具的 eval 中整段執行）
   --------------------------------------------------------------------------
   作法：在記憶體中把真實 JSON 改成各種缺漏／異常版本，透過 window.__seDashboard.loadFile()
         匯入，讀回畫面文字。完全不寫檔，不會動到 runs/ 下的真實結果。
   用途：確認缺值顯示「—」而非當 0、註腳與標籤由資料產生、不出現 undefined／NaN、不白屏。
   回傳：JSON 字串。每一組的期望值寫在各段註解；final.uncaught 應為空陣列。
   ========================================================================== */
(async function () {
  var sleep = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
  var errs = [];
  var onErr = function (e) { errs.push(String(e.message)); };
  window.addEventListener('error', onErr);
  var base = await (await fetch('../runs/se_minimal/se_benchmark_results.json', { cache: 'no-store' })).text();
  function clone() { return JSON.parse(base); }
  async function load(obj, name) {
    var f = new File([JSON.stringify(obj)], name, { type: 'application/json' });
    var t0 = performance.now();
    window.__seDashboard.loadFile(f);
    await sleep(700);
    return performance.now() - t0;
  }
  function txt(sel) { var e = document.querySelector(sel); return e ? e.innerText.replace(/\n+/g, ' | ') : null; }
  function card(i) { var v = document.querySelectorAll('#verdictStrip .verdict')[i]; return v ? v.innerText.replace(/\n+/g, ' | ') : null; }
  function bad() { var b = document.body.innerText; return { undef: /undefined/.test(b), nan: /NaN/.test(b) }; }
  function all(sel) { return [].slice.call(document.querySelectorAll(sel)); }
  var R = {};
  var d;

  // A：只有 1 輪且無 conclusion_metrics → Δ歷史保留 應為「—（無資料）」，標籤「無差異…皆為 0」
  d = clone(); delete d.conclusion_metrics; d.meta.rounds = 1;
  Object.keys(d.exp_se_a.per_round_summary).forEach(function (k) { d.exp_se_a.per_round_summary[k] = d.exp_se_a.per_round_summary[k].slice(0, 1); });
  d.exp_se_a.seed_runs.forEach(function (s) { Object.keys(s.methods).forEach(function (k) { s.methods[k] = s.methods[k].slice(0, 1); }); });
  await load(d, 'A.json'); R.A = { card1: card(0), bad: bad() };

  // B：無 conclusion_metrics、無 seed_runs、遞歸第 6 輪保留為 null → Δ歷史保留「—」，標籤「缺逐種子資料」
  d = clone(); delete d.conclusion_metrics; delete d.exp_se_a.seed_runs;
  d.exp_se_a.per_round_summary.recursive_self_edit[5].past_edit_retention = { mean: null, std: null, n: 0 };
  await load(d, 'B.json'); R.B = { card1: card(0), view: window.__seDashboard.state().view };

  // C：no_edit 舊能力為 null → 舊能力變化「—（缺值）」、代價卡「—（缺 no_edit 基準）」、進入 partial
  d = clone(); d.exp_se_bc.methods_summary.no_edit.old_capability_acc = { mean: null, std: null, n: 0 };
  await load(d, 'C.json'); R.C = { card2: card(1), card3: card(2), view: window.__seDashboard.state().view, quality: window.__seDashboard.state().quality, banner: txt('#partialBanner') };

  // D：隨機頻點損失下降為 null → Δ損失下降「—」，標籤「未證實：缺值」
  d = clone(); d.exp_se_bc.methods_summary.fourier_random_freq.loss_reduction = { mean: null, std: null, n: 0 };
  await load(d, 'D.json'); R.D = { card4: card(3), fourierRow: txt('#fourierCard .diff-row') };

  // E：seed_runs 的遞歸第 6 輪新目標各 −0.05 → 判讀卡與明細都要警示「不一致」，數值取 seed_runs（−3.44 pp）
  d = clone(); d.exp_se_a.seed_runs.forEach(function (s) { s.methods.recursive_self_edit[5].new_target_acc -= 0.05; });
  await load(d, 'E.json'); R.E = { card1: card(0), cross: txt('#seaDetail .callout') };

  // F：反傳旗標改到 random_spatial → 長條圖註腳與區塊說明都寫 random_spatial，low_rank_grad 列顯示「黑盒」
  d = clone(); var fl = d.meta.backprop_flags.se_bc;
  fl.low_rank_grad.base_model_backprop = false; fl.low_rank_grad.adapter_backprop_through_frozen_base = false; fl.random_spatial.base_model_backprop = true;
  d.exp_se_bc.methods_summary.low_rank_grad.cost.backward_calls = { mean: 0, std: 0, n: 3 };
  await load(d, 'F.json');
  R.F = { barFoot: txt('#barCard .chart-foot'), desc: txt('#sebcDesc'), lrgRow: all('#methodTableCard tbody tr').map(function (tr) { return tr.innerText.replace(/\s+/g, ' '); }).filter(function (s) { return s.indexOf('low_rank_grad') === 0; })[0] };

  // G：no_edit 舊能力 0.5 → 散佈圖註腳應為「0/6 個編輯方法落在基準左側」
  d = clone(); d.exp_se_bc.methods_summary.no_edit.old_capability_acc.mean = 0.5;
  await load(d, 'G.json'); R.G = { scatterFoot: txt('#scatterCard .chart-foot') };

  // H：stable_rounds 為 null → 顯示「穩 —」，不可顯示 0、null 或 undefined
  d = clone(); Object.keys(d.exp_se_a.final_summary).forEach(function (k) { d.exp_se_a.final_summary[k].all_round_stability.stable_rounds = null; });
  await load(d, 'H.json'); R.H = { stab: txt('#seaStability') };

  // I／J：dof_norm 缺 expected_norm →「—（0/7 可量測）」；預期寫入範數 0.25 → 顯示「預期 0.25」
  d = clone();
  Object.keys(d.gates.checks).forEach(function (k) {
    var c = d.gates.checks[k];
    if (/dof_norm$/.test(k)) Object.keys(c.methods).forEach(function (m) { delete c.methods[m].expected_norm; });
    if (c.expected_target_write_norm_l2 > 0) { c.expected_target_write_norm_l2 = 0.25; c.target_write_norm_l2 = 0.25000001; }
  });
  await load(d, 'IJ.json'); document.querySelector('.gate-badge').click(); await sleep(100);
  var heads = all('.gate-item').map(function (x) { return x.innerText.replace(/\n+/g, ' '); });
  R.IJ = { dof: heads.filter(function (s) { return /se_bc\/0\/dof_norm/.test(s); })[0], write: heads.filter(function (s) { return /se_a\/0\/recursive_self_edit\/round_2/.test(s); })[0] };

  // K：搜尋「seed 2」→ 只剩種子 2 的 38 項；「seed:1 permutation」→ 只剩 se_bc/1/permutation
  var inp = document.getElementById('gateSearch');
  inp.value = 'seed 2'; inp.dispatchEvent(new Event('input')); await sleep(250);
  var keys = all('.gate-item__key').map(function (e) { return e.textContent; });
  R.K = { count: keys.length, allSeed2: keys.every(function (k) { return k.split('/')[1] === '2'; }) };
  inp.value = 'seed:1 permutation'; inp.dispatchEvent(new Event('input')); await sleep(250);
  R.K.combo = all('.gate-item__key').map(function (e) { return e.textContent; });
  inp.value = ''; inp.dispatchEvent(new Event('input')); await sleep(200);
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));

  // L：負的損失下降（絕對值模式）→ 長條不可畫進左側方法名稱欄（rectX 應大於標籤欄寬）
  d = clone(); d.exp_se_bc.methods_summary.fourier_random_freq.loss_reduction = { mean: -0.08, std: 0.01, n: 3 };
  await load(d, 'L.json'); all('#barCard button').find(function (b) { return b.textContent === '損失下降'; }).click(); await sleep(100);
  R.L = { rectX: +document.querySelector('#barCard g[data-method="fourier_random_freq"] rect').getAttribute('x') };

  // M：無 exp_se_bc.seed_runs → 標籤應為「缺…seed_runs，無法逐種子檢查」，不可說「方向不一致」
  d = clone(); delete d.exp_se_bc.seed_runs;
  await load(d, 'M.json'); R.M = { card2: card(1), card3: card(2), card4: card(3), fourier: all('#fourierCard .diff-row').map(function (x) { return x.innerText.replace(/\n+/g, ' | '); }) };

  // N：methods 混入奇怪物件 → 不可丟例外，提示條列出該項
  d = clone(); d.exp_se_a.methods.push({ toString: 1 });
  await load(d, 'N.json'); R.N = { view: window.__seDashboard.state().view, banner: txt('#partialBanner'), errs: errs.slice() };

  // O：完全平坦的資料（含 0.1+0.2 浮點誤差）→ 需在 1 秒內畫出 5 條線，不可卡住
  d = clone(); Object.keys(d.exp_se_a.per_round_summary).forEach(function (k) { d.exp_se_a.per_round_summary[k].forEach(function (r) { r.new_target_acc = { mean: 0.3, std: 0, n: 3 }; }); });
  d.exp_se_a.per_round_summary.no_edit[5].new_target_acc.mean = 0.1 + 0.2;
  var tO = await load(d, 'O.json'); R.O = { ms: Math.round(tO), seaErr: !!document.querySelector('#seaCard .section-error'), paths: all('#seaChartWrap g[data-role=lines] path').length };

  // P：方法列出但缺彙總 → 提示條與區塊說明都要點名，並指出它是反傳方法
  d = clone(); delete d.exp_se_bc.methods_summary.low_rank_grad;
  await load(d, 'P.json'); R.P = { banner: txt('#partialBanner'), desc: txt('#sebcDesc'), missing: window.__seDashboard.state().missingBcMethods };

  // Q：頻譜缺 DOF → 標籤「無法判定」，不可出現 undefined
  d = clone(); delete d.exp_se_bc.real_weight_spectrum.equal_real_dof; delete d.exp_se_bc.real_weight_spectrum.original.lowfreq.real_dof;
  await load(d, 'Q.json'); R.Q = { card5: card(4), bad: bad(), spectrumFoot: txt('#spectrumCard p.faint') };

  // R：沒有任何門禁 → 徽章為中性狀態（data-state=none）
  d = clone(); d.gates.checks = {}; delete d.gates.all_pass;
  await load(d, 'R.json'); R.R = { state: document.querySelector('.gate-badge').getAttribute('data-state'), text: txt('.gate-badge') };

  // S：方法名剛好是 constructor → 仍要畫出 1 條線且圖例為開啟
  d = clone(); d.exp_se_a.methods = ['constructor'];
  d.exp_se_a.per_round_summary = { constructor: d.exp_se_a.per_round_summary.recursive_self_edit };
  d.exp_se_a.seed_runs.forEach(function (s) { s.methods = { constructor: s.methods.recursive_self_edit }; });
  await load(d, 'S.json'); R.S = { paths: all('#seaChartWrap g[data-role=lines] path').length, chip: document.querySelector('#seaCard .legend-chip').getAttribute('aria-pressed') };

  // T：頻譜低頻能量 0.3 → 說明句應為「高於白噪聲期望」，不可再說「幾乎所有能量都不在低頻」
  d = clone(); d.exp_se_bc.real_weight_spectrum.original.lowfreq.energy_fraction = 0.3; d.exp_se_bc.real_weight_spectrum.original.lowfreq.relative_reconstruction_frobenius_error = 0.8367;
  await load(d, 'T.json'); R.T = { callout: txt('#spectrumCard .callout'), card5: card(4) };

  // U：置換組損失下降 +0.1 → 註腳應為「低頻未優於置換組」
  d = clone(); d.exp_se_bc.methods_summary.fourier_lowfreq_permuted.loss_reduction.mean += 0.1;
  d.exp_se_bc.seed_runs.forEach(function (s) { s.methods.fourier_lowfreq_permuted.loss_reduction += 0.1; });
  await load(d, 'U.json'); R.U = { card4: card(3) };

  // V：只有 1 個種子 → 不可出現綠色訊號，標籤需標示「n=1 過小」
  d = clone(); d.exp_se_bc.seed_runs = d.exp_se_bc.seed_runs.slice(0, 1); d.exp_se_a.seed_runs = d.exp_se_a.seed_runs.slice(0, 1);
  await load(d, 'V.json');
  R.V = { card1: card(0), card2: card(1), card3: card(2), tones: all('#verdictStrip .verdict').map(function (v) { return v.getAttribute('data-tone'); }) };

  window.removeEventListener('error', onErr);
  window.__seDashboard.loadDefault(); await sleep(900);
  R.final = { view: window.__seDashboard.state().view, uncaught: errs };
  return JSON.stringify(R);
})()
