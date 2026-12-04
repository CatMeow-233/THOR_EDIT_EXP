/* ==========================================================================
   儀表板全流程回歸腳本（在瀏覽器 Console 或自動化工具的 eval 中整段執行）
   --------------------------------------------------------------------------
   前提：已用「專案根目錄」的 http.server 開啟 /dashboard/，且預設真實資料載入完成。
   作法：依序點過所有控制項（5 指標 × 彙總／各種子 × 各輪、SE-b/c 種子 × 指標 × 模式、
         聚焦、門禁分類與展開、搜尋空白、重設、Esc、主題切換、空白預覽與返回、重新載入），
         並收集 window error。回傳 JSON 字串；uncaught 應為空陣列、catItemSum 應等於門禁總數。
   注意：只操作畫面，不寫入任何檔案；結束時會移除主題的 localStorage 設定。
   ========================================================================== */
(async function () {
  var sleep = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
  var log = [];
  var errs = [];
  var onErr = function (e) { errs.push(String(e.message)); };
  window.addEventListener('error', onErr);
  // 依文字找按鈕；找不到就丟錯，讓腳本明確失敗而不是默默略過
  function btn(root, txt) { return [].slice.call(document.querySelectorAll(root + ' button')).find(function (b) { return b.textContent.trim() === txt; }); }
  function click(root, txt) { var b = btn(root, txt); if (!b) throw new Error('找不到按鈕 ' + root + ' ' + txt); b.click(); }
  function all(sel) { return [].slice.call(document.querySelectorAll(sel)); }

  // ---- SE-a：每個指標 × 彙總與各種子 × 每一輪 ----
  var metrics = all('#seaCard .seg[aria-label="切換 SE-a 指標"] button').map(function (b) { return b.textContent.trim(); });
  var roundCount = all('.round-btn').length;
  for (var mi = 0; mi < metrics.length; mi++) {
    click('#seaCard', metrics[mi]);
    click('#seaCard', '跨種子彙總');
    for (var r = 0; r < roundCount; r++) all('.round-btn')[r].click();
    var single = btn('#seaCard', '單一種子');
    if (single && !single.disabled) {
      single.click();
      var seedN = all('#seaCard .seg[aria-label="選擇種子"] button').length;
      for (var s = 0; s < seedN; s++) { all('#seaCard .seg[aria-label="選擇種子"] button')[s].click(); all('.round-btn')[0].click(); }
      click('#seaCard', '跨種子彙總');
    }
  }
  all('#seaCard .switch input').forEach(function (i) { if (!i.disabled) i.click(); });
  all('#seaCard .switch input').forEach(function (i) { if (!i.disabled) i.click(); });
  if (btn('#seaCard', '只看 固定 vs 遞歸')) click('#seaCard', '只看 固定 vs 遞歸');
  click('#seaCard', '全部顯示');
  for (var li = 0; li < all('#seaCard .legend-chip').length; li++) all('#seaCard .legend-chip')[li].click();
  click('#seaCard', '全部顯示');
  log.push('SE-a ok：' + metrics.length + ' 指標 × ' + roundCount + ' 輪');

  // ---- SE-b/c：每個種子選項 × 三個指標 × 兩種模式，再逐一聚焦方法 ----
  var seedOpts = all('#sebcToolbar .seg button').map(function (b) { return b.textContent.trim(); });
  for (var si = 0; si < seedOpts.length; si++) {
    click('#sebcToolbar', seedOpts[si]);
    ['新目標準確率', '舊能力保留', '損失下降'].forEach(function (mt) {
      click('#barCard', mt);
      var d = btn('#barCard', '相對 no_edit 差值');
      if (d && !d.disabled) d.click();
      click('#barCard', '絕對值');
    });
  }
  click('#sebcToolbar', '跨種子彙總');
  for (var ci2 = 0; ci2 < all('#scatterCard .legend-chip').length; ci2++) { all('#scatterCard .legend-chip')[ci2].click(); all('#scatterCard .legend-chip')[ci2].click(); }
  var esw = document.querySelector('#scatterCard .switch input');
  if (esw && !esw.disabled) { esw.click(); document.querySelector('#scatterCard .switch input').click(); }
  log.push('SE-b/c ok：' + seedOpts.length + ' 個種子選項');

  // ---- 門禁抽屜：每個分類都展開全部項目；搜尋無結果 → 重設；只看未通過；Esc 關閉 ----
  document.querySelector('.gate-badge').click();
  await sleep(60);
  var cats = all('#gateCats .chip').map(function (c) { return c.textContent; });
  var catSum = 0;
  for (var ci = 1; ci < cats.length; ci++) {
    all('#gateCats .chip')[ci].click();
    catSum += all('.gate-item').length;
    all('.gate-item__btn').forEach(function (b) { b.click(); });
  }
  all('#gateCats .chip')[0].click();
  var totalItems = all('.gate-item').length;
  var inp = document.getElementById('gateSearch');
  inp.value = 'zzz_no_match'; inp.dispatchEvent(new Event('input')); await sleep(250);
  var emptyShown = !!document.querySelector('.gate-empty');
  click('#gateList', '重設篩選');
  inp.value = 'seed 2'; inp.dispatchEvent(new Event('input')); await sleep(250);
  var seed2Keys = all('.gate-item__key').map(function (e) { return e.textContent; });
  var seed2Ok = seed2Keys.every(function (k) { return k.split('/')[1] === '2'; });
  inp.value = ''; inp.dispatchEvent(new Event('input')); await sleep(200);
  all('#gateStatus .chip')[2].click();
  var failCount = all('.gate-item').length;
  all('#gateStatus .chip')[0].click();
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  log.push('gates ok');

  // ---- 主題、空白預覽與返回、重新載入預設 ----
  document.getElementById('btnTheme').click(); document.getElementById('btnTheme').click();
  document.getElementById('btnPreviewEmpty').click(); await sleep(60);
  click('#stateView', '返回先前的結果'); await sleep(60);
  var viewAfterBack = window.__seDashboard.state().view;
  document.getElementById('btnReloadDefault').click(); await sleep(1200);
  try { localStorage.removeItem('se-dash-theme'); } catch (e) { /* 忽略 */ }
  window.removeEventListener('error', onErr);

  return JSON.stringify({
    log: log, cats: cats, catItemSum: catSum, totalItems: totalItems,
    emptyShown: emptyShown, seed2Count: seed2Keys.length, seed2Ok: seed2Ok, failFilterCount: failCount,
    drawerHidden: document.getElementById('gateDrawer').hidden,
    viewAfterBack: viewAfterBack, finalView: window.__seDashboard.state().view,
    overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    uncaught: errs
  });
})()
