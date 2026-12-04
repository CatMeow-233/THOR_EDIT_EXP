/* ==========================================================================
   藍圖看板 · 圖表元件（純 SVG，沒有任何外部依賴）
   對外提供全域物件 BPCharts：
     el / svgEl      建立 DOM 與 SVG 節點（文字一律走 textContent，不拼接 HTML）
     fmt / fmtBytes  數字格式化（null 顯示為「—」，絕不當成 0）
     lineChart       折線圖：十字準線、圖例開關、可點選的標記、表格檢視
     barChart        橫向長條圖：每條可聚焦、可顯示各種子的散點與參考線
   設計規則：細線、細長條、格線退後、文字不染資料色、每張圖都有表格檢視。
   ========================================================================== */
(function (global) {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';

  /* ---------- DOM 小工具 ---------- */

  /** 建立 HTML 節點。attrs 中 text 走 textContent；on* 綁事件；其餘設屬性。 */
  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    applyAttrs(node, attrs);
    appendAll(node, children);
    return node;
  }

  /** 建立 SVG 節點。 */
  function svgEl(tag, attrs, children) {
    var node = document.createElementNS(SVG_NS, tag);
    applyAttrs(node, attrs);
    appendAll(node, children);
    return node;
  }

  function applyAttrs(node, attrs) {
    if (!attrs) return;
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'text') node.textContent = String(v);
      else if (k === 'class') node.setAttribute('class', v);
      else if (k === 'style' && typeof v === 'object') Object.keys(v).forEach(function (p) { node.style.setProperty(p, v[p]); });
      else if (k.slice(0, 2) === 'on' && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? '' : String(v));
    });
  }

  function appendAll(node, children) {
    if (children === null || children === undefined) return;
    if (!Array.isArray(children)) children = [children];
    children.forEach(function (c) {
      if (c === null || c === undefined || c === false) return;
      node.appendChild(typeof c === 'object' && c.nodeType ? c : document.createTextNode(String(c)));
    });
  }

  /** 清空並填入子節點（null 安全）。 */
  function fill(node, children) {
    while (node.firstChild) node.removeChild(node.firstChild);
    appendAll(node, children);
    return node;
  }

  /* ---------- 數字格式 ---------- */

  function isNum(v) { return typeof v === 'number' && isFinite(v); }

  /** 一般數字：缺值顯示「—」；極小或極大用科學記號；其餘保留有效位數。 */
  function fmt(v, digits) {
    if (v === null || v === undefined) return '—';
    if (typeof v === 'boolean') return v ? '是' : '否';
    if (typeof v === 'string') return v;
    if (!isNum(v)) return '—';
    var d = digits === undefined ? 4 : digits;
    var a = Math.abs(v);
    if (a === 0) return '0';
    if (a < 1e-4 || a >= 1e7) return v.toExponential(2).replace('e', '×10^').replace('^+', '^');
    if (Number.isInteger(v)) return v.toLocaleString('en-US');
    if (a >= 1000) return v.toLocaleString('en-US', { maximumFractionDigits: 1 });
    return String(parseFloat(v.toPrecision(d)));
  }

  /** 百分比（輸入是 0 到 1 的比例）。 */
  function fmtPct(v, digits) {
    if (!isNum(v)) return '—';
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  /** 位元組：自動換成 B／KB／MB。 */
  function fmtBytes(v) {
    if (!isNum(v)) return '—';
    if (v < 1024) return v.toLocaleString('en-US') + ' B';
    if (v < 1024 * 1024) return (v / 1024).toFixed(v < 10240 ? 2 : 1) + ' KB';
    return (v / 1024 / 1024).toFixed(2) + ' MB';
  }

  /* ---------- 刻度 ---------- */

  /** 產生好讀的刻度（1、2、5 的倍數）。 */
  function niceTicks(min, max, count) {
    if (!isNum(min) || !isNum(max)) return [0, 1];
    if (min === max) { var pad = Math.abs(min) > 0 ? Math.abs(min) * 0.1 : 1; min -= pad; max += pad; }
    var span = max - min;
    var raw = span / Math.max(1, count || 5);
    var pow = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / pow;
    var step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * pow;
    var start = Math.floor(min / step) * step;
    var ticks = [];
    for (var t = start; t <= max + step * 0.5; t += step) ticks.push(parseFloat(t.toPrecision(12)));
    if (ticks[ticks.length - 1] < max) ticks.push(parseFloat((ticks[ticks.length - 1] + step).toPrecision(12)));
    return ticks;
  }

  function extent(values) {
    var lo = Infinity, hi = -Infinity;
    values.forEach(function (v) { if (isNum(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } });
    return lo === Infinity ? null : [lo, hi];
  }

  /* ---------- 共用：表格檢視切換、提示框 ---------- */

  /** 「圖／表」切換鈕。onChange(showTable) */
  function viewToggle(onChange) {
    var chartBtn = el('button', { type: 'button', 'aria-pressed': 'true', text: '圖' });
    var tableBtn = el('button', { type: 'button', 'aria-pressed': 'false', text: '表' });
    function set(showTable) {
      chartBtn.setAttribute('aria-pressed', String(!showTable));
      tableBtn.setAttribute('aria-pressed', String(showTable));
      onChange(showTable);
    }
    chartBtn.addEventListener('click', function () { set(false); });
    tableBtn.addEventListener('click', function () { set(true); });
    return el('div', { class: 'viewtoggle', role: 'group', 'aria-label': '切換圖表與表格檢視' }, [chartBtn, tableBtn]);
  }

  /** 建立資料表。cols: [{label, num}]；rows: 二維陣列（值已格式化成字串）。 */
  function dataTable(caption, cols, rows) {
    var thead = el('thead', null, el('tr', null, cols.map(function (c) {
      return el('th', { class: c.num ? 'num' : c.nowrap ? 'nowrap' : null, scope: 'col', text: c.label });
    })));
    var tbody = el('tbody', null, rows.map(function (r) {
      return el('tr', null, r.map(function (cell, i) {
        return el('td', { class: cols[i] && cols[i].num ? 'num' : cols[i] && cols[i].nowrap ? 'nowrap' : null, text: cell });
      }));
    }));
    return el('div', { class: 'tablewrap' }, el('table', { class: 'data' }, [
      caption ? el('caption', { text: caption }) : null, thead, tbody
    ]));
  }

  /** 提示框：掛在 host（position: relative）內，位置會自動避開邊界。 */
  function makeTooltip(host) {
    var tip = el('div', { class: 'tooltip', role: 'status', hidden: true });
    host.appendChild(tip);
    return {
      show: function (title, rows, x, y) {
        fill(tip, [
          title ? el('div', { class: 'tooltip__title', text: title }) : null
        ].concat(rows.map(function (r) {
          return el('div', { class: 'tooltip__row' }, [
            el('span', { class: 'tooltip__key', style: { color: r.color || 'transparent' } }),
            el('span', { class: 'tooltip__name', text: r.name }),
            el('span', { class: 'tooltip__val', text: r.value })
          ]);
        })));
        tip.hidden = false;
        var hw = host.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        var left = x + 14;
        if (left + tw > hw) left = Math.max(0, x - tw - 14);
        var top = Math.max(0, y - th - 10);
        tip.style.left = left + 'px';
        tip.style.top = top + 'px';
      },
      hide: function () { tip.hidden = true; }
    };
  }

  /* ---------- 折線圖 ---------- */
  /*
     opts = {
       series:   [{ key, name, color, points: [[x, y], ...], dots: false }],
       markers:  [{ x, y, shape: 'circle'|'diamond'|'square', color, label, key }]   // 可點選
       refLines: [{ y, label }],
       xLabel, yLabel, height, xFormat, yFormat,
       caption,                  // 表格檢視的標題
       selectedMarker,           // 被選中的標記 key
       onPickMarker(marker),     // 點選標記
       hidden: {}                // 被關掉的系列 key（由圖例切換，呼叫端可保存）
     }
  */
  function lineChart(host, opts) {
    var hidden = opts.hidden || {};
    var showTable = false;
    var legend = el('div', { class: 'legend' });
    var plot = el('div', { class: 'chart' });
    var tableHost = el('div', { hidden: true });
    var head = el('div', { class: 'row' }, [legend, el('span', { class: 'spacer' }), viewToggle(function (t) {
      showTable = t; plot.hidden = t; tableHost.hidden = !t;
    })]);
    fill(host, [head, plot, tableHost]);

    var xf = opts.xFormat || function (v) { return fmt(v, 3); };
    var yf = opts.yFormat || function (v) { return fmt(v, 4); };

    function visibleSeries() { return opts.series.filter(function (s) { return !hidden[s.key]; }); }

    function drawLegend() {
      var items = opts.series.map(function (s) {
        // 只有一條系列時不需要圖例（標題已經說明畫的是什麼）
        if (opts.series.length < 2) return null;
        return el('button', {
          type: 'button', class: 'legend__item', 'aria-pressed': String(!hidden[s.key]),
          title: '顯示或隱藏「' + s.name + '」',
          onclick: function () {
            // 至少保留一條系列，避免整張圖變空白
            var on = visibleSeries();
            if (!hidden[s.key] && on.length <= 1) return;
            hidden[s.key] = !hidden[s.key];
            drawLegend(); draw();
          }
        }, [el('span', { class: 'legend__key', style: { color: s.color } }), el('span', { text: s.name })]);
      });
      (opts.markerLegend || []).forEach(function (m) {
        items.push(el('span', { class: 'legend__item legend__item--static' }, [
          el('span', { class: 'legend__key legend__key--dot', style: { color: m.color, 'border-radius': m.shape === 'circle' ? '50%' : m.shape === 'diamond' ? '0' : '2px', transform: m.shape === 'diamond' ? 'rotate(45deg) scale(.85)' : null } }),
          el('span', { text: m.label })
        ]));
      });
      fill(legend, items);
    }

    function drawTable() {
      // 以所有系列的 x 聯集為列
      var xs = [];
      var seen = {};
      opts.series.forEach(function (s) { s.points.forEach(function (p) { if (!seen[p[0]]) { seen[p[0]] = 1; xs.push(p[0]); } }); });
      xs.sort(function (a, b) { return a - b; });
      var maps = opts.series.map(function (s) { var m = {}; s.points.forEach(function (p) { m[p[0]] = p[1]; }); return m; });
      var cols = [{ label: opts.xLabel || 'x', num: true }].concat(opts.series.map(function (s) { return { label: s.name, num: true }; }));
      var rows = xs.map(function (x) { return [xf(x)].concat(maps.map(function (m) { return x in m ? yf(m[x]) : '—'; })); });
      fill(tableHost, dataTable(opts.caption || null, cols, rows));
    }

    function draw() {
      var W = Math.max(320, plot.clientWidth || host.clientWidth || 640);
      var H = opts.height || 260;
      var m = { l: 54, r: 16, t: 10, b: 38 };
      var vis = visibleSeries();
      var yTitleW = opts.yLabel ? 20 : 0;   // 直排的 y 軸標題佔用的寬度
      var allX = [], allY = [];
      vis.forEach(function (s) { s.points.forEach(function (p) { allX.push(p[0]); allY.push(p[1]); }); });
      (opts.markers || []).forEach(function (k) { allX.push(k.x); allY.push(k.y); });
      (opts.refLines || []).forEach(function (r) { allY.push(r.y); });
      var ex = extent(allX), ey = extent(allY);
      if (!ex || !ey) {
        fill(plot, el('div', { class: 'state' }, el('div', { class: 'state__title', text: '這張圖沒有可畫的數值' })));
        return;
      }
      var yt = niceTicks(ey[0], ey[1], 5);
      var y0 = yt[0], y1 = yt[yt.length - 1];
      // 左邊界 = y 軸標題 + 最長的刻度文字 + 間距
      var longest = 0;
      yt.forEach(function (t) { longest = Math.max(longest, yf(t).length); });
      m.l = Math.min(120, yTitleW + longest * 6.6 + 14);
      var x0 = ex[0], x1 = ex[1] === ex[0] ? ex[0] + 1 : ex[1];
      var px = function (x) { return m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r); };
      var py = function (y) { return H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b); };

      var svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img', 'aria-label': opts.ariaLabel || opts.caption || '折線圖' });

      // 水平格線與 y 軸刻度（退後、實線）
      yt.forEach(function (t) {
        svg.appendChild(svgEl('line', { class: 'gridline', x1: m.l, x2: W - m.r, y1: py(t), y2: py(t) }));
        svg.appendChild(svgEl('text', { class: 'tick', x: m.l - 8, y: py(t) + 4, 'text-anchor': 'end', text: yf(t) }));
      });
      // x 軸
      svg.appendChild(svgEl('line', { class: 'axisline', x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
      var xt = opts.xTicks || niceTicks(x0, x1, Math.max(3, Math.floor(W / 110))).filter(function (t) { return t >= x0 - 1e-9 && t <= x1 + 1e-9; });
      xt.forEach(function (t) {
        svg.appendChild(svgEl('text', { class: 'tick', x: px(t), y: H - m.b + 16, 'text-anchor': 'middle', text: xf(t) }));
      });
      if (opts.xLabel) svg.appendChild(svgEl('text', { class: 'axis-title', x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', text: opts.xLabel }));
      if (opts.yLabel) svg.appendChild(svgEl('text', { class: 'axis-title', x: 11, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', transform: 'rotate(-90 11 ' + (m.t + H - m.b) / 2 + ')', text: opts.yLabel }));

      // 參考線（例如隨機猜測的基準）
      (opts.refLines || []).forEach(function (r) {
        svg.appendChild(svgEl('line', { class: 'refline', x1: m.l, x2: W - m.r, y1: py(r.y), y2: py(r.y) }));
        svg.appendChild(svgEl('text', { x: W - m.r, y: py(r.y) - 4, 'text-anchor': 'end', text: r.label }));
      });

      // 系列線
      vis.forEach(function (s) {
        var d = '';
        var pen = false;
        s.points.forEach(function (p) {
          if (!isNum(p[1])) { pen = false; return; }   // 缺值就斷線，不補 0
          d += (pen ? 'L' : 'M') + px(p[0]).toFixed(1) + ' ' + py(p[1]).toFixed(1);
          pen = true;
        });
        svg.appendChild(svgEl('path', { class: 'series', d: d, style: { stroke: s.color } }));
        if (s.dots) s.points.forEach(function (p) {
          if (isNum(p[1])) svg.appendChild(svgEl('circle', { class: 'dot', cx: px(p[0]), cy: py(p[1]), r: 4, style: { fill: s.color } }));
        });
      });

      // 十字準線
      var cross = svgEl('line', { class: 'crosshair', y1: m.t, y2: H - m.b, visibility: 'hidden' });
      svg.appendChild(cross);
      var focusDots = svgEl('g');
      svg.appendChild(focusDots);

      // 可點選的標記（每個標記有比圖形大的透明點擊範圍）
      (opts.markers || []).forEach(function (k) {
        var cx = px(k.x), cy = py(k.y), g = svgEl('g', {
          tabindex: 0, role: 'button', 'aria-label': k.label,
          onclick: function () { if (opts.onPickMarker) opts.onPickMarker(k); },
          onkeydown: function (e) { if ((e.key === 'Enter' || e.key === ' ') && opts.onPickMarker) { e.preventDefault(); opts.onPickMarker(k); } },
          onfocus: function () { tip.show(k.title || '', k.rows || [], cx, cy); },
          onblur: function () { tip.hide(); }
        });
        var shape;
        if (k.shape === 'diamond') shape = svgEl('rect', { class: 'dot', x: cx - 5, y: cy - 5, width: 10, height: 10, transform: 'rotate(45 ' + cx + ' ' + cy + ')', style: { fill: k.color } });
        else if (k.shape === 'square') shape = svgEl('rect', { class: 'dot', x: cx - 5, y: cy - 5, width: 10, height: 10, rx: 1.5, style: { fill: k.color } });
        else shape = svgEl('circle', { class: 'dot', cx: cx, cy: cy, r: 5.5, style: { fill: k.color } });
        g.appendChild(shape);
        if (opts.selectedMarker !== undefined && opts.selectedMarker === k.key) g.appendChild(svgEl('circle', { class: 'marker-ring', cx: cx, cy: cy, r: 10 }));
        g.appendChild(svgEl('circle', { class: 'hit', cx: cx, cy: cy, r: 13 }));
        g.addEventListener('pointerenter', function () { tip.show(k.title || '', k.rows || [], cx, cy); });
        g.addEventListener('pointerleave', function () { tip.hide(); });
        svg.appendChild(g);
      });

      fill(plot, svg);
      var tip = makeTooltip(plot);

      // 指標移動：吸附到最近的 x，列出每條可見系列在該處的值
      var xsSorted = [];
      var seenX = {};
      vis.forEach(function (s) { s.points.forEach(function (p) { if (!seenX[p[0]]) { seenX[p[0]] = 1; xsSorted.push(p[0]); } }); });
      xsSorted.sort(function (a, b) { return a - b; });
      function nearestX(xv) {
        var best = null, bd = Infinity;
        xsSorted.forEach(function (x) { var d = Math.abs(x - xv); if (d < bd) { bd = d; best = x; } });
        return best;
      }
      function showAt(xv) {
        if (xv === null || !vis.length) return;
        var cx = px(xv);
        cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
        while (focusDots.firstChild) focusDots.removeChild(focusDots.firstChild);
        var rows = [];
        var topY = H;
        vis.forEach(function (s) {
          var hit = null;
          for (var i = 0; i < s.points.length; i++) if (s.points[i][0] === xv) { hit = s.points[i]; break; }
          if (!hit || !isNum(hit[1])) { rows.push({ name: s.name, value: '—', color: s.color }); return; }
          focusDots.appendChild(svgEl('circle', { class: 'dot', cx: cx, cy: py(hit[1]), r: 4, style: { fill: s.color } }));
          topY = Math.min(topY, py(hit[1]));
          rows.push({ name: s.name, value: yf(hit[1]), color: s.color });
        });
        tip.show((opts.xLabel || 'x') + ' = ' + xf(xv), rows, cx, topY);
      }
      if (vis.length && !opts.noCrosshair) {
        svg.addEventListener('pointermove', function (e) {
          if (e.target && e.target.closest && e.target.closest('[role="button"]')) return;  // 標記自己處理
          var rect = svg.getBoundingClientRect();
          var xv = x0 + ((e.clientX - rect.left) / rect.width * W - m.l) / (W - m.l - m.r) * (x1 - x0);
          showAt(nearestX(xv));
        });
        svg.addEventListener('pointerleave', function () {
          cross.setAttribute('visibility', 'hidden');
          while (focusDots.firstChild) focusDots.removeChild(focusDots.firstChild);
          tip.hide();
        });
      }
    }

    drawLegend(); draw(); drawTable();
    return {
      redraw: function () { draw(); },
      update: function (patch) { Object.keys(patch).forEach(function (k) { opts[k] = patch[k]; }); drawLegend(); draw(); drawTable(); }
    };
  }

  /* ---------- 橫向長條圖 ---------- */
  /*
     opts = {
       rows: [{ label, value, color, note, dots: [數值...], emphasis: true|false }],
       valueFormat, max, min, refLine: { value, label }, caption, unit,
       dotsLabel                   // 散點代表什麼（例如「各種子」）
     }
     缺值（null）的列不畫長條，只在數值欄顯示「—」。
  */
  function barChart(host, opts) {
    var plot = el('div', { class: 'chart' });
    var tableHost = el('div', { hidden: true });
    var note = opts.dotsLabel ? el('div', { class: 'legend' }, el('span', { class: 'legend__item legend__item--static' }, [
      el('span', { class: 'legend__key legend__key--dot', style: { color: 'var(--text-2)' } }), el('span', { text: opts.dotsLabel })
    ])) : el('span');
    fill(host, [el('div', { class: 'row' }, [note, el('span', { class: 'spacer' }), viewToggle(function (t) { plot.hidden = t; tableHost.hidden = !t; })]), plot, tableHost]);
    var vf = opts.valueFormat || function (v) { return fmt(v, 4); };

    function draw() {
      var W = Math.max(300, plot.clientWidth || host.clientWidth || 520);
      var longestLabel = 0;
      opts.rows.forEach(function (r) {
        // 全形字約 12.5px、半形字約 7px
        var w = 0;
        for (var k = 0; k < r.label.length; k++) w += r.label.charCodeAt(k) > 255 ? 12.5 : 7;
        longestLabel = Math.max(longestLabel, w);
      });
      var rowH = 34, m = { l: Math.min(W * 0.46, Math.max(80, longestLabel + 16)), r: 76, t: 6, b: opts.refLine ? 22 : 8 };
      var H = m.t + m.b + rowH * opts.rows.length;
      var vals = [];
      opts.rows.forEach(function (r) { if (isNum(r.value)) vals.push(r.value); (r.dots || []).forEach(function (d) { if (isNum(d)) vals.push(d); }); });
      if (opts.refLine && isNum(opts.refLine.value)) vals.push(opts.refLine.value);
      var ex = extent(vals);
      if (!ex) {
        fill(plot, el('div', { class: 'state' }, el('div', { class: 'state__title', text: '這張圖沒有可畫的數值' })));
        return;
      }
      var lo = Math.min(0, isNum(opts.min) ? opts.min : ex[0]);
      var hi = Math.max(0, isNum(opts.max) ? opts.max : ex[1]);
      if (hi === lo) hi = lo + 1;
      var px = function (v) { return m.l + (v - lo) / (hi - lo) * (W - m.l - m.r); };
      var svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img', 'aria-label': opts.ariaLabel || opts.caption || '長條圖' });
      var tip;

      // 零基準線（長條一律從這條線長出去）
      svg.appendChild(svgEl('line', { class: 'axisline', x1: px(0), x2: px(0), y1: m.t, y2: H - m.b }));

      opts.rows.forEach(function (r, i) {
        var cy = m.t + rowH * i + rowH / 2;
        var g = svgEl('g', { tabindex: 0, role: 'img', 'aria-label': r.label + '：' + vf(r.value) + (r.note ? '，' + r.note : '') });
        svg.appendChild(g);
        // 類別標籤（文字用文字色，不染資料色；太長就截斷並保留完整內容在提示框）
        var shown = r.label, used = 0;
        for (var k = 0; k < r.label.length; k++) {
          used += r.label.charCodeAt(k) > 255 ? 12.5 : 7;
          if (used > m.l - 26 && k < r.label.length - 1) { shown = r.label.slice(0, k) + '…'; break; }
        }
        g.appendChild(svgEl('text', { x: m.l - 10, y: cy + 4, 'text-anchor': 'end', style: { fill: 'var(--text)', 'font-size': '12.5px' }, text: shown }));
        var endX = px(0);
        if (isNum(r.value)) {
          var a = px(0), b = px(r.value);
          var x = Math.min(a, b), w = Math.max(1, Math.abs(b - a));
          // 細長條：資料端圓角 4px，基準端方角
          var rr = Math.min(4, w);
          var d = r.value >= 0
            ? 'M' + x + ' ' + (cy - 8) + 'h' + (w - rr) + 'a' + rr + ' ' + rr + ' 0 0 1 ' + rr + ' ' + rr + 'v' + (16 - 2 * rr) + 'a' + rr + ' ' + rr + ' 0 0 1 -' + rr + ' ' + rr + 'h-' + (w - rr) + 'z'
            : 'M' + (x + w) + ' ' + (cy - 8) + 'h-' + (w - rr) + 'a' + rr + ' ' + rr + ' 0 0 0 -' + rr + ' ' + rr + 'v' + (16 - 2 * rr) + 'a' + rr + ' ' + rr + ' 0 0 0 ' + rr + ' ' + rr + 'h' + (w - rr) + 'z';
          g.appendChild(svgEl('path', { class: 'bar', d: d, style: { fill: r.color || 'var(--s-1)' } }));
          endX = r.value >= 0 ? b : a;
        }
        // 各種子的散點（帶表面色外圈，重疊時仍看得清）
        (r.dots || []).forEach(function (dv) {
          if (isNum(dv)) g.appendChild(svgEl('circle', { class: 'dot', cx: px(dv), cy: cy, r: 3.5, style: { fill: 'var(--text-2)' } }));
        });
        var dotMax = extent(r.dots || []);
        var labelX = Math.max(endX, dotMax ? px(dotMax[1]) : endX) + 8;
        g.appendChild(svgEl('text', { class: 'datalabel', x: labelX, y: cy + 4, text: vf(r.value) }));
        // 整列都是點擊／聚焦範圍
        var hit = svgEl('rect', { class: 'hit', x: 0, y: cy - rowH / 2, width: W, height: rowH });
        g.appendChild(hit);
        function show() {
          var rows = [{ name: opts.unit || '數值', value: vf(r.value), color: r.color || 'var(--s-1)' }];
          if (r.dots && r.dots.length) rows.push({ name: opts.dotsLabel || '各點', value: r.dots.map(function (v) { return vf(v); }).join('、') });
          if (r.note) rows.push({ name: '說明', value: r.note });
          tip.show(r.label, rows, Math.min(W - 40, labelX), cy);
        }
        g.addEventListener('pointerenter', show);
        g.addEventListener('pointerleave', function () { tip.hide(); });
        g.addEventListener('focus', show);
        g.addEventListener('blur', function () { tip.hide(); });
      });

      if (opts.refLine && isNum(opts.refLine.value)) {
        var rx = px(opts.refLine.value);
        svg.appendChild(svgEl('line', { class: 'refline', x1: rx, x2: rx, y1: m.t, y2: H - m.b }));
        svg.appendChild(svgEl('text', { x: rx, y: H - 6, 'text-anchor': 'middle', text: opts.refLine.label + ' ' + vf(opts.refLine.value) }));
      }
      fill(plot, svg);
      tip = makeTooltip(plot);
    }

    function drawTable() {
      var hasDots = opts.rows.some(function (r) { return r.dots && r.dots.length; });
      var cols = [{ label: opts.categoryLabel || '項目' }, { label: opts.unit || '數值', num: true }];
      if (hasDots) cols.push({ label: opts.dotsLabel || '各點' });
      cols.push({ label: '說明' });
      fill(tableHost, dataTable(opts.caption || null, cols, opts.rows.map(function (r) {
        var row = [r.label, vf(r.value)];
        if (hasDots) row.push((r.dots || []).map(function (v) { return vf(v); }).join('、') || '—');
        row.push(r.note || '');
        return row;
      })));
    }

    draw(); drawTable();
    return { redraw: draw };
  }

  global.BPCharts = {
    el: el, svgEl: svgEl, fill: fill, isNum: isNum,
    fmt: fmt, fmtPct: fmtPct, fmtBytes: fmtBytes,
    niceTicks: niceTicks, extent: extent,
    dataTable: dataTable, viewToggle: viewToggle, makeTooltip: makeTooltip,
    lineChart: lineChart, barChart: barChart
  };
})(window);
