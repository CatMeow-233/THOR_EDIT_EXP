/* ==========================================================================
   藍圖看板 · 介面小元件（狀態標籤、數字方塊、空白與錯誤狀態、圖示）
   對外提供全域物件 BPUI。所有文字都以 textContent 寫入，不拼接 HTML。
   ========================================================================== */
(function (global) {
  'use strict';
  var C = global.BPCharts;
  var el = C.el, svgEl = C.svgEl;

  /* 行內圖示（16×16，線條風格）。狀態一律「圖示＋文字」，不只靠顏色。 */
  var ICONS = {
    check: 'M3 8.5l3.2 3.2L13 4.8',
    cross: 'M4 4l8 8M12 4l-8 8',
    warn: 'M8 2.2l6.3 11H1.7L8 2.2zM8 6.5v3.4M8 11.6v.2',
    info: 'M8 7.2v4.3M8 4.6v.2M8 14.5a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13z',
    back: 'M6.5 3.5L3 7l3.5 3.5M3 7h6.5a3.5 3.5 0 0 1 0 7H7',
    shield: 'M8 1.8l5 1.9v3.9c0 3.1-2.1 5.4-5 6.6-2.9-1.2-5-3.5-5-6.6V3.7l5-1.9z',
    play: 'M5 3.2v9.6l8-4.8-8-4.8z',
    pause: 'M5 3v10M11 3v10',
    prev: 'M10 3L5 8l5 5',
    next: 'M6 3l5 5-5 5',
    split: 'M3 8h4m0 0l5-4m-5 4l5 4',
    dot: 'M8 8h.01'
  };

  function icon(name) {
    return svgEl('svg', { class: 'icon', viewBox: '0 0 16 16', 'aria-hidden': 'true' },
      svgEl('path', { d: ICONS[name] || ICONS.dot, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  }

  /** 狀態標籤。kind: good | warn | bad | accent | 空字串（中性） */
  function pill(kind, text, iconName, title) {
    return el('span', { class: 'pill' + (kind ? ' pill--' + kind : ''), title: title || null }, [iconName ? icon(iconName) : null, el('span', { text: text })]);
  }

  /** 數字方塊。value 可以是字串或節點；unit 會以小字接在後面。 */
  function tile(label, value, note, opts) {
    opts = opts || {};
    var valueNode = el('div', { class: 'tile__value' }, [value, opts.unit ? el('small', { text: opts.unit }) : null]);
    return el('div', { class: 'tile' + (opts.kind ? ' tile--' + opts.kind : '') + (opts.hero ? ' tile--hero' : '') + (opts.wide ? ' tile--wide' : ''), title: opts.title || null }, [
      el('div', { class: 'tile__label', text: label }), valueNode,
      note ? el('div', { class: 'tile__note' }, note) : null
    ]);
  }

  /** 空白狀態：說明少了什麼，並給出可以直接複製的指令。 */
  function emptyState(title, body, cmd) {
    return el('div', { class: 'state', role: 'status' }, [
      el('div', { class: 'state__title', text: title }),
      body ? el('p', { class: 'muted', text: body }) : null,
      cmd ? el('code', { class: 'state__cmd', text: cmd }) : null
    ]);
  }

  /** 錯誤狀態：說明出了什麼事，附上復原用的按鈕。 */
  function errorState(title, body, actions) {
    return el('div', { class: 'state state--error', role: 'alert' }, [
      el('div', { class: 'state__title', text: title }),
      body ? el('p', { text: body }) : null,
      actions && actions.length ? el('div', { class: 'row' }, actions) : null
    ]);
  }

  /** 名稱—數值清單。pairs: [[名稱, 值或節點], ...]；值為 null 的列顯示「—」。 */
  function kv(pairs) {
    var dl = el('dl', { class: 'kv' });
    pairs.forEach(function (p) {
      if (!p) return;
      dl.appendChild(el('dt', { text: p[0] }));
      dl.appendChild(el('dd', null, p[1] === null || p[1] === undefined ? '—' : p[1]));
    });
    return dl;
  }

  /** 安全取值：get(obj, 'a.b.c')，任何一層不存在都回傳 null。 */
  function get(obj, path) {
    var cur = obj;
    var parts = path.split('.');
    for (var i = 0; i < parts.length; i++) {
      if (cur === null || cur === undefined || typeof cur !== 'object') return null;
      cur = cur[parts[i]];
    }
    return cur === undefined ? null : cur;
  }

  function arr(v) { return Array.isArray(v) ? v : []; }

  /** 章節標題列。 */
  function sectionHead(title, chapter, lead) {
    return el('div', null, [
      el('div', { class: 'section__head' }, [
        el('h2', { class: 'section__title', text: title }),
        chapter ? el('span', { class: 'section__chapter', text: chapter }) : null
      ]),
      lead ? el('p', { class: 'section__lead', text: lead }) : null
    ]);
  }

  /** 卡片。body 可以是節點或節點陣列。 */
  function card(title, sub, body, actions) {
    return el('div', { class: 'card' }, [
      title ? el('div', { class: 'card__head' }, [
        el('div', null, [el('h3', { class: 'card__title', text: title }), sub ? el('p', { class: 'card__sub', text: sub }) : null]),
        actions || null
      ]) : null
    ].concat(Array.isArray(body) ? body : [body]));
  }

  /** 把資料集的 caveats 列成提示條；沒有就不顯示。 */
  function caveats(list, title) {
    list = arr(list);
    if (!list.length) return null;
    return el('div', { class: 'banner banner--warn' }, [
      el('span', { class: 'banner__icon' }, icon('warn')),
      el('div', { class: 'banner__body' }, [
        el('strong', { text: title || '示範自己回報的限制' }),
        el('ul', null, list.map(function (t) { return el('li', { text: String(t) }); }))
      ])
    ]);
  }

  /** 一組互斥的選項按鈕（單選），支援左右方向鍵。items: [{id, label, count}] */
  function chipGroup(label, items, selected, onPick, fid) {
    var group = el('div', { class: 'row', role: 'tablist', 'aria-label': label });
    items.forEach(function (it, i) {
      var b = el('button', {
        type: 'button', class: 'chip', role: 'tab', 'aria-selected': String(it.id === selected),
        tabindex: it.id === selected ? 0 : -1, 'data-fid': fid ? fid + ':' + it.id : null,
        onclick: function () { onPick(it.id); },
        onkeydown: function (e) {
          var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
          if (!d) return;
          e.preventDefault();
          onPick(items[(i + d + items.length) % items.length].id);
        }
      }, [it.icon ? icon(it.icon) : null, el('span', { text: it.label }),
          it.count !== undefined && it.count !== null ? el('span', { class: 'chip__count', text: String(it.count) }) : null]);
      group.appendChild(b);
    });
    return group;
  }

  global.BPUI = {
    icon: icon, pill: pill, tile: tile, emptyState: emptyState, errorState: errorState,
    kv: kv, get: get, arr: arr, sectionHead: sectionHead, card: card, caveats: caveats, chipGroup: chipGroup
  };
})(window);
