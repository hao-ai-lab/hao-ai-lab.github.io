(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var svg = document.getElementById('fig');
  var tip = document.getElementById('tip');
  var replayBtn = document.getElementById('replay');

  function el(tag, attrs, parent, txt) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (txt != null) n.textContent = txt;
    if (parent) parent.appendChild(n);
    return n;
  }

  var PANELS = [
    {
      title: 'Qwen3.6-35B-A3B', sub: 'BF16 · TP4 · vs. vLLM 0.34.0 · 1.13×–1.43×', baseName: 'vLLM 0.34.0',
      xDom: [150, 1280], yDom: [0, 4500], xTicks: [200, 400, 600, 800, 1000, 1200], yTicks: [0, 1000, 2000, 3000, 4000],
      hlse: [['c1',1190.87,297.72],['c8',811.14,1622.28],['c16',547.54,2190.17],['c32',384.81,3078.45],['c64',258.38,4134.07]],
      base: [['c1',832.42,208.10],['c8',644.98,1289.96],['c16',477.75,1911.01],['c32',339.31,2714.44],['c64',220.74,3531.86]],
      pills: [{ pt: 'c64', txt: '1.17×', dx: 70, dy: -2 }, { pt: 'c1', txt: '1.43×', dx: -6, dy: -40 }]
    },
    {
      title: 'DeepSeek-V4.1-Flash', sub: 'TP4 · vs. vLLM 0.34.0 · 1.11×–1.40×', baseName: 'vLLM 0.34.0',
      xDom: [150, 900], yDom: [0, 4000], xTicks: [200, 300, 400, 500, 600, 700, 800, 900], yTicks: [0, 1000, 2000, 3000, 4000],
      hlse: [['c1',819.16,204.79],['c8',507.90,1015.80],['c16',395.01,1580.03],['c32',306.51,2452.11],['c64',219.17,3506.76]],
      base: [['c1',612.24,153.06],['c8',363.89,727.78],['c16',316.09,1264.36],['c32',266.35,2130.83],['c64',197.59,3161.46]],
      pills: [{ pt: 'c64', txt: '1.11×', dx: 76, dy: -2 }, { pt: 'c1', txt: '1.34×', dx: -6, dy: -40 }]
    },
    {
      title: 'Qwen3.8-Flash-Next', sub: 'NVFP4 · TP8 · vs. vLLM 0.34.0 · 1.11×–1.38×', baseName: 'vLLM 0.34.0',
      xDom: [160, 700], yDom: [0, 2100], xTicks: [200, 300, 400, 500, 600, 700], yTicks: [0, 500, 1000, 1500, 2000],
      hlse: [['c1',627.68,78.46],['c8',446.40,446.40],['c16',406.00,811.99],['c32',330.02,1320.06],['c64',239.34,1914.75]],
      base: [['c1',456.29,57.04],['c8',401.32,401.32],['c16',334.33,668.67],['c32',264.88,1059.51],['c64',214.47,1715.75]],
      pills: [{ pt: 'c64', txt: '1.12×', dx: 70, dy: -2 }, { pt: 'c1', txt: '1.38×', dx: -6, dy: -40 }]
    },
    {
      title: 'Amazon Ergo', sub: 'MXFP4 · TEP8 · vs. SGLang · 1.14×–1.27×', baseName: 'SGLang',
      xDom: [60, 365], yDom: [0, 840], xTicks: [100, 150, 200, 250, 300, 350], yTicks: [0, 200, 400, 600, 800],
      hlse: [['c1',329.65,41.21],['c8',217.99,217.99],['c16',181.60,363.20],['c32',138.68,554.74],['c64',95.73,765.84]],
      base: [['c1',258.96,32.37],['c8',186.53,186.53],['c16',153.36,306.71],['c32',119.53,478.12],['c64',83.64,669.11]],
      pills: [{ pt: 'c64', txt: '1.14×', dx: 72, dy: -2 }, { pt: 'c1', txt: '1.27×', dx: -6, dy: -40 }]
    }
  ];

  // Top legend
  var leg = el('g', {}, svg);
  el('line', { x1: 270, y1: 18, x2: 306, y2: 18, stroke: 'var(--hlse)', 'stroke-width': 2.6 }, leg);
  el('circle', { cx: 288, cy: 18, r: 3.8, fill: 'var(--hlse)' }, leg);
  el('text', { x: 314, y: 22, class: 't-ax', style: 'fill:var(--ink);font-weight:700' }, leg, 'HLSE (ours)');
  el('line', { x1: 422, y1: 18, x2: 458, y2: 18, stroke: 'var(--base)', 'stroke-width': 2.2, 'stroke-dasharray': '5 4' }, leg);
  el('rect', { x: 436, y: 14, width: 8, height: 8, fill: 'var(--bg)', stroke: 'var(--base)', 'stroke-width': 1.8 }, leg);
  el('text', { x: 466, y: 22, class: 't-ax', style: 'fill:var(--ink);font-weight:600' }, leg, 'Baseline (vLLM 0.34.0 / SGLang)');

  var basePaths = [], hlsePaths = [], popEls = [];

  PANELS.forEach(function (cfg, idx) {
    var col = idx % 2, row = Math.floor(idx / 2);
    var ox = col === 0 ? 78 : 526;
    var oy = row === 0 ? 92 : 368;
    var pw = 360, ph = 185;
    var sx = function (v) { return ox + ((v - cfg.xDom[0]) / (cfg.xDom[1] - cfg.xDom[0])) * pw; };
    var sy = function (v) { return oy + ph - ((v - cfg.yDom[0]) / (cfg.yDom[1] - cfg.yDom[0])) * ph; };

    el('text', { x: ox, y: oy - 26, class: 't-title' }, svg, cfg.title);
    el('text', { x: ox, y: oy - 10, class: 't-sub' }, svg, cfg.sub);
    el('text', { x: ox + pw - 4, y: row === 1 ? oy + 23 : oy + 14, class: 't-sub', 'text-anchor': 'end' }, svg, '↗ better');

    cfg.yTicks.forEach(function (y) {
      var py = sy(y);
      el('line', { x1: ox, y1: py, x2: ox + pw, y2: py, stroke: 'var(--base-2)', 'stroke-width': 1 }, svg);
      el('text', { x: ox - 8, y: py + 4, class: 't-ax', 'text-anchor': 'end' }, svg, y.toLocaleString());
    });
    cfg.xTicks.forEach(function (x) {
      var px = sx(x);
      el('line', { x1: px, y1: oy, x2: px, y2: oy + ph, stroke: 'var(--base-2)', 'stroke-width': 1 }, svg);
      el('text', { x: px, y: oy + ph + 16, class: 't-ax', 'text-anchor': 'middle' }, svg, x.toLocaleString());
    });
    el('line', { x1: ox, y1: oy + ph, x2: ox + pw, y2: oy + ph, stroke: 'var(--line)', 'stroke-width': 1.2 }, svg);
    el('line', { x1: ox, y1: oy, x2: ox, y2: oy + ph, stroke: 'var(--line)', 'stroke-width': 1.2 }, svg);

    if (col === 0) {
      el('text', { x: 18, y: oy + ph / 2, class: 't-ax', 'text-anchor': 'middle', transform: 'rotate(-90 18 ' + (oy + ph / 2) + ')' }, svg, 'Throughput (tok/s/GPU)');
    }
    if (row === 1) {
      el('text', { x: ox + pw / 2, y: oy + ph + 40, class: 't-ax', 'text-anchor': 'middle' }, svg, 'Per-user interactivity (tok/s/user)');
    }

    // Dotted shift connectors
    cfg.hlse.forEach(function (hp, i) {
      var bp = cfg.base[i];
      var l = el('line', {
        x1: sx(bp[1]), y1: sy(bp[2]), x2: sx(hp[1]), y2: sy(hp[2]),
        stroke: 'var(--hlse-2)', 'stroke-width': 1.3, 'stroke-dasharray': '2 3', class: 'pop'
      }, svg);
      popEls.push(l);
    });

    // Baseline path
    var bd = cfg.base.map(function (p, i) { return (i ? 'L' : 'M') + sx(p[1]).toFixed(1) + ' ' + sy(p[2]).toFixed(1); }).join(' ');
    var bpEl = el('path', { d: bd, fill: 'none', stroke: 'var(--base)', 'stroke-width': 2.1, 'stroke-dasharray': '6 4', class: 'line-draw' }, svg);
    basePaths.push(bpEl);

    // HLSE path
    var hd = cfg.hlse.map(function (p, i) { return (i ? 'L' : 'M') + sx(p[1]).toFixed(1) + ' ' + sy(p[2]).toFixed(1); }).join(' ');
    var hpEl = el('path', { d: hd, fill: 'none', stroke: 'var(--hlse)', 'stroke-width': 2.8, class: 'line-draw' }, svg);
    hlsePaths.push(hpEl);

    // Points + hover
    cfg.base.forEach(function (p) {
      var r = el('rect', { x: sx(p[1]) - 4, y: sy(p[2]) - 4, width: 8, height: 8, fill: 'var(--bg)', stroke: 'var(--base)', 'stroke-width': 1.8, class: 'pop' }, svg);
      popEls.push(r);
    });
    cfg.hlse.forEach(function (p, i) {
      var px = sx(p[1]), py = sy(p[2]);
      var bp = cfg.base[i];
      var sp = (p[1] / bp[1]).toFixed(2);
      var c = el('circle', { cx: px, cy: py, r: 4.5, fill: 'var(--hlse)', class: 'pop hit' }, svg);
      var lx = p[0] === 'c1' ? px : (p[0] === 'c64' ? px - 6 : px + 12);
      var ly = p[0] === 'c1' ? py - 12 : (p[0] === 'c64' ? py - 9 : py - 6);
      var la = p[0] === 'c1' ? 'middle' : (p[0] === 'c64' ? 'end' : 'start');
      var lbl = el('text', { x: lx, y: ly, class: 't-pt pop', 'text-anchor': la }, svg, p[0]);
      popEls.push(c, lbl);

      var hit = el('circle', { cx: px, cy: py, r: 14, fill: 'transparent', class: 'hit' }, svg);
      hit.addEventListener('pointerenter', function (ev) {
        var shortBase = cfg.baseName.replace(/\s+\d[\d.]*$/, '');
        tip.innerHTML =
          '<div class="tip-hd"><strong>' + cfg.title + ' · ' + p[0] + '</strong><span class="tip-sp">' + sp + '×</span></div>' +
          '<div class="tip-grid">' +
            '<span></span><span class="tip-col">tok/s/user</span><span class="tip-col">tok/s/GPU</span>' +
            '<span class="tip-lbl hl">HLSE</span><span class="tip-val hl">' + p[1].toFixed(1) + '</span><span class="tip-val hl">' + p[2].toFixed(1) + '</span>' +
            '<span class="tip-lbl base">' + shortBase + '</span><span class="tip-val base">' + bp[1].toFixed(1) + '</span><span class="tip-val base">' + bp[2].toFixed(1) + '</span>' +
          '</div>';
        tip.classList.add('on');
        tip.style.left = Math.min(window.innerWidth - 265, Math.max(10, ev.clientX + 12)) + 'px';
        tip.style.top = Math.max(10, ev.clientY - 92) + 'px';
      });
      hit.addEventListener('pointerleave', function () { tip.classList.remove('on'); });
    });

    // Speedup pills (green --keep)
    cfg.pills.forEach(function (pl) {
      var pt = cfg.hlse.find(function (x) { return x[0] === pl.pt; });
      if (!pt) return;
      var gx = sx(pt[1]) + pl.dx, gy = sy(pt[2]) + pl.dy;
      var g = el('g', { class: 'pop' }, svg);
      el('rect', { x: gx - 24, y: gy - 11, width: 48, height: 20, rx: 5, fill: 'var(--keep-1)', stroke: 'var(--keep-2)', 'stroke-width': 1.2 }, g);
      el('text', { x: gx, y: gy + 3, class: 't-pill' }, g, pl.txt);
      popEls.push(g);
    });
  });

  var timers = [];

  function run(instant) {
    timers.forEach(clearTimeout); timers = [];
    basePaths.forEach(function (p) { p.style.transition = 'none'; p.style.opacity = instant ? '1' : '0'; });
    hlsePaths.forEach(function (p) {
      var len = p.getTotalLength();
      p.style.transition = 'none';
      p.style.strokeDasharray = len;
      p.style.strokeDashoffset = instant ? '0' : String(len);
    });
    popEls.forEach(function (n) { n.classList.toggle('on', !!instant); });
    if (instant) return;

    timers.push(setTimeout(function () {
      basePaths.forEach(function (p) { p.style.transition = 'opacity 0.5s ease'; p.style.opacity = '1'; });
    }, 100));
    timers.push(setTimeout(function () {
      hlsePaths.forEach(function (p) {
        p.style.transition = 'stroke-dashoffset 0.95s cubic-bezier(.4,0,.2,1)';
        p.style.strokeDashoffset = '0';
      });
    }, 550));
    timers.push(setTimeout(function () {
      popEls.forEach(function (n) { n.classList.add('on'); });
    }, 1350));
  }

  replayBtn.addEventListener('click', function () { run(false); });

  var params = new URLSearchParams(location.search);
  var isStatic = params.get('static') === '1';
  var reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var played = false;

  if (isStatic) {
    replayBtn.hidden = true;
    run(true);
  } else if (reduced) {
    run(true);
  } else if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries, obs) {
      if (!played && entries.some(function (e) { return e.isIntersecting; })) {
        played = true; obs.disconnect(); run(false);
      }
    }, { threshold: 0.2 }).observe(document.body);
  } else {
    run(false);
  }

  if (window.parent !== window) {
    var say = function () {
      parent.postMessage({ type: 'live-figure', height: Math.ceil(document.body.getBoundingClientRect().height) }, '*');
    };
    say();
    new ResizeObserver(say).observe(document.body);
  }
})();
