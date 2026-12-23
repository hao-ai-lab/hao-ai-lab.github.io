(function () {
  'use strict';

  // Theme & static query parameters
  var params = new URLSearchParams(window.location.search);
  var qTheme = params.get('theme');
  if (qTheme === 'dark' || qTheme === 'light') {
    document.documentElement.setAttribute('data-theme', qTheme);
  }
  var isStatic = params.get('static') === '1' ||
    (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  // Iframe auto-sizing via ResizeObserver
  if (window.parent !== window) {
    var say = function () {
      parent.postMessage({ type: 'live-figure', height: Math.ceil(document.body.getBoundingClientRect().height) }, '*');
    };
    say();
    new ResizeObserver(say).observe(document.body);
  }

  // Exact 275-point rolling median curve (tok/s) from data.json
  var CURVE = [
    137.9, 138.0, 138.0, 137.6, 136.9, 136.7, 136.8, 137.3, 137.5, 136.9,
    136.7, 136.4, 135.7, 134.9, 134.9, 135.4, 135.9, 136.8, 137.3, 138.4,
    139.0, 139.2, 138.6, 137.8, 137.8, 137.6, 137.4, 137.7, 136.4, 135.3,
    132.8, 131.1, 130.8, 130.2, 128.4, 127.5, 127.1, 126.6, 126.3, 126.3,
    127.5, 128.1, 130.0, 136.2, 139.7, 146.5, 150.0, 151.2, 151.4, 151.8,
    152.4, 152.3, 152.4, 152.5, 152.5, 153.0, 154.3, 154.2, 152.8, 152.9,
    153.8, 155.1, 155.5, 155.7, 156.0, 157.0, 157.2, 157.3, 157.0, 157.2,
    157.4, 158.8, 159.1, 158.5, 157.4, 156.4, 156.5, 157.0, 157.0, 157.4,
    158.7, 159.4, 160.8, 161.3, 161.5, 161.6, 161.9, 162.6, 163.2, 163.3,
    163.4, 163.5, 163.5, 160.3, 158.4, 153.2, 150.3, 147.6, 147.6, 148.5,
    154.4, 155.2, 161.2, 162.4, 163.0, 162.6, 161.4, 160.1, 159.8, 160.8,
    161.5, 162.4, 164.0, 164.6, 166.3, 165.9, 165.8, 165.5, 164.8, 163.7,
    163.5, 163.1, 163.0, 162.7, 162.5, 162.7, 162.7, 162.9, 162.8, 162.5,
    161.8, 160.9, 160.7, 161.7, 163.0, 164.2, 164.5, 164.5, 163.7, 162.3,
    161.5, 160.5, 160.5, 161.4, 162.1, 164.3, 165.0, 165.8, 165.3, 164.2,
    164.4, 164.4, 163.8, 164.0, 164.3, 164.9, 164.7, 164.5, 164.0, 163.1,
    162.8, 162.3, 162.2, 162.5, 162.8, 163.1, 163.5, 163.3, 163.6, 164.1,
    164.1, 164.3, 164.4, 164.6, 164.4, 164.7, 165.5, 166.5, 166.6, 166.4,
    166.8, 166.5, 165.4, 163.4, 162.4, 162.6, 163.2, 163.2, 163.0, 163.4,
    164.5, 164.9, 164.9, 165.2, 164.9, 164.1, 164.0, 164.2, 164.4, 165.0,
    166.3, 167.6, 169.0, 169.0, 168.2, 167.4, 166.8, 166.2, 165.8, 165.5,
    165.8, 166.0, 166.3, 165.9, 165.5, 164.5, 163.3, 162.1, 160.9, 160.8,
    161.6, 162.7, 163.6, 164.6, 165.1, 165.2, 165.2, 165.8, 166.3, 166.8,
    167.2, 167.0, 166.8, 166.3, 165.9, 165.6, 165.4, 165.7, 165.8, 165.9,
    165.0, 163.7, 162.3, 161.3, 160.9, 160.7, 161.2, 161.8, 162.5, 162.5,
    162.4, 162.2, 162.5, 164.6, 166.2, 168.9, 170.0, 170.5, 170.2, 169.8,
    169.1, 168.5, 167.7, 167.4, 167.2, 166.8, 166.7, 166.3, 165.8, 165.7,
    165.0, 164.8, 164.6, 164.0, 164.7
  ];

  // Exact latency step progression [hour, ms]
  var LATENCY = [
    [0.0, 6.41],
    [0.54, 6.01],
    [0.66, 5.50],
    [0.68, 5.48],
    [1.25, 5.47],
    [1.80, 5.46],
    [2.23, 5.45],
    [2.31, 5.39],
    [2.38, 5.35],
    [2.46, 5.31],
    [2.69, 5.29],
    [4.16, 5.26]
  ];

  // Exact 13 refusal clusters [startHour, endHour] totaling 47 refused hot-updates
  var REFUSALS = [
    { a: 0.207, b: 0.207, count: 2 },
    { a: 0.510, b: 0.510, count: 2 },
    { a: 0.897, b: 1.186, count: 5 },
    { a: 2.800, b: 2.800, count: 3 },
    { a: 4.524, b: 4.524, count: 2 },
    { a: 5.586, b: 5.766, count: 5 },
    { a: 6.138, b: 6.717, count: 7 },
    { a: 7.903, b: 8.028, count: 4 },
    { a: 8.428, b: 8.662, count: 5 },
    { a: 9.228, b: 9.324, count: 3 },
    { a: 9.572, b: 9.572, count: 2 },
    { a: 9.766, b: 9.766, count: 2 },
    { a: 11.131, b: 11.283, count: 5 }
  ];

  var TOTAL_HOURS = 11.3;
  var TOTAL_CALLS = 2540;
  var BASE_LAT = 6.41;
  var BASE_LAT_EXACT = 6.414;
  var BASE_SPEED = 137.9;

  var STAGES = [
    {
      idx: 0,
      hour: 0.68,
      badge: 'Stage 1 / 3',
      title: 'Aux stream + split-K=4',
      desc: 'Offloads aux ops & splits K-dim GEMMs, cutting decode p50 to 5.48 ms (\u221214.6%).'
    },
    {
      idx: 1,
      hour: 4.16,
      badge: 'Stage 2 / 3',
      title: 'Blackwell PDL + fusion',
      desc: 'Overlaps kernel grids & fuses epilogues via PDL, reaching 5.26 ms (\u221218.0%).'
    },
    {
      idx: 2,
      hour: 9.55,
      badge: 'Stage 3 / 3',
      title: 'TMA L2 prefetch + evict_last',
      desc: '5.27 ms cold-band latency & 164.7 tok/s (+19.4%) at ~218K ctx.'
    }
  ];

  function latencyAtHour(h) {
    var val = BASE_LAT;
    for (var i = 0; i < LATENCY.length; i++) {
      if (h >= LATENCY[i][0]) val = LATENCY[i][1];
      else break;
    }
    return val;
  }

  function speedAtProgress(u) {
    var clamped = Math.max(0, Math.min(1, u));
    var fIdx = clamped * (CURVE.length - 1);
    var i0 = Math.floor(fIdx);
    var i1 = Math.min(CURVE.length - 1, i0 + 1);
    var frac = fIdx - i0;
    return CURVE[i0] * (1 - frac) + CURVE[i1] * frac;
  }

  function refusalsAtHour(h) {
    var sum = 0;
    for (var i = 0; i < REFUSALS.length; i++) {
      var r = REFUSALS[i];
      if (h >= r.b) sum += r.count;
      else if (h >= r.a && r.b > r.a) {
        sum += Math.max(1, Math.round(r.count * ((h - r.a) / (r.b - r.a))));
      }
    }
    return Math.min(47, sum);
  }

  function formatHoursHM(h) {
    var mins = Math.round(h * 60);
    var hh = Math.floor(mins / 60);
    var mm = mins % 60;
    return hh + 'h ' + (mm < 10 ? '0' + mm : mm) + 'm';
  }

  // SVG helper
  var SVG_NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  // Shared SVG geometry
  var W = 460;
  var H = 320;
  var PAD = { left: 54, right: 16, top: 24, bottom: 44 };
  var PW = W - PAD.left - PAD.right; // 390
  var PH = H - PAD.top - PAD.bottom; // 252

  // =========================================================================
  // PANEL (a): Self-Tuned BS=1 Decode Step Latency
  // =========================================================================
  var svgA = document.getElementById('svgLatency');
  var defsA = el('defs', null, svgA);

  var clipA = el('clipPath', { id: 'clipLatProgress' }, defsA);
  var clipRectA = el('rect', { x: PAD.left - 2, y: PAD.top - 4, width: PW + 4, height: PH + 8 }, clipA);

  // Arrowheads for Panel A
  var mkArrow = function (defs, id, color) {
    var m = el('marker', { id: id, viewBox: '0 0 8 8', refX: '6.5', refY: '4', markerWidth: '6', markerHeight: '6', orient: 'auto' }, defs);
    el('path', { d: 'M1 1.5 L6.8 4 L1 6.5 Z', fill: color }, m);
  };
  mkArrow(defsA, 'arrMutedA', 'var(--muted)');
  mkArrow(defsA, 'arrHlseA', 'var(--hlse)');

  var YA_MIN = 5.15;
  var YA_MAX = 6.85;
  function xA(h) { return PAD.left + (h / TOTAL_HOURS) * PW; }
  function yA(ms) { return PAD.top + ((YA_MAX - ms) / (YA_MAX - YA_MIN)) * PH; }

  // Grid & axes Panel A
  var gGridA = el('g', null, svgA);
  [5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6, 6.8].forEach(function (v) {
    var y = yA(v);
    el('line', { x1: PAD.left, y1: y, x2: W - PAD.right, y2: y, class: 'svg-grid' }, gGridA);
    var t = el('text', { x: PAD.left - 7, y: y + 3.5, 'text-anchor': 'end', class: 'svg-tick' }, gGridA);
    t.textContent = v.toFixed(1);
  });
  el('line', { x1: PAD.left, y1: PAD.top, x2: PAD.left, y2: PAD.top + PH, class: 'svg-axis' }, gGridA);
  el('line', { x1: PAD.left, y1: PAD.top + PH, x2: W - PAD.right, y2: PAD.top + PH, class: 'svg-axis' }, gGridA);

  [0, 2, 4, 6, 8, 10].forEach(function (h) {
    var x = xA(h);
    el('line', { x1: x, y1: PAD.top + PH, x2: x, y2: PAD.top + PH + 4, class: 'svg-axis' }, gGridA);
    var t = el('text', { x: x, y: PAD.top + PH + 16, 'text-anchor': 'middle', class: 'svg-tick' }, gGridA);
    t.textContent = String(h);
  });

  var yTitleA = el('text', {
    x: 15, y: PAD.top + PH / 2,
    transform: 'rotate(-90 15 ' + (PAD.top + PH / 2) + ')',
    'text-anchor': 'middle', class: 'svg-axis-title'
  }, gGridA);
  yTitleA.textContent = 'Decode step latency p50 (ms)';

  var xTitleA = el('text', { x: PAD.left + PW / 2, y: H - 8, 'text-anchor': 'middle', class: 'svg-axis-title' }, gGridA);
  xTitleA.textContent = 'Elapsed autonomous time (hours)';

  var hintA = el('text', { x: PAD.left + 6, y: PAD.top + PH - 6, class: 'svg-dir-hint' }, gGridA);
  hintA.textContent = '\u2193 better';

  // Rev 37 baseline (6.41 ms)
  var baseYA = yA(BASE_LAT);
  el('line', { x1: PAD.left, y1: baseYA, x2: W - PAD.right, y2: baseYA, class: 'svg-baseline' }, svgA);
  var baseLblA = el('text', { x: W - PAD.right - 2, y: baseYA - 6, 'text-anchor': 'end', class: 'svg-baseline-text' }, svgA);
  baseLblA.textContent = 'Rev 37 baseline (6.41 ms)';

  // Red x refusal markers at y = 6.68
  var gRefA = el('g', null, svgA);
  var refY = yA(6.68);
  var refMarksA = [];
  REFUSALS.forEach(function (r) {
    var pts = r.a === r.b ? [r.a] : (r.b - r.a > 0.25 ? [r.a, (r.a + r.b) / 2, r.b] : [r.a, r.b]);
    pts.forEach(function (hr) {
      var rx = xA(hr);
      var g = el('g', { opacity: '1' }, gRefA);
      el('line', { x1: rx - 2.8, y1: refY - 2.8, x2: rx + 2.8, y2: refY + 2.8, class: 'svg-refusal-x' }, g);
      el('line', { x1: rx + 2.8, y1: refY - 2.8, x2: rx - 2.8, y2: refY + 2.8, class: 'svg-refusal-x' }, g);
      refMarksA.push({ hour: hr, node: g });
    });
  });
  var refTitleA = el('text', { x: W - PAD.right - 2, y: yA(6.77), 'text-anchor': 'end', class: 'svg-refusal-title' }, gRefA);
  refTitleA.textContent = '47 refused hot-updates (0 crashes)';

  // Clipped data group for Panel A (exact real latency step curve)
  var gDataA = el('g', { 'clip-path': 'url(#clipLatProgress)' }, svgA);

  // Exact step curve path
  var stepCmds = ['M' + xA(0).toFixed(2) + ' ' + yA(BASE_LAT).toFixed(2)];
  var prevY = yA(BASE_LAT);
  for (var li = 1; li < LATENCY.length; li++) {
    var lx = xA(LATENCY[li][0]).toFixed(2);
    var ly = yA(LATENCY[li][1]).toFixed(2);
    stepCmds.push('L' + lx + ' ' + prevY.toFixed(2));
    stepCmds.push('L' + lx + ' ' + ly);
    prevY = yA(LATENCY[li][1]);
  }
  stepCmds.push('L' + xA(TOTAL_HOURS).toFixed(2) + ' ' + prevY.toFixed(2));
  el('path', { d: stepCmds.join(' '), class: 'svg-step-curve' }, gDataA);

  // Playhead A
  var playHaloA = el('circle', { cx: xA(TOTAL_HOURS), cy: yA(5.26), r: 6.5, class: 'svg-playhead-halo' }, svgA);
  var playDotA = el('circle', { cx: xA(TOTAL_HOURS), cy: yA(5.26), r: 3.6, class: 'svg-playhead-dot' }, svgA);

  // Panel A Callouts (faithful to image10.png, zero overlap)
  var calloutsA = [];
  function addCalloutA(cfg) {
    var g = el('g', { class: 'svg-callout-group', opacity: '1' }, svgA);
    el('line', {
      x1: cfg.ax1, y1: cfg.ay1, x2: cfg.ax2, y2: cfg.ay2,
      class: cfg.accent ? 'svg-arrow-line-accent' : 'svg-arrow-line',
      'marker-end': cfg.accent ? 'url(#arrHlseA)' : 'url(#arrMutedA)'
    }, g);
    el('rect', {
      x: cfg.bx, y: cfg.by, width: cfg.bw, height: cfg.bh,
      class: cfg.accent ? 'svg-callout-box-accent' : 'svg-callout-box'
    }, g);
    var t1 = el('text', {
      x: cfg.bx + 7, y: cfg.by + 14,
      class: cfg.accent ? 'svg-callout-title-accent' : 'svg-callout-title'
    }, g);
    t1.textContent = cfg.line1;
    var t2 = el('text', {
      x: cfg.bx + 7, y: cfg.by + 28,
      class: cfg.accent ? 'svg-callout-sub-accent' : 'svg-callout-sub'
    }, g);
    t2.textContent = cfg.line2;
    calloutsA.push({ hour: cfg.hour, stageIdx: cfg.stageIdx, node: g });
  }

  addCalloutA({
    hour: 0.68, stageIdx: 0, accent: false,
    bx: 102, by: 136, bw: 146, bh: 36,
    ax1: 146, ay1: 172, ax2: xA(0.68) + 3, ay2: yA(5.48) - 4,
    line1: 'Aux stream + split-K=4',
    line2: '5.48 ms (\u221214.6%)'
  });
  addCalloutA({
    hour: 4.16, stageIdx: 1, accent: true,
    bx: 186, by: 182, bw: 144, bh: 36,
    ax1: 230, ay1: 218, ax2: xA(4.16) + 2, ay2: yA(5.26) - 4,
    line1: 'Blackwell PDL + fusion',
    line2: '5.26 ms (\u221218.0%)'
  });
  addCalloutA({
    hour: 9.55, stageIdx: 2, accent: false,
    bx: 264, by: 102, bw: 174, bh: 36,
    ax1: 354, ay1: 138, ax2: xA(9.55), ay2: yA(5.27) - 5,
    line1: 'TMA L2 prefetch + evict_last',
    line2: '(cold band 5.27 ms)'
  });

  // Hover crosshair A
  var crossA = el('line', { x1: PAD.left, y1: PAD.top, x2: PAD.left, y2: PAD.top + PH, class: 'svg-crosshair', visibility: 'hidden' }, svgA);
  var hoverDotA = el('circle', { cx: PAD.left, cy: baseYA, r: 4, class: 'svg-hover-dot', visibility: 'hidden' }, svgA);
  var hitA = el('rect', { x: PAD.left, y: PAD.top, width: PW, height: PH, fill: 'transparent', style: 'cursor: crosshair' }, svgA);

  // =========================================================================
  // PANEL (b): DeepSeek-V4.1-Flash's Own Live Generation Speed
  // =========================================================================
  var svgB = document.getElementById('svgSpeed');
  var defsB = el('defs', null, svgB);

  var clipB = el('clipPath', { id: 'clipSpeedProgress' }, defsB);
  var clipRectB = el('rect', { x: PAD.left - 2, y: PAD.top - 4, width: PW + 4, height: PH + 8 }, clipB);

  var areaGradB = el('linearGradient', { id: 'speedAreaGradB', x1: '0', y1: '0', x2: '0', y2: '1' }, defsB);
  el('stop', { offset: '0%', 'stop-color': 'var(--hlse)', 'stop-opacity': '0.16' }, areaGradB);
  el('stop', { offset: '100%', 'stop-color': 'var(--hlse)', 'stop-opacity': '0.02' }, areaGradB);

  mkArrow(defsB, 'arrMutedB', 'var(--muted)');
  mkArrow(defsB, 'arrHlseB', 'var(--hlse)');

  var YB_MIN = 112;
  var YB_MAX = 204;
  function xB(callIdx) { return PAD.left + (callIdx / TOTAL_CALLS) * PW; }
  function xBu(u) { return PAD.left + u * PW; }
  function yB(tok) { return PAD.top + ((YB_MAX - tok) / (YB_MAX - YB_MIN)) * PH; }

  // Grid & axes Panel B
  var gGridB = el('g', null, svgB);
  [120, 140, 160, 180, 200].forEach(function (v) {
    var y = yB(v);
    el('line', { x1: PAD.left, y1: y, x2: W - PAD.right, y2: y, class: 'svg-grid' }, gGridB);
    var t = el('text', { x: PAD.left - 7, y: y + 3.5, 'text-anchor': 'end', class: 'svg-tick' }, gGridB);
    t.textContent = String(v);
  });
  el('line', { x1: PAD.left, y1: PAD.top, x2: PAD.left, y2: PAD.top + PH, class: 'svg-axis' }, gGridB);
  el('line', { x1: PAD.left, y1: PAD.top + PH, x2: W - PAD.right, y2: PAD.top + PH, class: 'svg-axis' }, gGridB);

  [0, 500, 1000, 1500, 2000, 2500].forEach(function (c) {
    var x = xB(c);
    el('line', { x1: x, y1: PAD.top + PH, x2: x, y2: PAD.top + PH + 4, class: 'svg-axis' }, gGridB);
    var t = el('text', { x: x, y: PAD.top + PH + 16, 'text-anchor': 'middle', class: 'svg-tick' }, gGridB);
    t.textContent = String(c);
  });

  var yTitleB = el('text', {
    x: 15, y: PAD.top + PH / 2,
    transform: 'rotate(-90 15 ' + (PAD.top + PH / 2) + ')',
    'text-anchor': 'middle', class: 'svg-axis-title'
  }, gGridB);
  yTitleB.textContent = 'Live generation speed (tok/s)';

  var xTitleB = el('text', { x: PAD.left + PW / 2, y: H - 8, 'text-anchor': 'middle', class: 'svg-axis-title' }, gGridB);
  xTitleB.textContent = 'Sequential self-inference call index';

  var hintB = el('text', { x: PAD.left + 6, y: yB(200) + 12, class: 'svg-dir-hint' }, gGridB);
  hintB.textContent = '\u2191 better';

  var noteB = el('text', { x: W - PAD.right - 4, y: PAD.top + PH - 6, 'text-anchor': 'end', class: 'svg-plot-note' }, gGridB);
  noteB.textContent = '50-call rolling median (2,540 self-inference calls)';

  // Baseline dashed line at 137.9 tok/s
  var baseYB = yB(BASE_SPEED);
  el('line', { x1: PAD.left, y1: baseYB, x2: W - PAD.right, y2: baseYB, class: 'svg-baseline' }, svgB);

  // Clipped data group for Panel B
  var gDataB = el('g', { 'clip-path': 'url(#clipSpeedProgress)' }, svgB);

  // Rolling median curve & subtle fill above baseline
  var spdCmds = [];
  for (var ci = 0; ci < CURVE.length; ci++) {
    var cu = ci / (CURVE.length - 1);
    spdCmds.push((ci === 0 ? 'M' : 'L') + xBu(cu).toFixed(2) + ' ' + yB(CURVE[ci]).toFixed(2));
  }
  var spdD = spdCmds.join(' ');
  var areaBD = spdD + ' L' + xBu(1).toFixed(2) + ' ' + baseYB.toFixed(2) + ' L' + xBu(0).toFixed(2) + ' ' + baseYB.toFixed(2) + ' Z';
  el('path', { d: areaBD, fill: 'url(#speedAreaGradB)' }, gDataB);
  el('path', { d: spdD, class: 'svg-speed-curve' }, gDataB);

  // Playhead B
  var playHaloB = el('circle', { cx: xBu(1), cy: yB(CURVE[CURVE.length - 1]), r: 6.5, class: 'svg-playhead-halo' }, svgB);
  var playDotB = el('circle', { cx: xBu(1), cy: yB(CURVE[CURVE.length - 1]), r: 3.6, class: 'svg-playhead-dot' }, svgB);

  // Panel B Callouts (faithful to image10.png)
  var calloutStartB = el('g', { class: 'svg-callout-group', opacity: '1' }, svgB);
  el('line', {
    x1: 108, y1: 130, x2: xB(35), y2: yB(137.9) - 4,
    class: 'svg-arrow-line', 'marker-end': 'url(#arrMutedB)'
  }, calloutStartB);
  el('rect', { x: 66, y: 94, width: 120, height: 36, class: 'svg-callout-box' }, calloutStartB);
  var bs1 = el('text', { x: 73, y: 108, class: 'svg-callout-title' }, calloutStartB);
  bs1.textContent = 'Start: 137.9 tok/s';
  var bs2 = el('text', { x: 73, y: 122, class: 'svg-callout-sub' }, calloutStartB);
  bs2.textContent = '(first 50 calls)';

  var calloutEndB = el('g', { class: 'svg-callout-group', opacity: '1' }, svgB);
  el('line', {
    x1: 374, y1: 78, x2: xB(2480), y2: yB(165.4) - 4,
    class: 'svg-arrow-line-accent', 'marker-end': 'url(#arrHlseB)'
  }, calloutEndB);
  el('rect', { x: 234, y: 40, width: 204, height: 38, class: 'svg-callout-box-accent' }, calloutEndB);
  var be1 = el('text', { x: 242, y: 55, class: 'svg-callout-title-accent' }, calloutEndB);
  be1.textContent = 'End: 164.7 tok/s (+19.4%)';
  var be2 = el('text', { x: 242, y: 70, class: 'svg-callout-sub-accent' }, calloutEndB);
  be2.textContent = 'even at ~218K prompt tokens';

  // Hover crosshair B
  var crossB = el('line', { x1: PAD.left, y1: PAD.top, x2: PAD.left, y2: PAD.top + PH, class: 'svg-crosshair', visibility: 'hidden' }, svgB);
  var hoverDotB = el('circle', { cx: PAD.left, cy: baseYB, r: 4, class: 'svg-hover-dot', visibility: 'hidden' }, svgB);
  var hitB = el('rect', { x: PAD.left, y: PAD.top, width: PW, height: PH, fill: 'transparent', style: 'cursor: crosshair' }, svgB);

  // =========================================================================
  // SYNCHRONIZED STATE, PLAYBACK & CONTROLS
  // =========================================================================
  var btnPrevStage = document.getElementById('btnPrevStage');
  var btnNextStage = document.getElementById('btnNextStage');
  var stageBadge = document.getElementById('stageBadge');
  var stageTitle = document.getElementById('stageTitle');
  var stageDesc = document.getElementById('stageDesc');
  var readoutLat = document.getElementById('readoutLat');
  var readoutSpd = document.getElementById('readoutSpd');
  var btnPlay = document.getElementById('btnPlay');
  var btnPlayText = document.getElementById('btnPlayText');
  var iconPlay = document.getElementById('iconPlay');
  var iconPause = document.getElementById('iconPause');
  var iconReplay = document.getElementById('iconReplay');
  var scrubTime = document.getElementById('scrubTime');
  var scrubSlider = document.getElementById('scrubSlider');
  var scrubCalls = document.getElementById('scrubCalls');
  var speedPills = Array.prototype.slice.call(document.querySelectorAll('.speed-pill'));
  var panelsGrid = document.getElementById('panelsGrid');
  var syncTooltip = document.getElementById('syncTooltip');

  var progress = isStatic ? 1 : 0;
  var playing = false;
  var speedMult = 1;
  var BASE_DURATION_MS = 6500;
  var lastTs = null;
  var rafId = null;
  var hasAutoPlayed = false;
  var currentStageIdx = 2;

  function stageIndexForHour(h) {
    if (h < 3.6) return 0;
    if (h < 8.8) return 1;
    return 2;
  }

  function render(u) {
    progress = Math.max(0, Math.min(1, u));
    var hour = progress * TOTAL_HOURS;
    var calls = Math.round(progress * TOTAL_CALLS);
    var lat = latencyAtHour(hour);
    var spd = speedAtProgress(progress);

    // Clip both panels synchronously
    var clipW = Math.max(1, progress * PW + 2);
    clipRectA.setAttribute('width', clipW.toFixed(2));
    clipRectB.setAttribute('width', clipW.toFixed(2));

    // Playheads
    var ax = xA(hour);
    var ay = yA(lat);
    playHaloA.setAttribute('cx', ax.toFixed(2));
    playHaloA.setAttribute('cy', ay.toFixed(2));
    playDotA.setAttribute('cx', ax.toFixed(2));
    playDotA.setAttribute('cy', ay.toFixed(2));

    var bx = xBu(progress);
    var by = yB(spd);
    playHaloB.setAttribute('cx', bx.toFixed(2));
    playHaloB.setAttribute('cy', by.toFixed(2));
    playDotB.setAttribute('cx', bx.toFixed(2));
    playDotB.setAttribute('cy', by.toFixed(2));

    // Reveal refusal marks up to current hour
    for (var i = 0; i < refMarksA.length; i++) {
      refMarksA[i].node.setAttribute('opacity', hour >= refMarksA[i].hour ? '1' : '0.14');
    }

    // Reveal & highlight callouts
    currentStageIdx = stageIndexForHour(hour);
    calloutsA.forEach(function (c) {
      var visible = hour >= c.hour - 0.04;
      c.node.setAttribute('opacity', visible ? '1' : '0.2');
      c.node.classList.toggle('is-highlight', c.stageIdx === currentStageIdx && visible);
    });
    calloutStartB.setAttribute('opacity', progress >= 0.01 ? '1' : '0.35');
    calloutEndB.setAttribute('opacity', progress >= 0.85 ? '1' : '0.2');
    calloutEndB.classList.toggle('is-highlight', progress >= 0.92);

    // Update stepper banner & live chips
    var st = STAGES[currentStageIdx];
    stageBadge.textContent = st.badge;
    stageTitle.textContent = st.title;
    stageDesc.textContent = st.desc;
    readoutLat.textContent = lat.toFixed(2) + ' ms';
    readoutSpd.textContent = spd.toFixed(1) + ' tok/s';

    // Update scrubber
    scrubTime.textContent = formatHoursHM(hour);
    scrubCalls.textContent = calls.toLocaleString() + ' calls';
    scrubSlider.value = String(Math.round(progress * 1000));
  }

  function updatePlayUI() {
    var atEnd = progress >= 0.999;
    iconPlay.style.display = (!playing && !atEnd) ? 'block' : 'none';
    iconPause.style.display = playing ? 'block' : 'none';
    iconReplay.style.display = (!playing && atEnd) ? 'block' : 'none';
    if (playing) {
      btnPlayText.textContent = 'Pause';
    } else {
      btnPlayText.textContent = atEnd ? 'Replay' : 'Play';
    }
  }

  function tick(ts) {
    if (!playing) return;
    if (lastTs === null) lastTs = ts;
    var dt = ts - lastTs;
    lastTs = ts;
    var next = progress + (dt / BASE_DURATION_MS) * speedMult;
    if (next >= 1) {
      render(1);
      playing = false;
      lastTs = null;
      updatePlayUI();
      return;
    }
    render(next);
    rafId = window.requestAnimationFrame(tick);
  }

  function startPlay() {
    if (progress >= 0.999) render(0);
    playing = true;
    lastTs = null;
    updatePlayUI();
    if (rafId) window.cancelAnimationFrame(rafId);
    rafId = window.requestAnimationFrame(tick);
  }

  function pausePlay() {
    playing = false;
    lastTs = null;
    if (rafId) window.cancelAnimationFrame(rafId);
    updatePlayUI();
  }

  function jumpStage(delta) {
    pausePlay();
    var targetIdx = (currentStageIdx + delta + STAGES.length) % STAGES.length;
    render(STAGES[targetIdx].hour / TOTAL_HOURS);
    updatePlayUI();
  }

  btnPlay.addEventListener('click', function () {
    if (playing) pausePlay();
    else startPlay();
  });

  btnPrevStage.addEventListener('click', function () { jumpStage(-1); });
  btnNextStage.addEventListener('click', function () { jumpStage(1); });

  scrubSlider.addEventListener('input', function () {
    pausePlay();
    render(Number(scrubSlider.value) / 1000);
    updatePlayUI();
  });

  speedPills.forEach(function (btn) {
    btn.addEventListener('click', function () {
      speedMult = Number(btn.getAttribute('data-speed')) || 1;
      speedPills.forEach(function (b) { b.classList.toggle('is-active', b === btn); });
    });
  });

  // Synchronized hover crosshair across BOTH panels
  function handleHover(sourceSvg, clientX, clientY) {
    var rect = sourceSvg.getBoundingClientRect();
    var svgX = ((clientX - rect.left) / rect.width) * W;
    var u = Math.max(0, Math.min(1, (svgX - PAD.left) / PW));
    var hour = u * TOTAL_HOURS;
    var calls = Math.round(u * TOTAL_CALLS);
    var lat = latencyAtHour(hour);
    var latPct = lat >= BASE_LAT ? 0 : ((lat - BASE_LAT_EXACT) / BASE_LAT_EXACT) * 100;
    var spd = speedAtProgress(u);
    var spdPct = ((spd - BASE_SPEED) / BASE_SPEED) * 100;
    var refs = refusalsAtHour(hour);

    // Position crosshairs & dots on BOTH panels simultaneously
    var ax = xA(hour);
    var ay = yA(lat);
    crossA.setAttribute('x1', ax.toFixed(2));
    crossA.setAttribute('x2', ax.toFixed(2));
    crossA.setAttribute('visibility', 'visible');
    hoverDotA.setAttribute('cx', ax.toFixed(2));
    hoverDotA.setAttribute('cy', ay.toFixed(2));
    hoverDotA.setAttribute('visibility', 'visible');

    var bx = xBu(u);
    var by = yB(spd);
    crossB.setAttribute('x1', bx.toFixed(2));
    crossB.setAttribute('x2', bx.toFixed(2));
    crossB.setAttribute('visibility', 'visible');
    hoverDotB.setAttribute('cx', bx.toFixed(2));
    hoverDotB.setAttribute('cy', by.toFixed(2));
    hoverDotB.setAttribute('visibility', 'visible');

    // Position floating tooltip inside panelsGrid
    syncTooltip.hidden = false;
    syncTooltip.innerHTML =
      '<div class="tt-head"><span>t = ' + formatHoursHM(hour) + '</span><span>Call ' + calls.toLocaleString() + '</span></div>' +
      '<div class="tt-row"><span class="tt-k">BS=1 decode p50</span><span class="tt-v tt-v-keep">' + lat.toFixed(2) + ' ms (' + latPct.toFixed(1) + '%)</span></div>' +
      '<div class="tt-row"><span class="tt-k">Live speed</span><span class="tt-v tt-v-hlse">' + spd.toFixed(1) + ' tok/s (' + (spdPct >= 0 ? '+' : '') + spdPct.toFixed(1) + '%)</span></div>' +
      '<div class="tt-row"><span class="tt-k">Refused edits</span><span class="tt-v tt-v-fault">' + refs + ' / 47 (0 crashes)</span></div>';

    var gridRect = panelsGrid.getBoundingClientRect();
    var relX = clientX - gridRect.left;
    var relY = clientY - gridRect.top;
    var ttW = syncTooltip.offsetWidth || 210;
    var leftPos = relX + 16;
    if (leftPos + ttW > gridRect.width - 8) {
      leftPos = relX - ttW - 16;
    }
    syncTooltip.style.left = Math.max(8, leftPos) + 'px';
    syncTooltip.style.top = Math.max(36, Math.min(gridRect.height - 110, relY - 30)) + 'px';
  }

  function clearHover() {
    crossA.setAttribute('visibility', 'hidden');
    hoverDotA.setAttribute('visibility', 'hidden');
    crossB.setAttribute('visibility', 'hidden');
    hoverDotB.setAttribute('visibility', 'hidden');
    syncTooltip.hidden = true;
  }

  function bindPanelPointer(hitEl, sourceSvg) {
    hitEl.addEventListener('pointermove', function (ev) {
      handleHover(sourceSvg, ev.clientX, ev.clientY);
    });
    hitEl.addEventListener('pointerleave', clearHover);
    hitEl.addEventListener('click', function (ev) {
      pausePlay();
      var rect = sourceSvg.getBoundingClientRect();
      var svgX = ((ev.clientX - rect.left) / rect.width) * W;
      var u = Math.max(0, Math.min(1, (svgX - PAD.left) / PW));
      render(u);
      updatePlayUI();
    });
  }

  bindPanelPointer(hitA, svgA);
  bindPanelPointer(hitB, svgB);

  // Initial render & IntersectionObserver single auto-play
  if (isStatic) {
    render(1);
    updatePlayUI();
  } else {
    render(0);
    updatePlayUI();
    if ('IntersectionObserver' in window) {
      var obs = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting && !hasAutoPlayed) {
            hasAutoPlayed = true;
            obs.disconnect();
            startPlay();
          }
        });
      }, { threshold: 0.25 });
      obs.observe(document.getElementById('rsiRoot'));
    } else {
      hasAutoPlayed = true;
      startPlay();
    }
  }
})();
