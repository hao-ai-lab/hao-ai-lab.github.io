(function () {
  'use strict';

  var DATA = window.HLSE_LIVE_TUNING_DATA;
  if (!DATA) return;

  var SVG_NS = 'http://www.w3.org/2000/svg';
  var viewParam = new URLSearchParams(location.search).get('view');
  var isStatic = document.documentElement.getAttribute('data-static') === '1' ||
    (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  // Chart geometry inside 960x328 viewBox
  var X0 = 58;
  var X1 = 924;
  var W = X1 - X0;
  var Y_STAGE = 6;
  var H_STAGE = 20;
  var Y_MARK = 41;
  var Y0 = 56;
  var Y1 = 286;
  var H = Y1 - Y0;
  var DUR = DATA.duration_s;
  var MAX_Y = DATA.max_tps;

  // Base playback duration at 1x: 18 seconds for full 22.5-min trace
  var BASE_RATE = DUR / 18;

  // State
  var state = {
    tab: 'updates',
    t: isStatic ? DUR : 0,
    playing: false,
    hasAutoPlayed: isStatic,
    speed: 1,
    selectedId: isStatic ? 24 : 1,
    manualSelect: false,
    rafId: null,
    lastTs: 0,
    selectedWorkload: 'w1',
    barsAnimated: isStatic
  };

  // DOM refs
  var els = {
    tabs: document.querySelectorAll('.lt-tab'),
    panelUpdates: document.getElementById('panel-updates'),
    panelAuto: document.getElementById('panel-auto'),
    kpiTps: document.getElementById('kpi-tps'),
    groups: document.getElementById('gpu-groups'),
    kpiLayout: document.getElementById('kpi-layout'),
    chartWrap: document.getElementById('chart-wrap'),
    chartSvg: document.getElementById('chart-svg'),
    revealRect: document.getElementById('lt-reveal-rect'),
    gStages: document.getElementById('g-stages'),
    gGrid: document.getElementById('g-grid'),
    gPdBands: document.getElementById('g-pd-bands'),
    gGhost: document.getElementById('g-ghost-curve'),
    gActive: document.getElementById('g-active-curve'),
    gSelectedGuide: document.getElementById('g-selected-guide'),
    gMarkers: document.getElementById('g-markers'),
    gPlayhead: document.getElementById('g-playhead'),
    gHover: document.getElementById('g-hover'),
    hitRect: document.getElementById('chart-hit'),
    tooltip: document.getElementById('chart-tooltip'),
    btnPrev: document.getElementById('btn-prev'),
    btnNext: document.getElementById('btn-next'),
    stepBadge: document.getElementById('step-badge'),
    stepLabel: document.getElementById('step-label'),
    stepMetrics: document.getElementById('step-metrics'),
    stepNote: document.getElementById('step-note'),
    btnPlay: document.getElementById('btn-play'),
    playIcon: document.getElementById('play-icon'),
    playLabel: document.getElementById('play-label'),
    scrub: document.getElementById('time-scrub'),
    timeReadout: document.getElementById('time-readout'),
    speedBtns: document.querySelectorAll('.lt-speed-btn'),
    workloadGrid: document.getElementById('workload-grid'),
    workloadDetail: document.getElementById('workload-detail')
  };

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

  function xOf(t) {
    return X0 + (Math.max(0, Math.min(DUR, t)) / DUR) * W;
  }

  function yOf(tps) {
    return Y1 - (Math.max(0, Math.min(MAX_Y, tps)) / MAX_Y) * H;
  }

  function fmtTime(sec) {
    var s = Math.max(0, Math.round(sec));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return (m < 10 ? '0' : '') + m + ':' + (r < 10 ? '0' : '') + r;
  }

  function fmtInt(n) {
    return Math.round(n).toLocaleString('en-US');
  }

  // Binary search nearest point in DATA.series
  function sampleAt(t) {
    var pts = DATA.series;
    var lo = 0;
    var hi = pts.length - 1;
    if (t <= pts[0][0]) return pts[0];
    if (t >= pts[hi][0]) return pts[hi];
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      if (pts[mid][0] < t) lo = mid + 1;
      else hi = mid - 1;
    }
    var a = pts[Math.max(0, lo - 1)];
    var b = pts[Math.min(pts.length - 1, lo)];
    var span = b[0] - a[0];
    if (span <= 0) return a;
    var frac = (t - a[0]) / span;
    return [
      t,
      a[1] + (b[1] - a[1]) * frac,
      Math.abs(t - a[0]) <= Math.abs(b[0] - t) ? a[2] : b[2]
    ];
  }

  function updateAtTime(t) {
    var list = DATA.updates;
    var latest = null;
    for (var i = 0; i < list.length; i++) {
      if (t >= list[i].start_s) latest = list[i];
      else break;
    }
    return latest;
  }

  function layoutAtTime(t) {
    var list = DATA.updates;
    var active = { layout: 'TP8', split: false };
    for (var i = 0; i < list.length; i++) {
      if (t >= list[i].end_s) {
        active = list[i];
      } else {
        break;
      }
    }
    return active;
  }

  function nearestUpdate(t) {
    var list = DATA.updates;
    var best = list[0];
    var bestDist = Infinity;
    for (var i = 0; i < list.length; i++) {
      var u = list[i];
      var d = t < u.start_s ? (u.start_s - t) : (t > u.end_s ? (t - u.end_s) : 0);
      if (d < bestDist) {
        bestDist = d;
        best = u;
      }
    }
    return best;
  }

  function getUpdateById(id) {
    for (var i = 0; i < DATA.updates.length; i++) {
      if (DATA.updates[i].id === id) return DATA.updates[i];
    }
    return DATA.updates[0];
  }

  // Build static SVG layers for Tab 1
  var markerEls = [];
  var selectedSpanEl = null;
  var selectedGuideEl = null;
  var playheadLineEl = null;
  var playheadHaloEl = null;
  var playheadDotEl = null;
  var hoverLineEl = null;
  var hoverDotEl = null;

  function buildChart() {
    // 1. Topology stage strip
    DATA.stages.forEach(function (st, idx) {
      var sx0 = xOf(st.start);
      var sx1 = xOf(st.end);
      var sw = Math.max(2, sx1 - sx0 - 2);
      if (sw >= 42) {
        el('rect', {
          x: (sx0 + 1).toFixed(1),
          y: Y_STAGE,
          width: sw.toFixed(1),
          height: H_STAGE,
          class: 'lt-stage-rect ' + (idx % 2 === 0 ? 'lt-stage-even' : 'lt-stage-odd')
        }, els.gStages);

        var txt = el('text', {
          x: (sx0 + 1 + sw / 2).toFixed(1),
          y: Y_STAGE + 13.5,
          class: 'lt-stage-text'
        }, els.gStages);
        txt.textContent = st.label;
      } else {
        // Narrow final 1x8 return stage: clean divider tick + inline label (no empty pill box)
        el('line', {
          x1: (sx0 + 1).toFixed(1),
          y1: Y_STAGE + 2,
          x2: (sx0 + 1).toFixed(1),
          y2: Y_STAGE + H_STAGE - 2,
          class: 'lt-stage-tick'
        }, els.gStages);
        var txtR = el('text', {
          x: (sx0 + 6).toFixed(1),
          y: Y_STAGE + 13.5,
          class: 'lt-stage-text',
          style: 'text-anchor:start;'
        }, els.gStages);
        txtR.textContent = st.short;
      }
    });

    // 2. Y gridlines & labels
    var yTicks = [0, 5000, 10000, 15000, 20000, 24000];
    yTicks.forEach(function (v) {
      var y = yOf(v);
      el('line', {
        x1: X0,
        y1: y.toFixed(1),
        x2: X1,
        y2: y.toFixed(1),
        class: v === 0 ? 'lt-axis-line' : 'lt-grid-line'
      }, els.gGrid);

      var lbl = el('text', {
        x: X0 - 8,
        y: (y + 3.5).toFixed(1),
        class: 'lt-axis-text',
        'text-anchor': 'end'
      }, els.gGrid);
      lbl.textContent = v === 0 ? '0' : (v / 1000) + 'k';
    });

    // Y axis title
    var yTitle = el('text', {
      x: 16,
      y: (Y0 + H / 2).toFixed(1),
      class: 'lt-axis-title',
      transform: 'rotate(-90 16 ' + (Y0 + H / 2).toFixed(1) + ')'
    }, els.gGrid);
    yTitle.textContent = 'Decode tok/s';

    // X ticks (every 3 min + 22.5m)
    var xMins = [0, 3, 6, 9, 12, 15, 18, 21];
    xMins.forEach(function (m) {
      var x = xOf(m * 60);
      el('line', {
        x1: x.toFixed(1),
        y1: Y1,
        x2: x.toFixed(1),
        y2: Y1 + 5,
        class: 'lt-axis-line'
      }, els.gGrid);
      var lbl = el('text', {
        x: x.toFixed(1),
        y: Y1 + 17,
        class: 'lt-axis-text',
        'text-anchor': 'middle'
      }, els.gGrid);
      lbl.textContent = m + 'm';
    });

    var xEnd = xOf(DUR);
    el('line', { x1: xEnd.toFixed(1), y1: Y1, x2: xEnd.toFixed(1), y2: Y1 + 5, class: 'lt-axis-line' }, els.gGrid);
    var lblEnd = el('text', { x: xEnd.toFixed(1), y: Y1 + 17, class: 'lt-axis-text', 'text-anchor': 'middle' }, els.gGrid);
    lblEnd.textContent = '22.5m';

    var xTitle = el('text', { x: (X0 + W / 2).toFixed(1), y: 322, class: 'lt-axis-title' }, els.gGrid);
    xTitle.textContent = 'Elapsed time since load onset';

    // 3. PD split-stage vertical bands
    DATA.pd_bands.forEach(function (b) {
      var bx0 = xOf(b.start);
      var bx1 = xOf(b.end);
      var bw = Math.max(2, bx1 - bx0);
      el('rect', {
        x: bx0.toFixed(1),
        y: Y0,
        width: bw.toFixed(1),
        height: H,
        class: 'lt-pd-band'
      }, els.gPdBands);
      el('line', {
        x1: bx0.toFixed(1),
        y1: Y0,
        x2: bx1.toFixed(1),
        y2: Y0,
        class: 'lt-pd-cap'
      }, els.gPdBands);
      if (bw >= 14) {
        var tag = el('text', {
          x: (bx0 + bw / 2).toFixed(1),
          y: Y0 + 12,
          class: 'lt-pd-tag'
        }, els.gPdBands);
        tag.textContent = b.label;
      }
    });

    // 4. Build throughput path & area
    var pts = DATA.series;
    var dLine = [];
    for (var i = 0; i < pts.length; i++) {
      var px = xOf(pts[i][0]).toFixed(1);
      var py = yOf(pts[i][1]).toFixed(1);
      dLine.push((i === 0 ? 'M' : 'L') + px + ',' + py);
    }
    var lineStr = dLine.join(' ');
    var areaStr = lineStr + ' L' + xOf(pts[pts.length - 1][0]).toFixed(1) + ',' + Y1 + ' L' + xOf(pts[0][0]).toFixed(1) + ',' + Y1 + ' Z';

    el('path', { d: lineStr, class: 'lt-ghost-path' }, els.gGhost);
    el('path', { d: areaStr, class: 'lt-curve-area' }, els.gActive);
    el('path', { d: lineStr, class: 'lt-curve-path' }, els.gActive);

    // 5. Selected update guide
    selectedSpanEl = el('rect', { x: 0, y: Y0, width: 0, height: H, class: 'lt-selected-span' }, els.gSelectedGuide);
    selectedGuideEl = el('line', { x1: 0, y1: Y_MARK + 6, x2: 0, y2: Y1, class: 'lt-selected-guide' }, els.gSelectedGuide);

    // 6. 24 clickable diamond markers
    DATA.updates.forEach(function (u) {
      var mx = xOf(u.end_s);
      var g = el('g', {
        class: 'lt-marker is-pending',
        tabindex: '0',
        role: 'button',
        'aria-label': 'Update ' + u.id + ': ' + u.label + ' (' + u.elapsed_s + ' s)'
      }, els.gMarkers);

      var halo = el('polygon', {
        points: diamondPts(mx, Y_MARK, 8.5),
        class: 'lt-marker-halo is-hidden'
      }, g);

      var shape = el('polygon', {
        points: diamondPts(mx, Y_MARK, 4.8),
        class: 'lt-marker-shape'
      }, g);

      el('circle', {
        cx: mx.toFixed(1),
        cy: Y_MARK,
        r: 9,
        class: 'lt-marker-hit'
      }, g);

      g.addEventListener('click', function (ev) {
        ev.stopPropagation();
        selectUpdate(u.id, true);
      });
      g.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          selectUpdate(u.id, true);
        }
      });

      markerEls.push({ u: u, g: g, shape: shape, halo: halo, x: mx });
    });

    // 7. Playhead
    playheadLineEl = el('line', { x1: X0, y1: Y0, x2: X0, y2: Y1, class: 'lt-playhead-line' }, els.gPlayhead);
    playheadHaloEl = el('circle', { cx: X0, cy: Y1, r: 7.5, class: 'lt-playhead-halo' }, els.gPlayhead);
    playheadDotEl = el('circle', { cx: X0, cy: Y1, r: 4, class: 'lt-playhead-dot' }, els.gPlayhead);

    // 8. Hover crosshair
    hoverLineEl = el('line', { x1: X0, y1: Y0, x2: X0, y2: Y1, class: 'lt-hover-line' }, els.gHover);
    hoverDotEl = el('circle', { cx: X0, cy: Y1, r: 4, class: 'lt-hover-dot' }, els.gHover);

    // Hit rect bounds
    els.hitRect.setAttribute('x', String(X0));
    els.hitRect.setAttribute('width', String(W));
  }

  function diamondPts(cx, cy, r) {
    return (
      cx.toFixed(1) + ',' + (cy - r).toFixed(1) + ' ' +
      (cx + r).toFixed(1) + ',' + cy.toFixed(1) + ' ' +
      cx.toFixed(1) + ',' + (cy + r).toFixed(1) + ' ' +
      (cx - r).toFixed(1) + ',' + cy.toFixed(1)
    );
  }

  function renderTimeline() {
    var t = state.t;
    var pt = sampleAt(t);
    var curX = xOf(t);
    var curY = yOf(pt[1]);

    // Clip active curve to playhead
    els.revealRect.setAttribute('x', String(X0));
    els.revealRect.setAttribute('width', Math.max(0, curX - X0).toFixed(1));

    // Playhead indicator
    playheadLineEl.setAttribute('x1', curX.toFixed(1));
    playheadLineEl.setAttribute('x2', curX.toFixed(1));
    playheadHaloEl.setAttribute('cx', curX.toFixed(1));
    playheadHaloEl.setAttribute('cy', curY.toFixed(1));
    playheadDotEl.setAttribute('cx', curX.toFixed(1));
    playheadDotEl.setAttribute('cy', curY.toFixed(1));

    // KPI readout
    els.kpiTps.textContent = fmtInt(pt[1]);
    var lay = layoutAtTime(t);
    els.kpiLayout.textContent = lay.layout;
    els.kpiLayout.classList.toggle('is-split', Boolean(lay.split));
    drawGroups(lay.layout);

    // Scrub slider & time readout
    els.scrub.value = t.toFixed(1);
    els.timeReadout.textContent = fmtTime(t) + ' / ' + fmtTime(DUR);

    // Track active update automatically during playback unless manually pinned
    if (!state.manualSelect) {
      var uNow = updateAtTime(t);
      state.selectedId = uNow ? uNow.id : 1;
    }

    var sel = getUpdateById(state.selectedId);

    // Update marker states
    for (var i = 0; i < markerEls.length; i++) {
      var m = markerEls[i];
      var isSel = m.u.id === sel.id;
      var isDone = t >= m.u.end_s - 0.05;
      m.g.classList.toggle('is-active', isSel);
      m.g.classList.toggle('is-done', !isSel && isDone);
      m.g.classList.toggle('is-pending', !isSel && !isDone);
      m.halo.classList.toggle('is-hidden', !isSel);
      m.shape.setAttribute('points', diamondPts(m.x, Y_MARK, isSel ? 6.2 : 4.6));
    }

    // Selected update guide line & transition span
    var sx0 = xOf(sel.start_s);
    var sx1 = xOf(sel.end_s);
    selectedSpanEl.setAttribute('x', sx0.toFixed(1));
    selectedSpanEl.setAttribute('width', Math.max(1.5, sx1 - sx0).toFixed(1));
    selectedGuideEl.setAttribute('x1', sx1.toFixed(1));
    selectedGuideEl.setAttribute('x2', sx1.toFixed(1));

    // Step-through banner
    els.stepBadge.textContent = 'Update ' + sel.id + ' / ' + DATA.updates.length;
    els.stepLabel.textContent = sel.label;
    els.stepMetrics.textContent =
      sel.elapsed_s.toFixed(2) + ' s · P99 gap ' + sel.p99_ms.toFixed(1) + ' ms · Max ' + sel.max_ms.toFixed(1) + ' ms · 0 errors';
    els.stepNote.textContent = sel.note + ' (min ' + fmtInt(sel.min_tok_s) + ' tok/s during update + 5 s)';
    els.btnPrev.disabled = sel.id <= 1;
    els.btnNext.disabled = sel.id >= DATA.updates.length;

    // Play button state
    if (state.playing) {
      els.playIcon.textContent = '❚❚';
      els.playLabel.textContent = 'Pause';
      els.btnPlay.setAttribute('aria-label', 'Pause timeline');
    } else if (t >= DUR - 0.5) {
      els.playIcon.textContent = '↻';
      els.playLabel.textContent = 'Replay';
      els.btnPlay.setAttribute('aria-label', 'Replay timeline');
    } else {
      els.playIcon.textContent = '▶';
      els.playLabel.textContent = 'Play';
      els.btnPlay.setAttribute('aria-label', 'Play timeline');
    }
  }

  // Eight GPUs, grouped the way the engine runs them right now; P groups prefill, D groups decode.
  var groupsShown = '';
  function drawGroups(layout) {
    if (layout === groupsShown) return;
    groupsShown = layout;
    var m = /^(\d+)×/.exec(layout), n = /^DP8/.test(layout) ? 8 : m ? +m[1] : 1, pd = /(\d+)P (\d+)D/.exec(layout), html = '';
    for (var g = 0; g < n; g++) {
      var role = pd ? (g < +pd[1] ? 'p' : 'd') : '';
      html += '<span class="lt-group ' + role + '"' + (role ? ' title="' + (role === 'p' ? 'Prefill' : 'Decode') + '"' : '') + '>' + new Array(8 / n + 1).join('<i></i>') + '</span>';
    }
    els.groups.innerHTML = html;
    els.groups.setAttribute('aria-label', '8 GPUs in ' + n + (n > 1 ? ' groups' : ' group'));
  }

  function selectUpdate(id, jumpPlayhead) {
    var clamped = Math.max(1, Math.min(DATA.updates.length, id));
    state.selectedId = clamped;
    state.manualSelect = true;
    if (jumpPlayhead) {
      stopPlayback();
      var u = getUpdateById(clamped);
      state.t = u.end_s;
    }
    renderTimeline();
  }

  // Playback is in ../play.js: 18 s for the whole run.
  var RUN = 18, player = null;
  function startPlayback() {
    if (state.t >= DUR - 0.5) state.t = 0;
    state.manualSelect = false;
    player.seek(state.t / DUR * RUN);
    player.play();
  }
  function stopPlayback() { if (player) player.pause(); }
  function playRun() {
    steady(document.getElementById('lt-root'), function (see) {
      var was = state.t;
      for (var x = 0; x <= DUR; x += 4) { state.t = x; renderTimeline(); see(); }
      state.t = was; renderTimeline();
    });
    player = playFigure({
      el: els.chartWrap, length: RUN + .1,
      draw: function (t) { state.t = Math.min(DUR, t / RUN * DUR); renderTimeline(); },
      on: function (go) { state.playing = go; renderTimeline(); }
    });
  }

  // Hover crosshair & tooltip
  function onChartMove(ev) {
    var rect = els.chartSvg.getBoundingClientRect();
    if (!rect.width) return;
    var svgX = ((ev.clientX - rect.left) / rect.width) * 960;
    var frac = Math.max(0, Math.min(1, (svgX - X0) / W));
    var t = frac * DUR;
    var pt = sampleAt(t);
    var hx = xOf(t);
    var hy = yOf(pt[1]);

    hoverLineEl.setAttribute('x1', hx.toFixed(1));
    hoverLineEl.setAttribute('x2', hx.toFixed(1));
    hoverDotEl.setAttribute('cx', hx.toFixed(1));
    hoverDotEl.setAttribute('cy', hy.toFixed(1));
    els.gHover.classList.remove('is-hidden');

    var lay = layoutAtTime(t);
    var nu = nearestUpdate(t);
    els.tooltip.innerHTML =
      '<div class="lt-tt-top">' +
        '<span class="lt-tt-time">' + fmtTime(t) + '</span>' +
        '<span class="lt-tt-tps">' + fmtInt(pt[1]) + ' tok/s</span>' +
      '</div>' +
      '<div class="lt-tt-sub">Layout: ' + lay.layout + ' · Raw bin: ' + fmtInt(pt[2]) + ' tok/s</div>' +
      '<div class="lt-tt-upd"><strong>#' + nu.id + ' ' + nu.label + '</strong><br>' +
        nu.elapsed_s.toFixed(2) + ' s · P99 ' + nu.p99_ms.toFixed(1) + ' ms · Max ' + nu.max_ms.toFixed(1) + ' ms' +
      '</div>';
    els.tooltip.classList.remove('is-hidden');

    var wrapRect = els.chartWrap.getBoundingClientRect();
    var ttW = els.tooltip.offsetWidth || 220;
    var left = ev.clientX - wrapRect.left + 14;
    if (left + ttW > wrapRect.width - 8) {
      left = ev.clientX - wrapRect.left - ttW - 14;
    }
    var top = Math.max(8, Math.min(wrapRect.height - 96, ev.clientY - wrapRect.top - 24));
    els.tooltip.style.left = Math.max(8, left) + 'px';
    els.tooltip.style.top = top + 'px';
  }

  function onChartLeave() {
    els.gHover.classList.add('is-hidden');
    els.tooltip.classList.add('is-hidden');
  }

  function onChartClick(ev) {
    var rect = els.chartSvg.getBoundingClientRect();
    if (!rect.width) return;
    var svgX = ((ev.clientX - rect.left) / rect.width) * 960;
    var frac = Math.max(0, Math.min(1, (svgX - X0) / W));
    stopPlayback();
    state.manualSelect = false;
    state.t = frac * DUR;
    renderTimeline();
  }

  // =========================================================
  // TAB 2: Autonomous Live Tuning (W1 / W2 / W3)
  // =========================================================
  function fmtMetricVal(val, unit) {
    if (unit === 's') return val.toFixed(2) + ' s';
    if (unit === '%') return val.toFixed(2) + '%';
    if (unit === 'req/s') return val.toFixed(2) + ' r/s';
    return val.toFixed(2);
  }

  function buildWorkloads() {
    els.workloadGrid.innerHTML = '';
    DATA.workloads.forEach(function (w) {
      var maxVal = Math.max(w.rev0, w.control, w.hlse);
      var pRev = Math.max(3, (w.rev0 / maxVal) * 100);
      var pCtrl = Math.max(3, (w.control / maxVal) * 100);
      var pHlse = Math.max(3, (w.hlse / maxVal) * 100);

      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'lt-wcard' + (w.id === state.selectedWorkload ? ' is-selected' : '');
      btn.setAttribute('data-wid', w.id);
      btn.setAttribute('aria-pressed', w.id === state.selectedWorkload ? 'true' : 'false');

      var dirLabel = w.direction === 'lower' ? '↓ lower is better' : '↑ higher is better';

      btn.innerHTML =
        '<div class="lt-wcard-top">' +
          '<span class="lt-wcard-id"><span class="lt-wcode">' + w.code + '</span><span>' + w.name + '</span></span>' +
          '<span class="lt-wdir">' + dirLabel + '</span>' +
        '</div>' +
        '<div class="lt-wdelta-row">' +
          '<span class="lt-wdelta-big">' + w.delta + '</span>' +
          '<span class="lt-wdelta-sub">' + w.subdelta + '</span>' +
        '</div>' +
        '<div class="lt-bars">' +
          '<div class="lt-bar-row">' +
            '<span class="lt-bar-name">Rev 0</span>' +
            '<div class="lt-bar-track"><div class="lt-bar-fill is-rev0" data-target="' + pRev.toFixed(1) + '"></div></div>' +
            '<span class="lt-bar-val">' + fmtMetricVal(w.rev0, w.unit) + '</span>' +
          '</div>' +
          '<div class="lt-bar-row">' +
            '<span class="lt-bar-name">Control</span>' +
            '<div class="lt-bar-track"><div class="lt-bar-fill is-ctrl" data-target="' + pCtrl.toFixed(1) + '"></div></div>' +
            '<span class="lt-bar-val">' + fmtMetricVal(w.control, w.unit) + '</span>' +
          '</div>' +
          '<div class="lt-bar-row">' +
            '<span class="lt-bar-name is-hlse">HLSE</span>' +
            '<div class="lt-bar-track"><div class="lt-bar-fill is-hlse" data-target="' + pHlse.toFixed(1) + '"></div></div>' +
            '<span class="lt-bar-val is-hlse">' + fmtMetricVal(w.hlse, w.unit) + '</span>' +
          '</div>' +
        '</div>' +
        '<div class="lt-wcard-foot">' +
          '<div>' + w.headline + '</div>' +
          '<span class="lt-wcard-cta">Inspect ' + w.updates.length + ' live updates →</span>' +
        '</div>';

      btn.addEventListener('click', function () {
        state.selectedWorkload = w.id;
        renderWorkloadSelection();
      });

      els.workloadGrid.appendChild(btn);
    });

    if (state.barsAnimated) {
      applyBarWidths(true);
    }
    renderWorkloadSelection();
  }

  function applyBarWidths(immediate) {
    var fills = els.workloadGrid.querySelectorAll('.lt-bar-fill');
    if (immediate) {
      fills.forEach(function (f) {
        f.style.width = f.getAttribute('data-target') + '%';
      });
      state.barsAnimated = true;
      return;
    }
    fills.forEach(function (f) { f.style.width = '0%'; });
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        fills.forEach(function (f) {
          f.style.width = f.getAttribute('data-target') + '%';
        });
        state.barsAnimated = true;
      });
    });
  }

  function renderWorkloadSelection() {
    var cards = els.workloadGrid.querySelectorAll('.lt-wcard');
    cards.forEach(function (c) {
      var sel = c.getAttribute('data-wid') === state.selectedWorkload;
      c.classList.toggle('is-selected', sel);
      c.setAttribute('aria-pressed', sel ? 'true' : 'false');
    });

    var w = DATA.workloads[0];
    for (var i = 0; i < DATA.workloads.length; i++) {
      if (DATA.workloads[i].id === state.selectedWorkload) {
        w = DATA.workloads[i];
        break;
      }
    }

    var stepsHtml = w.updates.map(function (u) {
      return (
        '<div class="lt-seq-step">' +
          '<div class="lt-seq-step-top">' +
            '<span class="lt-seq-num">' + u.step + '</span>' +
            '<span class="lt-seq-step-title">' + u.title + '</span>' +
          '</div>' +
          '<div class="lt-seq-step-desc">' + u.detail + '</div>' +
        '</div>'
      );
    }).join('');

    els.workloadDetail.innerHTML =
      '<div class="lt-seq-head">' +
        '<span class="lt-seq-title">' + w.code + ' · ' + w.name + ' — Live-Update Sequence (' + w.updates.length + ' updates)</span>' +
        '<span class="lt-seq-meta">' + w.metric + ': ' + fmtMetricVal(w.rev0, w.unit) + ' → ' + fmtMetricVal(w.hlse, w.unit) + ' (' + w.delta + ')</span>' +
      '</div>' +
      '<div class="lt-seq-steps">' + stepsHtml + '</div>';
  }

  // Tab switching
  function switchTab(tabName) {
    state.tab = tabName;
    els.tabs.forEach(function (btn) {
      var active = btn.getAttribute('data-tab') === tabName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    var isUpdates = tabName === 'updates';
    els.panelUpdates.hidden = !isUpdates;
    els.panelUpdates.classList.toggle('is-active', isUpdates);
    els.panelAuto.hidden = isUpdates;
    els.panelAuto.classList.toggle('is-active', !isUpdates);

    if (!isUpdates) {
      stopPlayback();
      if (!state.barsAnimated) {
        applyBarWidths(isStatic);
      }
    }
  }

  // Wire controls
  function bindEvents() {
    els.tabs.forEach(function (btn) {
      btn.addEventListener('click', function () {
        switchTab(btn.getAttribute('data-tab'));
      });
    });

    els.btnPlay.addEventListener('click', function () {
      if (state.playing) stopPlayback();
      else startPlayback();
    });

    els.btnPrev.addEventListener('click', function () {
      selectUpdate(state.selectedId - 1, true);
    });
    els.btnNext.addEventListener('click', function () {
      selectUpdate(state.selectedId + 1, true);
    });

    els.scrub.addEventListener('input', function () {
      stopPlayback();
      state.manualSelect = false;
      state.t = parseFloat(els.scrub.value) || 0;
      renderTimeline();
    });

    els.speedBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        state.speed = parseFloat(btn.getAttribute('data-speed')) || 1;
        els.speedBtns.forEach(function (b) {
          b.classList.toggle('is-active', b === btn);
        });
      });
    });

    els.hitRect.addEventListener('mousemove', onChartMove);
    els.hitRect.addEventListener('mouseleave', onChartLeave);
    els.hitRect.addEventListener('click', onChartClick);

    // Keyboard navigation when Tab 1 is active
    document.addEventListener('keydown', function (ev) {
      if (state.tab !== 'updates') return;
      if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA')) return;
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        selectUpdate(state.selectedId - 1, true);
      } else if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        selectUpdate(state.selectedId + 1, true);
      }
    });
  }

  // Init
  buildChart();
  buildWorkloads();
  bindEvents();
  renderTimeline();

  if (viewParam === 'updates' || viewParam === 'auto') {
    var rootEl = document.getElementById('lt-root');
    if (rootEl) rootEl.classList.add('is-single-view');
    switchTab(viewParam);
  }
  if (viewParam === 'auto') playWorkloads(); else playRun();

  // One workload at a time: its baselines, the updates the agent made, then the result.
  // Only the start and the end were measured, so no values are shown for the updates between.
  function playWorkloads() {
    var list = DATA.workloads, EACH = 7, shown = null;
    var cards = [].map.call(els.workloadGrid.querySelectorAll('.lt-wcard'), function (c) {
      return { el: c, fills: c.querySelectorAll('.lt-bar-fill'), delta: c.querySelector('.lt-wdelta-row') };
    });
    function select(i) { shown = i; state.selectedWorkload = list[i].id; renderWorkloadSelection(); }
    applyBarWidths(true);
    steady(els.workloadDetail, function (see) { list.forEach(function (w, i) { select(i); see(); }); select(0); });
    playFigure({
      el: document.getElementById('lt-root'), length: EACH * list.length, button: document.getElementById('auto-play'), hands: document.getElementById('panel-auto'),
      draw: function (t) {
        var i = Math.min(list.length - 1, Math.floor(t / EACH)), u = t - i * EACH;
        if (shown !== i) select(i);
        var n = list[i].updates.length, span = 4.2 / n;
        cards.forEach(function (c, k) {
          var mine = k === i, vis = [!mine || u > .5, !mine || u > .9, !mine || u > 5.4];
          c.fills.forEach(function (f, j) { f.style.width = (vis[j] ? f.getAttribute('data-target') : 0) + '%'; });
          c.delta.classList.toggle('is-wait', !vis[2]);
        });
        els.workloadDetail.querySelectorAll('.lt-seq-step').forEach(function (s, j) {
          var a = 1.2 + j * span;
          s.classList.toggle('is-wait', u < a); s.classList.toggle('is-now', u >= a && u < a + span);
        });
      }
    });
  }

  // Iframe auto-sizing via ResizeObserver
  if (window.parent !== window) {
    var say = function () {
      parent.postMessage({
        type: 'live-figure',
        height: Math.ceil(document.body.getBoundingClientRect().height)
      }, '*');
    };
    say();
    if ('ResizeObserver' in window) {
      new ResizeObserver(say).observe(document.body);
    }
  }
})();
