/* System overhead against true evaluation time, for one check of one edit.
   Start-up phases are measured vLLM launches (2026-12-08). The trial test length is an
   assumption, set in TEST_S. Edit CASES to change or add a measurement. */
(function () {
  'use strict';

  var TEST_S = 5;   // assumed length of one trial test, in seconds

  var CASES = {
    'nemotron-warm': {
      caches: 'reused',
      label: 'Nemotron 3.5', total: 279.0,
      note: 'Nemotron 3.5 Super VL 120B NVFP4 (vLLM 0.31.0) on 4x GB200, reused caches',
      phases: [
        ['Process and worker initialization', 'Init', 46.9],
        ['Model and weight loading', 'Weights', 67.1],
        ['Initial profiling and JIT warm-up', 'JIT', 2.1],
        ['Remaining KV-cache sizing, with graph memory profiling', 'KV sizing', 30.0],
        ['FlashInfer autotuning', 'Autotuning', 73.7],
        ['Other engine setup and warm-up', 'Setup', 7.2],
        ['Final CUDA graph capture', 'Graphs', 46.0],
        ['Engine ready to API health check', 'API', 6.0]
      ] },
    'kimi-nvme': {
      caches: 'reused',
      label: 'Kimi K3', total: 179.7,
      note: 'Full Kimi K3 (patched vLLM 0.31.0) on 8x GB200, reused caches, rank-local NVMe shards, direct I/O, median of 3 runs',
      phases: [
        ['Process and worker initialization', 'Init', 37.7],
        ['Model loading from local NVMe', 'Model loading', 101],
        ['Profiling and KV-cache sizing', 'Profiling', 22],
        ['Warm-up, with CUDA graph capture', 'Warm-up', 17],
        ['API readiness', 'API', 2.1]
      ] }
  };

  var NS = 'http://www.w3.org/2000/svg';
  var VW = 960, X0 = 2, X1 = 958, BAR_H = 56, MIN_W = 4;
  var Q = new URLSearchParams(location.search);
  /* Layouts. inline: labels only where they fit, phase list underneath.
     callouts: a block too thin for its label gets a leader line to a label below the bar.
     break: callouts, plus any block over half the check is shortened and marked with a break. */
  var LAYOUT = window.OVERHEAD_LAYOUT || Q.get('layout') || 'inline';
  var OUTSIDE = LAYOUT !== 'inline', BREAK_AT = 0.5, BROKEN_W = 0.36, BREAK_POS = 0.88;
  var plot = document.getElementById('plot'), list = document.getElementById('phases');
  var picker = document.getElementById('cases');
  var paint, tallest = 0, current = CASES[Q.get('case')] ? Q.get('case') : 'nemotron-warm';

  function el(name, attrs, parent, text) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function dur(s) {                                  // 4665 -> "77 min 45 s"
    s = Math.max(0, Math.round(s));
    if (s < 120) return s + ' s';
    var h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), r = s % 60;
    return (h ? h + ' h ' : '') + m + ' min ' + (r < 10 ? '0' : '') + r + ' s';
  }
  function secs(s) { return (s >= 100 ? Math.round(s).toLocaleString('en-US') : String(s)) + ' s'; }
  function pct(a, b) { var p = a / b * 100; return (p < 0.1 ? p.toFixed(2) : p < 1 ? p.toFixed(1) : p > 99.9 ? p.toFixed(2) : p > 99 ? p.toFixed(1) : Math.round(p)) + '%'; }

  function draw(id) {
    current = id;
    var c = CASES[id];
    var segs = c.phases.map(function (p, i) { return { name: p[0], short: p[1], s: p[2], kind: i % 2 ? 'o2' : 'o1' }; });
    var over = segs.reduce(function (a, s) { return a + s.s; }, 0), total = over + TEST_S;
    segs.push({ name: 'Trial test', short: 'Test', s: TEST_S, kind: 'eval', evaluation: true });

    // ---- widths: to scale, except a broken block in the break layout ----
    var W = X1 - X0, broken = LAYOUT === 'break' ? segs.filter(function (st) { return st.s / total > BREAK_AT; }) : [];
    var restS = total - broken.reduce(function (a, st) { return a + st.s; }, 0);
    var restW = W - broken.length * BROKEN_W * W;
    var x = X0, t = 0;
    segs.forEach(function (st) {
      st.broken = broken.indexOf(st) >= 0;
      st.w = st.broken ? BROKEN_W * W : st.s / restS * restW;
      st.x = x; st.t0 = t; x += st.w; t += st.s;
      st.wv = st.evaluation ? Math.max(st.w, MIN_W) : st.w;         // drawn width
      st.xv = st.evaluation ? X1 - st.wv : st.x;
    });

    // ---- vertical layout ----
    var Y1 = OUTSIDE ? 70 : 36, yb = Y1 + BAR_H;
    plot.textContent = ''; list.textContent = '';
    list.hidden = OUTSIDE;
    var svg = el('svg', { viewBox: '0 0 ' + VW + ' 160', role: 'img',
      'aria-label': c.label + '. One check of one edit with a restart: ' + dur(c.total) + ' of start-up, then a ' +
                    TEST_S + ' second trial test. Start-up is ' + pct(over, total) + ' of the check.' }, plot);

    el('text', { class: 't-row', x: X0, y: 24 }, svg, 'Today: restart the engine (' + c.caches + ' caches), then test');
    var total1 = el('text', { class: 't-total', x: X1, y: 24 }, svg, '');
    el('rect', { class: 'track', x: X0, y: Y1, width: W, height: BAR_H, rx: 4 }, svg);

    // ---- summary: above the bar when labels go below it ----
    var late = [], xe = segs[segs.length - 1].x;
    var sumY = OUTSIDE ? 48 : yb + 33, br = OUTSIDE ? [Y1 - 6, -6] : [yb + 8, 6];
    late.push(el('path', { class: 'brace late', d: 'M' + (X0 + 2) + ' ' + br[0] + ' v' + br[1] + ' H' + (xe - 4) + ' v' + (-br[1]) }, svg));
    late.push(el('text', { class: 't-brace late', x: X0 + 2, y: sumY }, svg,
      'Start-up: ' + dur(c.total) + ', ' + pct(over, total) + ' of the check. The edit touched none of it.'));
    late.push(el('path', { class: 'brace is-eval late', d: 'M' + (X1 - 1.5) + ' ' + (OUTSIDE ? Y1 - 14 : yb + 4) + ' v14' }, svg));
    late.push(el('text', { class: 't-brace is-eval is-end late', x: X1, y: sumY }, svg,
      'Trial test: ' + TEST_S + ' s, ' + pct(TEST_S, total)));

    // ---- blocks, with labels inside where they fit ----
    var out = [];
    segs.forEach(function (st) {
      var g = el('g', { class: 'seg k-' + st.kind }, svg);
      el('rect', { class: 'ghost', x: st.xv, y: Y1, width: st.wv, height: BAR_H, rx: Math.min(3, st.wv / 2) }, g);
      st.rect = el('rect', { x: st.xv, y: Y1, width: st.wv, height: BAR_H, rx: Math.min(3, st.wv / 2) }, g);
      st.label = el('g', {}, g);
      var room = st.broken ? st.w * BREAK_POS - 8 : st.w, cx = st.x + room / 2;
      var a = el('text', { class: 't-seg', x: cx, y: Y1 + 24 }, st.label, st.short);
      var b = el('text', { class: 't-sec', x: cx, y: Y1 + 41 }, st.label, secs(st.s) + (OUTSIDE ? ', ' + pct(st.s, total) : ''));
      if (Math.max(a.getComputedTextLength(), b.getComputedTextLength()) > room - 12) {
        st.label.textContent = '';
        if (OUTSIDE && !st.evaluation) out.push(st);
      }
      if (st.broken) {                                 // break mark: this block is not to scale
        var bx = st.x + st.w * BREAK_POS, d = '';
        for (var k = 0, yy = Y1 - 5; yy <= yb + 5.01; k++, yy += (BAR_H + 10) / 8) d += (k ? ' L' : 'M') + (bx + (k % 2 ? 4 : -4)) + ' ' + yy;
        el('path', { class: 'break-gap', d: d }, g);
        el('path', { class: 'break-line', d: d, transform: 'translate(-3.5 0)' }, g);
        el('path', { class: 'break-line', d: d, transform: 'translate(3.5 0)' }, g);
      }
      st.node = g;
      g.addEventListener('mouseenter', function () { mark(st); });
      g.addEventListener('mouseleave', function () { mark(null); });
    });

    // ---- labels outside: a leader line down to "name, time, share" ----
    var ROW0 = yb + 24, STEP = 21, placed = [], maxRow = -1;
    function fits(cx, x0, x1, row) {
      if (x0 < X0 || x1 > X1) return false;
      return placed.every(function (p) {
        if (p.row === row && x0 < p.x1 + 10 && x1 > p.x0 - 10) return false;     // two labels collide
        if (p.row < row && cx > p.x0 - 2 && cx < p.x1 + 2) return false;         // my line crosses a label
        if (p.row > row && p.cx > x0 - 2 && p.cx < x1 + 2) return false;         // a line crosses my label
        return true;
      });
    }
    function put(st, side, row) {
      var cx = st.x + st.w / 2, tw = st.tw;
      var x0 = side > 0 ? cx + 7 : cx - 7 - tw;
      placed.push({ cx: cx, x0: x0, x1: x0 + tw, row: row });
      maxRow = Math.max(maxRow, row);
      var y = ROW0 + row * STEP;
      st.textEl.setAttribute('x', side > 0 ? x0 : cx - 7); st.textEl.setAttribute('y', y);
      if (side < 0) st.textEl.setAttribute('text-anchor', 'end');
      el('path', { class: 'leader', d: 'M' + cx + ' ' + (yb - 6) + ' V' + (y - 4) + ' h' + (side > 0 ? 4 : -4) }, st.node);
      el('circle', { class: 'leader-dot', cx: cx, cy: yb - 6, r: 1.8 }, st.node);
    }
    var deferred = [];
    out.forEach(function (st) {
      st.textEl = el('text', { class: 't-out' }, st.node, st.name + ', ' + secs(st.s) + ', ' + pct(st.s, total));
      st.tw = st.textEl.getComputedTextLength();
    });
    out.slice().reverse().forEach(function (st) {      // right to left, text to the right, stepping down
      var cx = st.x + st.w / 2, end = cx + 7 + st.tw;
      // A label that would end right at another block's line reads as touching it: go left instead.
      var touches = out.some(function (o) { var ox = o.x + o.w / 2; return o !== st && Math.abs(ox - end) < 8; });
      if (end > X1 || touches) { deferred.push(st); return; }
      for (var r = 0; r < 12; r++) if (fits(cx, cx + 7, end, r)) { put(st, 1, r); return; }
      deferred.push(st);
    });
    deferred.reverse().forEach(function (st) {          // no room on the right: text to the left
      var cx = st.x + st.w / 2, r = 0, cap = maxRow + 1;
      while (r < cap && !fits(cx, cx - 7 - st.tw, cx - 7, r)) r++;
      put(st, -1, r);                                   // at the cap, take a fresh row below everything
    });

    var noteY = OUTSIDE ? ROW0 + (maxRow + 1) * STEP + 14 : yb + 61;
    el('text', { class: 't-setup', x: X0, y: noteY }, svg, c.note);
    if (broken.length) {
      noteY += 19;
      el('text', { class: 't-sub', x: X0, y: noteY }, svg,
        broken.map(function (st) { return st.name; }).join(' and ') + ' is shortened at the break. The other blocks share one time scale.');
    }
    tallest = Math.max(tallest, noteY + 11);             // one height for every model, so the page never jumps
    svg.setAttribute('viewBox', '0 0 ' + VW + ' ' + tallest);

    // ---- phase list (inline layout): every block, including the ones too thin to label ----
    segs.forEach(function (st) {
      var row = document.createElement('li');
      row.className = 'k-' + st.kind;
      row.innerHTML = '<i></i><span></span><b></b><em></em>';
      row.children[1].textContent = st.name + (st.evaluation ? ' (assumed)' : '');
      row.children[2].textContent = secs(st.s);
      row.children[3].textContent = pct(st.s, total);
      row.addEventListener('mouseenter', function () { mark(st); });
      row.addEventListener('mouseleave', function () { mark(null); });
      st.row = row; list.appendChild(row);
    });
    function mark(st) {
      segs.forEach(function (q) { q.node.classList.toggle('on', q === st); q.row.classList.toggle('on', q === st); });
      svg.classList.toggle('busy', !!st); list.classList.toggle('busy', !!st);
    }

    // ---- playback ----
    function frame(t) {
      segs.forEach(function (st) {
        var f = Math.max(0, Math.min(1, (t - st.t0) / st.s));
        st.rect.setAttribute('width', st.evaluation ? (t >= total ? st.wv : 0) : st.wv * f);
        st.node.classList.toggle('pending', t < st.t0 + st.s * .6);
      });
      late.forEach(function (n) { n.classList.toggle('pending', t < total); });
      total1.textContent = t >= total ? dur(c.total) + ' + ' + TEST_S + ' s' : dur(Math.min(t, c.total));
    }
    paint = function (f) {                             // f: share of the check done so far
      var t = f * total;
      frame(t);
      segs.forEach(function (st) { st.node.classList.toggle('now', f > 0 && f < 1 && t >= st.t0 && t < st.t0 + st.s); });
    };
    paint(0);

    [].forEach.call(picker.querySelectorAll('button'), function (b) {
      b.setAttribute('aria-pressed', String(b.dataset.case === id));
    });
  }

  Object.keys(CASES).forEach(function (id) {
    var b = document.createElement('button');
    b.type = 'button'; b.dataset.case = id; b.textContent = CASES[id].label;
    b.addEventListener('click', function () {
      pick(id);
    });
    picker.appendChild(b);
  });
  if (Q.get('switch') === '0') picker.hidden = true;

  var ids = Object.keys(CASES), FILL = 6;                // seconds; the other model plays when it is picked
  var first = current;                                 // draw() sets current; drawing both finds the taller one
  ids.forEach(draw); draw(first);
  var player = playFigure({
    el: plot, length: FILL + .1, button: document.getElementById('replay'),
    draw: function (t) {
      paint(Math.min(1, t / FILL));
    }
  });
  function pick(id) { if (id !== current) draw(id); player.seek(0); player.play(); }
})();
