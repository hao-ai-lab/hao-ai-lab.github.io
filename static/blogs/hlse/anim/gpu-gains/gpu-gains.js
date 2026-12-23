/* Figure 12b. Six changes, one per tab. Before and after always run on the same clock: the lower one
   finishes first, and the gap that is left is the time saved. Playback is in ../play.js.

   Where the numbers come from (commits of the run):
   01  178b42bf, c1d824ee: 16 heads per rank is one slot per row; above 16 rows parts was 1. At 35 rows,
       10 blocks (128-key window + 512 selected keys, 64 per block) now split in 5: 175 slots, 2 blocks each.
   02  36c9ff66, fa90031d    03  ec2fade8    04  5fe02b67, 13b811f4    05  6a6baed5, 7af5fed6 (cluster 1,1,4)
   06  45859037: 330,000 scores, 41,250 block maxima, then 512 blocks of 8 scores. */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg', $ = function (i) { return document.getElementById(i); }, svg = $('svg');
  var RUN = 5.2, LEAD = .5, EACH = 8, BAND = 186, GAP = 22;
  var W, small;
  function el(tag, a, p, s) { var n = document.createElementNS(NS, tag); for (var k in a) if (a[k] != null) n.setAttribute(k, a[k]); if (s != null) n.textContent = s; (p || svg).appendChild(n); return n; }
  var rect = function (p, x, y, w, h, fill, more) { return el('rect', Object.assign({ x: x, y: y, width: Math.max(0, w), height: h, rx: 3, fill: fill }, more), p); };
  var text = function (p, x, y, s, c) { return el('text', { x: x, y: y, class: c }, p, s); };
  var v = function (c) { return 'var(--' + c + ')'; }, mix = function (a, b, u) { return a + (b - a) * u; }, set = function (n, k, x) { n.setAttribute(k, x); }, show = function (n, o) { n.style.opacity = o; };
  var num = function (n) { return Math.round(n).toLocaleString('en-US'); };

  // A time bar: [start, end, kind, label, row]. Kinds: work, soft (lighter work), wait (red), gap (no bar).
  function bars(p, y, segs, o) {
    var rows = o.rows || 1, h = (o.h || 26), X = function (t) { return o.x + (W - o.x) * t / o.T; };
    for (var r = 0; r < rows; r++) rect(p, o.x, y + r * (h + 4), W - o.x, h, v('hair'));
    var all = segs.map(function (s) {
      var yy = y + (s[4] || 0) * (h + 4) + (s[5] === 1 ? h / 2 + 1 : 0), hh = s[5] == null ? h : h / 2 - 1, x = X(s[0]), w = X(s[1]) - x - 1.5, wait = s[2] === 'wait';
      var deep = wait ? 'bad' : o.after ? (s[2] === 'soft' ? 'new-2' : 'new') : 'old';
      rect(p, x, yy, w, hh, v(wait ? 'bad-1' : o.after ? 'new-1' : 'old-1'));
      var f = rect(p, x, yy, 0, hh, v(deep), { opacity: s[2] === 'soft' && !o.after ? .72 : 1 });
      var fits = s[3] && s[3].length * 7.1 + 8 < w, t = fits ? text(p, x + w / 2, yy + hh / 2 + 4.5, s[3], 'mid s') : null;
      return { s: s, w: w, f: f, t: t };
    });
    return { X: X, update: function (t) {
      all.forEach(function (b) {
        var u = part(t, b.s[0], b.s[1]); set(b.f, 'width', Math.max(0, b.w * u));
        if (b.t) b.t.setAttribute('class', u > .55 ? 'mid s w' : 'mid s');
      });
    } };
  }

  /* ---------- scenes: each draws into p, at height y, for one side; returns update(t) ---------- */
  function slots(p, y, after) {
    var cols = 37, rows = 8, s = Math.min(12.2, (small ? W : W * .6) / cols), n = after ? 175 : 35, run = after ? 2 : 10, lit = [], used = {};
    if (small) s = W / cols;
    var sh = Math.min(s, 12.2);
    for (var k = 0; k < n; k++) used[Math.floor(k * 296 / n)] = 1;
    for (var i = 0; i < 296; i++) {
      var x = (i % cols) * s, yy = y + Math.floor(i / cols) * sh;
      rect(p, x, yy, s - 2, sh - 2, v(used[i] ? (after ? 'new-1' : 'old-1') : 'hair'), { rx: 1.5, stroke: used[i] ? 'none' : v('line'), 'stroke-width': .7 });
      if (used[i]) lit.push([rect(p, x, yy, s - 2, sh - 2, v(after ? 'new' : 'old'), { rx: 1.5 }), yy]);
    }
    var big;
    if (!small) {
      var tx = cols * s + 26;
      big = text(p, tx, y + 30, n + ' of 296', 'xl'); big.style.fill = v(after ? 'new' : 'bad');
      text(p, tx, y + 51, 'slots have work');
      text(p, tx, y + 74, (after ? '2' : '10') + ' blocks each, one after another', 'm');
    }
    return function (t) {
      var u = part(t, 0, run);
      lit.forEach(function (c) { var h = (sh - 2) * u; set(c[0], 'height', h); set(c[0], 'y', c[1] + sh - 2 - h); });
    };
  }

  // 03: one SM. Registers are the desk, tensor memory the shelf beside it, GPU memory the store room far away.
  function desk(p, y, after) {
    var x = small ? 0 : 128, w = small ? W * .6 : W * .46, far = W - (small ? 92 : 150), fw = W - far, yR = y + (small ? 18 : 0), yT = y + (small ? 72 : 56);
    text(p, 0, small ? y + 11 : yR + 23, 'Registers', 'b'); text(p, 0, small ? yT - 7 : yT + 23, 'Tensor memory', 'b');
    rect(p, x, yR, w, 36, v('hair'), { stroke: v('line') }); rect(p, x, yT, w, 36, v('hair'), { stroke: v('line') });
    var share = after ? .43 : 1;
    var A = rect(p, x, yR, w * share, 36, v(after ? 'new' : 'old')); text(p, x + w * share / 2, yR + 23, after ? 'Block A' : 'Block A fills it all', 'mid s w');
    if (after) {
      rect(p, x + w * share + 2, yR, w * share, 36, v('new-2')); text(p, x + w * share * 1.5 + 2, yR + 23, 'Block B', 'mid s w');
      rect(p, x, yT, w * .25, 36, v('new')); rect(p, x + w * .25 + 2, yT, w * .25, 36, v('new-2'));
      text(p, x + w * .5 + 12, yT + 23, small ? 'Sums' : 'Running sums live here', 's');
      text(p, far + fw / 2, y + 50, 'No trips', 'mid s m');
    } else text(p, x + w / 2, yT + 23, 'Not used', 'mid s m');
    rect(p, far, y, fw, 92, after ? 'none' : v('bad-1'), { stroke: v(after ? 'line' : 'bad'), 'stroke-dasharray': after ? '5 4' : null });
    text(p, far + fw / 2, y + (after ? 24 : 24), 'GPU memory', small ? 'mid s b' : 'mid b'); if (!after) text(p, far + fw / 2, y + 80, 'far away', 'mid s m');
    if (after) return function () {};
    var a = x + w, b = far, yy = yR + 18; el('path', { d: 'M' + a + ' ' + yy + 'H' + b, stroke: v('bad'), 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }, p);
    text(p, (a + b) / 2, yy - 24 + (small ? 8 : 0), small ? 'Spill' : 'Does not fit: spills', 'mid s').style.fill = v('bad');
    var tiles = [0, 1, 2].map(function () { return rect(p, 0, yy - 8, 16, 16, v('bad')); });
    return function (t) {
      var on = 0; SPILLS.forEach(function (s) { if (t >= s[0] && t < s[1]) on = (t - s[0]) / (s[1] - s[0]); });
      tiles.forEach(function (n, i) { var u = Math.max(0, Math.min(1, on * 1.5 - i * .22)), back = u < .5 ? u * 2 : 2 - u * 2; set(n, 'x', mix(a - 22, b + 14 + i * 4, ease(back))); show(n, on ? 1 : 0); });
    };
  }
  var SPILLS = [], OLD3 = [];
  (function () { var t = 0; ['A', 'B'].forEach(function (n) { for (var k = 0; k < 4; k++) { OLD3.push([t, t + 1.7, 'work', 'Block ' + n]); t += 1.7; if (k < 3) { SPILLS.push([t, t + 1]); OLD3.push([t, t + 1, 'wait', 'Spill']); t += 1; } } }); })();

  // 04: four rows travel from GPU 0 to the other three
  function travel(p, y, after) {
    var bw = small ? 54 : 104, X = [bw / 2, W * .29, W * .5, W * .71, W - bw / 2], top = y + 27, low = y + 74;
    var line = function (d, c, dash) { el('path', { d: d, fill: 'none', stroke: v(c), 'stroke-width': 2, 'stroke-dasharray': dash }, p); };
    if (after) line('M' + X[0] + ' ' + top + 'H' + X[4], 'new'); else line('M' + X[0] + ' ' + top + 'H' + (X[1] - 22) + 'L' + X[1] + ' ' + low + 'L' + (X[1] + 22) + ' ' + top + 'H' + (X[3] - 22) + 'L' + X[3] + ' ' + low + 'L' + (X[3] + 22) + ' ' + top + 'H' + X[4], 'bad');
    var dock = [], dw = (bw - 12) / 4;
    function station(x, yy, w, h, name, sub, dead) {
      rect(p, x - w / 2, yy - h / 2, w, h, v(dead ? 'bg' : 'hair'), { stroke: v(dead ? 'line' : /emory/.test(name) ? 'bad' : 'old'), 'stroke-width': 1.4, 'stroke-dasharray': dead ? '4 4' : null });
      text(p, x, yy + (sub || 5), name, 'mid s' + (dead ? ' m' : ' b'));
    }
    station(X[0], top, bw, 48, 'GPU 0', -3);
    station(X[1], low + 6, small ? 62 : 112, 42, small ? 'Memory' : 'GPU memory', after ? 5 : 15, after); station(X[2], top, small ? 50 : 92, 30, small ? 'Link' : 'NVSwitch'); station(X[3], low + 6, small ? 62 : 112, 42, small ? 'Memory' : 'GPU memory', after ? 5 : 15, after);
    [1, 2, 3].forEach(function (g, i) { rect(p, X[4] - bw / 2, y + i * 33, bw, 27, v('hair'), { stroke: v('old'), 'stroke-width': 1.4 }); text(p, X[4], y + i * 33 + 14, 'GPU ' + g, 'mid s b');
      dock.push([0, 1, 2, 3].map(function (k) { return rect(p, X[4] - bw / 2 + 6 + k * dw, y + i * 33 + 18, dw - 2, 5, v(after ? 'new' : 'old'), { rx: 1.5 }); })); });
    var col = v(after ? 'new' : 'old'), P = [0, 1, 2, 3].map(function () { return [0, 1, 2].map(function () { return rect(p, 0, 0, small ? 9 : 14, 9, col, { stroke: v('bg') }); }); });
    // way points [time, x, y] for row k
    var legs = function (k) {
      var o = (k - 1.5) * (small ? 10 : 16);
      return after ? [[k + 1, X[0] + o, top + 12], [k + 1.75, X[2], top], [k + 2.5, X[4] - bw / 2 - 4, top]]
        : [[4, X[0] + o, top + 12], [5, X[1] + o, low], [6.5, X[1] + o, low], [7.5, X[1] + 26 + o, top], [9.3, X[3] - 26 + o, top], [9.9, X[3] + o, low], [10.1, X[3] + o, low], [10.7, X[4] - bw / 2 - 4, top]];
    };
    return function (t) {
      P.forEach(function (copies, k) {
        var L = legs(k), i = 0; while (i < L.length - 2 && t > L[i + 1][0]) i++;
        var u = ease(part(t, L[i][0], L[i + 1][0])), x = mix(L[i][1], L[i + 1][1], u), yy = mix(L[i][2], L[i + 1][2], u), done = t >= L[L.length - 1][0] - .001;
        copies.forEach(function (n, g) {   // the switch makes three copies; each lands in its own GPU
          var f = part(x, X[2], X[4] - bw / 2), goal = y + g * 33 + 13.5;
          set(n, 'x', x - (small ? 4.5 : 7)); set(n, 'y', (after || x > X[3] ? mix(yy, goal, after ? f : part(x, X[3], X[4] - bw / 2)) : yy + (x > X[2] ? (g - 1) * 5 : 0)) - 4.5);
          show(n, t < k + 1 || done ? 0 : 1);
        });
      });
      dock.forEach(function (row) { row.forEach(function (n, k) { var L = legs(k); show(n, t >= L[L.length - 1][0] - .001 ? 1 : .2); }); });
    };
  }

  // 05: bytes written row by row have to be reordered before the Tensor Cores can read them
  function order(p, y, after) {
    var c = small ? 13 : 17, gw = 8 * c, shade = after ? ['new', 'new-2', 'old', 'line'] : ['old', 'line', 'new-2', 'new'], X = [0, W * .36], K = W * (small ? .72 : .7), kw = W - K, gy = y + 20;
    shade = ['new', 'new-2', 'old', 'go'];
    text(p, X[0], y + 10, small ? 'Written' : 'Written by the producer', 's m'); text(p, X[1], y + 10, small ? 'Needed' : 'Order the Tensor Cores need', 's m'); text(p, K, y + 10, small ? 'Multiply' : 'Multiply, K = 5,120', 's m');
    X.forEach(function (x) { for (var i = 0; i < 32; i++) rect(p, x + (i % 8) * c, gy + Math.floor(i / 8) * c, c - 2, c - 2, v('hair'), { rx: 2, stroke: v('line'), 'stroke-width': .6 }); });
    var tiles = []; for (var i = 0; i < 32; i++) { var r = Math.floor(i / 8), q = i % 8; tiles.push({ n: rect(p, 0, 0, c - 2, c - 2, v(shade[r]), { rx: 2 }), x0: q * c, y0: gy + r * c, x1: X[1] + (r * 2 + q % 2) * c, y1: gy + Math.floor(q / 2) * c, i: i }); }
    if (after) { text(p, X[0] + gw / 2, gy + 2 * c + 4, 'Skipped', 'mid s m'); }
    var parts = after ? 4 : 1, h = (4 * c - 2 - (parts - 1) * 4) / parts, cores = [];
    for (var k = 0; k < parts; k++) { var w = kw / (after ? 4 : 1), yy = gy + k * (h + 4); rect(p, K, yy, w, h, v(after ? 'new-1' : 'old-1')); var bar = [rect(p, K, yy, 0, h, v(after ? 'new' : 'old')), w]; cores.push(bar); var lab = small && !after ? null : text(p, K + (after ? w + 8 : w / 2), yy + h / 2 + 4.5, after ? (small ? '¼' : 'CTA ' + (k + 1) + ': a quarter') : 'One CTA does it all', (after ? '' : 'mid ') + 's'); if (!after) bar.push(lab); }
    return function (t) {
      tiles.forEach(function (q) {
        var born = part(t, q.i * .08, q.i * .08 + .4), fly = after ? 1 : ease(part(t, 3.6 + q.i * .07, 4.6 + q.i * .07));
        set(q.n, 'x', mix(q.x0, q.x1, fly)); set(q.n, 'y', mix(q.y0, q.y1, fly) - (after ? 0 : Math.sin(fly * Math.PI) * 10)); show(q.n, born);
      });
      cores.forEach(function (q) { var u = part(t, after ? 3.6 : 7.8, after ? 5.6 : 15.8); set(q[0], 'width', q[1] * u); if (q[2]) set(q[2], 'class', u > .6 ? 'mid s w' : 'mid s'); });
    };
  }

  // 06: every column is a block of 8 keys; the scan reads cells at one fixed speed
  function scan(p, y, after) {
    var N = small ? 40 : 64, w = (small ? W : W * .74) / N, h = 11.6, best = [Math.floor(N * .17), Math.floor(N * .52), Math.floor(N * .83)], cells = [], peak = [], count;
    var score = function (c, r) { var z = Math.sin(c * 12.9898 + r * 78.233) * 43758.5453; return z - Math.floor(z); };
    for (var c = 0; c < N; c++) {
      var hot = best.indexOf(c) >= 0, top = 0, vals = []; for (var r = 0; r < 8; r++) { vals.push(hot && r === (c % 8) ? 1 : score(c, r) * .6); }
      top = Math.max.apply(null, vals);
      if (after) peak.push({ n: rect(p, c * w, y, w - 1.5, 14, v('new'), { rx: 1.5 }), hot: hot, base: rect(p, c * w, y, w - 1.5, 14, v('new-1'), { rx: 1.5 }) });
      for (r = 0; r < 8; r++) cells.push({ n: rect(p, c * w, y + (after ? 22 + r * 8.8 : r * h), w - 1.5, after ? 7.4 : h - 1.6, v('hair'), { rx: 1.5, stroke: v('line'), 'stroke-width': after ? .4 : .6 }), c: c, r: r, hot: hot, best: hot && r === (c % 8) });
    }
    peak.forEach(function (q) { p.appendChild(q.n); });
    if (!small) {
      var tx = N * w + 22; count = text(p, tx, y + 30, '0', 'xl'); count.style.fill = v(after ? 'new' : 'bad'); text(p, tx, y + 51, 'scores read');
      text(p, tx, y + 74, after ? 'peaks first, then 512 blocks' : 'every key, one by one', 'm');
    }
    return function (t) {
      var u = part(t, 0, after ? 2 : 16), open = after ? part(t, 2.2, 3) : 0;
      if (after) peak.forEach(function (q, i) { var on = i / N < u; show(q.n, on ? (q.hot ? 1 : .42) : 0); });
      cells.forEach(function (q) {
        var on = after ? q.hot && q.r / 8 < open : (q.c * 8 + q.r) / (N * 8) < u, win = q.best && t > (after ? 3 : 16);
        q.n.style.fill = on ? v(win ? 'go' : after ? 'new' : 'old') : v('hair'); q.n.style.opacity = after && !q.hot ? .55 : 1;
      });
      if (count) count.textContent = num(after ? 41250 * u + 4096 * open : 330000 * u);
    };
  }

  /* ---------- the six changes ---------- */
  var VIEWS = [
    { tab: 'Idle slots', title: 'Most of the GPU was waiting for work',
      slow: 'A typical step checks 35 rows. Above 16 rows, attention gave each row a single slot, so 261 of 296 stayed empty. The expert (MoE) layer also fell back to six separate kernels.',
      fix: 'Spread each row over the free slots: 175 now work at once, each with 2 blocks instead of 10. The limit for the fused expert kernel went from 16 to 48 rows.',
      gain: ['+24.6%', 'tokens per second with four or more requests at once'], T: 23.4, scene: slots, few: ['35 of 296 slots have work', '175 of 296 slots have work'],
      before: ['One slot per row', [[0, 10, 'work', 'Attention: 10 blocks in a row']].concat([0, 1, 2, 3, 4, 5].map(function (i) { return [10.6 + i * 2.15, 12.2 + i * 2.15, 'soft', 'MoE ' + (i + 1)]; })).concat([0, 1, 2, 3, 4].map(function (i) { return [12.2 + i * 2.15, 12.75 + i * 2.15, 'wait', '']; }))],
      after: ['Five slots per row', [[0, 2, 'work', '2 blocks'], [2, 2.8, 'soft', ''], [3.4, 11, 'work', 'MoE, one kernel']]] },
    { tab: 'Early start', title: 'The Tensor Cores sat idle until weights arrived',
      slow: 'GEMM 2 was only allowed to start after GEMM 1 had loaded all of its weights. Its own weights came late, and the compute lane waited. Small kernels queued in the same line.',
      fix: 'Give GEMM 2 the go signal (dependent launch) before GEMM 1 loads, so both sets of weights arrive early. Move the small kernels to a second stream that runs alongside.',
      gain: ['+29.5%', 'tokens per second with one request'], T: 24, lanes: ['Load weights', 'Compute', 'Second stream'],
      before: ['The signal comes late', [[2, 8, 'soft', 'Weights 1', 0], [8, 14, 'soft', 'Weights 2', 0], [0, 2, 'work', 'Mix', 1], [3, 10, 'work', 'GEMM 1', 1], [10, 14, 'wait', 'Waiting', 1], [14, 19, 'work', 'GEMM 2', 1], [19, 24, 'work', 'Shared expert', 1]], 8],
      after: ['The signal comes first', [[1, 7, 'soft', 'Weights 1', 0, 0], [.6, 6.6, 'soft', 'Weights 2', 0, 1], [1, 8, 'work', 'GEMM 1', 1], [8, 13, 'work', 'GEMM 2', 1], [0, 2, 'work', 'Mix', 2], [2, 7, 'work', 'Shared expert', 2]], .5] },
    { tab: 'Register spills', title: 'The draft kernel ran out of registers',
      slow: 'The old kernel needed more than the 255 registers a thread can have. The rest spilled to GPU memory, so work kept stopping for the round trip. One block (CTA) also filled the whole SM.',
      fix: 'A new kernel keeps its running sums in tensor memory, next to the Tensor Cores. It needs 110 registers, never spills, and leaves room for a second block at the same time.',
      gain: ['+26.9%', 'tokens per second with four or more requests, the largest single jump'], T: 19.6, scene: desk,
      before: ['One block at a time, stopping to spill', OLD3],
      after: ['Two blocks at once, no stops', [[0, 6.8, 'work', 'Block A', 0], [0, 6.8, 'soft', 'Block B', 1]], null, 2] },
    { tab: 'NVLink', title: 'Results took a detour through memory',
      slow: 'Each GPU parked its rows in memory, waited for all of them, read them back, sent them, and the receivers parked them again. Three trips to memory for data that was ready.',
      fix: 'Send each row the moment it is computed. The switch copies it straight into a slot on the other three GPUs, while the next row is still being computed.',
      gain: ['3 → 0', 'trips to GPU memory for every row sent'], T: 10.7, scene: travel,
      before: ['Store, wait, read, send, store', [[0, 4, 'work', 'Compute'], [4, 5, 'wait', 'Store'], [5, 6.5, 'wait', 'Wait'], [6.5, 7.5, 'wait', 'Read'], [7.5, 9.5, 'work', 'Send'], [9.5, 10.7, 'wait', 'Store']]],
      after: ['Send while computing', [[0, 4, 'work', 'Compute', 0], [1, 5.5, 'soft', 'Send', 1]], null, 2] },
    { tab: 'Data order', title: 'A whole kernel only reordered bytes',
      slow: 'Scales were written row by row, but the Tensor Cores read them in another order. An extra kernel shuffled them before every multiply, which then ran in one long piece.',
      fix: 'Write the scales in the right order the first time, so the extra kernel disappears. Split the multiply over four CTAs that add up their parts without touching GPU memory.',
      gain: ['1 kernel less', 'before every such multiply'], T: 15.8, scene: order,
      before: ['Write, reorder, multiply', [[0, 3, 'work', 'Write'], [3.6, 7.2, 'wait', 'Reorder'], [7.8, 15.8, 'work', 'Multiply']]],
      after: ['Write in order, multiply', [[0, 3, 'work', 'Write'], [3.6, 5.6, 'work', 'Multiply'], [5.6, 6.1, 'soft', '']]] },
    { tab: 'Top keys', title: 'It read every score to find the best 512',
      slow: 'Attention only needs the 512 best keys out of 330,000. The old scan read every single score from GPU memory to find them, at every step.',
      fix: 'Store the peak of every 8 keys. The best 512 keys can only be inside the 512 blocks with the highest peaks, so read the peaks, open just those blocks, and get the same exact answer.',
      gain: ['7× fewer reads', '45,346 scores instead of 330,000, with the same 512 keys'], T: 17, scene: scan, few: ['Reads all 330,000 scores', 'Reads 45,346: peaks, best blocks'],
      before: ['Read all 330,000', [[0, 16, 'work', 'Read 330,000 scores'], [16, 17, 'soft', 'Pick']]],
      after: ['Read the peaks, then open the best blocks', [[0, 2, 'work', 'Peaks'], [2.2, 3, 'soft', 'Open'], [3, 4, 'soft', 'Pick']]] }
  ];

  var now = -1, update = function () {};
  function side(view, name, y) {
    var after = name === 'after', d = view[name], p = el('g', {}), x = view.lanes && !small ? 112 : 0, tops = [];
    text(p, 0, y + 14, after ? 'After' : 'Before', 'h').style.fill = v(after ? 'new' : 'ink');
    text(p, after ? 48 : 58, y + 14, small && view.few ? view.few[after ? 1 : 0] : d[0], 'm');
    var scene = function () {}, rows = view.lanes ? 3 : d[3] || 1, h = view.lanes ? 34 : rows === 2 ? 17 : 28, by = view.lanes ? y + 34 : y + 140;
    if (view.scene) scene = view.scene(p, y + 28, after);
    var segs = d[1], b = bars(p, by, segs, { x: x, T: view.T, after: after, rows: rows, h: h });
    if (view.lanes) {
      view.lanes.forEach(function (n, i) { var ly = by + i * 38; if (small) { if (i === 2 && !after) text(p, W / 2, ly + 22, n + ': empty', 'mid s m'); } else text(p, 0, ly + 22, n, 's'); });
      var gx = b.X(d[2]), go = el('g', {}, p);
      el('path', { d: 'M' + gx + ' ' + (by - 5) + 'V' + (by + 34), stroke: v('go'), 'stroke-width': 2.5 }, go); el('path', { d: 'M' + gx + ' ' + (by - 7) + 'l13 5 -13 5z', fill: v('go') }, go);
      var gt = text(go, gx + 18, by - 3, 'Go signal for GEMM 2', 's b'); gt.style.fill = v('go');
      scene = function (t) { show(go, t >= d[2] ? 1 : .25); };
    }
    var stop = Math.max.apply(null, segs.map(function (s) { return s[1]; })), bottom = by + rows * (h + 4) - 4, head = el('path', { stroke: v('ink'), 'stroke-width': 1.5 }, p);
    return { stop: stop, X: b.X, mid: view.lanes ? by + 38 + 17 : by + (bottom - by) / 2, top: by, bottom: bottom, update: function (t) {
      var u = Math.min(t, stop); b.update(u); scene(u); set(head, 'd', 'M' + b.X(u) + ' ' + (by - 3) + 'V' + (bottom + 3));
    } };
  }
  function build(i) {
    var view = VIEWS[i]; svg.textContent = '';
    set(svg, 'viewBox', '0 0 ' + W + ' ' + (BAND * 2 + GAP)); set(svg, 'height', BAND * 2 + GAP); set(svg, 'aria-label', view.title + '. ' + view.slow + ' ' + view.fix);
    var b = side(view, 'before', 0), a = side(view, 'after', BAND + GAP);
    // what is left of the clock once the new version is done
    var g = el('g', {}), x0 = a.X(a.stop) + 6, x1 = b.X(b.stop) - 2, y = a.mid;
    el('path', { d: 'M' + x1 + ' ' + (b.bottom + 4) + 'V' + (a.bottom + 4), stroke: v('muted'), 'stroke-width': 1.3, 'stroke-dasharray': '4 4' }, g);
    var wash = rect(g, x0, a.top, x1 - x0, a.bottom - a.top, v('bg')), box = rect(g, x0, a.top, x1 - x0, a.bottom - a.top, v('new-1'), { stroke: v('new'), 'stroke-width': 1.3, 'stroke-dasharray': '5 4' });
    var arrow = el('path', { stroke: v('new'), 'stroke-width': 2.5, fill: 'none' }, g), label = text(g, (x0 + x1) / 2, y + 5, 'Time saved', 'mid h'), halo = label.cloneNode(true);
    label.style.fill = v('new'); label.style.cssText += ';paint-order:stroke;stroke:var(--new-1);stroke-width:10px';
    return function (s) {
      var t = Math.max(0, s - LEAD) * view.T / RUN; b.update(t); a.update(t);
      var k = ease(part(s, LEAD + RUN + .1, LEAD + RUN + .8)); show(g, k ? 1 : 0);
      var xe = mix(x1, x0 + 8, k); set(box, 'x', xe - 8); set(box, 'width', x1 - xe + 8); set(wash, 'x', xe - 8); set(wash, 'width', x1 - xe + 8);
      set(arrow, 'd', 'M' + (x1 - 6) + ' ' + y + 'H' + (xe + 2) + 'm8 -6l-8 6 8 6'); show(label, part(s, LEAD + RUN + .5, LEAD + RUN + .9));
      show($('gain'), .0 + part(s, LEAD + RUN + .5, LEAD + RUN + 1.1));
    };
  }
  function words(i) { var q = VIEWS[i]; $('title').textContent = q.title; $('slow').textContent = q.slow; $('fix').textContent = q.fix; $('gain').innerHTML = '<b>' + q.gain[0] + '</b><span>' + q.gain[1] + '</span>'; }
  function open(i) {
    now = i; words(i); update = build(i);
    [].forEach.call($('tabs').children, function (b, k) { b.setAttribute('aria-selected', k === i); b.tabIndex = k === i ? 0 : -1; });
  }
  VIEWS.forEach(function (q, i) {
    var b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'tab'); b.innerHTML = '<i>0' + (i + 1) + '</i>' + q.tab; $('tabs').appendChild(b);
    b.onclick = function () { pick(i); };
    b.onkeydown = function (e) { var k = { ArrowRight: 1, ArrowLeft: 5 }[e.key]; if (k) { pick((i + k) % 6); $('tabs').children[(i + k) % 6].focus(); } };
  });
  function size() { W = Math.round(svg.getBoundingClientRect().width); small = W < 620; }
  size();

  // All six once; after that, or once a reader picks one, only the one in view.
  var alone = false, calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var player = playFigure({ el: $('fig'), length: EACH * 6, rest: EACH - .01, button: $('play'), hands: $('tabs'),
    from: function () { alone = true; return EACH * now; }, until: function () { return EACH * (alone ? now + 1 : 6); },
    draw: function (t) { var i = Math.min(5, Math.floor(t / EACH)); if (i !== now) open(i); update(t - i * EACH); } });
  function pick(i) { alone = true; player.seek(EACH * i + (calm ? EACH - .01 : 0)); if (!calm) player.play(); }
  steady($('words'), function (m) { var k = now; VIEWS.forEach(function (q, i) { words(i); m(); }); words(k); });
  steady($('gain'), function (m) { var k = now; VIEWS.forEach(function (q, i) { words(i); m(); }); words(k); });
  new ResizeObserver(function () { var w = W; size(); if (w !== W && W) { open(now); update(player.time - now * EACH); } }).observe(svg);
  if (parent !== window) { var say = function () { parent.postMessage({ type: 'live-figure', height: Math.ceil(document.body.getBoundingClientRect().height) }, '*'); }; say(); new ResizeObserver(say).observe(document.body); }
})();
