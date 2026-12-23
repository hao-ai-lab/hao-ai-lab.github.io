/* HLSE quadrant: where does the loop run (x), what may the agent change (y).
   Edit POINTS to move, rename or re-describe a point. x and y run 0 to 1,
   left to right and bottom to top. */
(function () {
  'use strict';

  var POINTS = [
    { id: 'trad', name: 'Traditional', x: .17, y: .19, old: true,
      title: 'Traditional engines',
      src: 'Static serving engines as built today',
      text: 'People change the code or a config, then restart the server to try it.' },
    { id: 'rsinfer', name: 'RSInfer', x: .455, y: .82, left: true,
      title: 'RSInfer', src: 'Wu et al., 2026 [8]', url: 'https://arxiv.org/abs/2612.05815',
      text: 'Agents may rework the whole engine, in a loop outside production. Each result needs a restart to reach users.' },
    { id: 'seis', name: 'SEIS', x: .36, y: .68,
      title: 'SEIS', src: 'Self-Evolving Inference Systems, Xu et al., 2026 [4]', url: 'https://arxiv.org/abs/2610.04646',
      text: 'Agents build and tune an engine away from production traffic; deploying a result means a restart.' },
    { id: 'forge', name: 'InferenceForge', x: .12, y: .62,
      title: 'InferenceForge', src: 'Cai et al., 2026 [5]', url: 'https://agenteconomics.org/posts/inference-forge',
      text: 'Agents build and tune an engine away from production traffic; deploying a result means a restart.' },
    { id: 'together', name: 'Together Compiler', x: .63, y: .41,
      title: 'Together Compiler (TKCC)', src: 'Together AI, 2026', url: 'https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference',
      text: 'Changes reach a live service, within a fixed part of the stack.' },
    { id: 'evolving', name: 'Evolving Infra', x: .83, y: .31,
      title: 'Evolving Infra', src: 'Kang et al. (MIT), 2026', url: 'https://arxiv.org/abs/2611.12304',
      text: 'Changes reach a live service, within a fixed part of the stack.' },
    { id: 'auto', name: 'Autopoiesis', x: .69, y: .21,
      title: 'Autopoiesis', src: 'Jiang et al., 2026 [6]', url: 'https://arxiv.org/abs/2604.07144',
      text: 'Agents adapt a live engine to changing workloads, within set limits.' },
    { id: 'herschel', name: 'Herschel', x: .87, y: .12,
      title: 'Herschel', src: 'Wang et al., 2026 [7]', url: 'https://arxiv.org/abs/2609.40247',
      text: 'Continuously tunes production inference from on-demand profiles.' },
    { id: 'hlse', name: 'HLSE', x: .86, y: .86, goal: true,
      title: 'HLSE', src: 'This work',
      text: 'Any layer is open to the agent, and every change lands on live traffic with zero downtime. In the self-hosted run: 219 hot-updates, 0 restarts.' }
  ];

  // What separates each quadrant from the top right.
  var GAP = {
    '00': ['Cannot', 'change anything on its own; a person edits, then restarts the server.'],
    '01': ['Cannot', 'apply a change without a restart, so nothing reaches live traffic directly.'],
    '10': ['Cannot', 'change anything outside the part of the stack it was built to tune.'],
    '11': null
  };

  var NS = 'http://www.w3.org/2000/svg';
  var VW = 720, VH = 500;
  var X0 = 168, X1 = 700, Y0 = 30, Y1 = 410;           // plot box
  var MX = (X0 + X1) / 2, MY = (Y0 + Y1) / 2;

  function el(name, attrs, parent, text) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function px(p) { return X0 + p.x * (X1 - X0); }
  function py(p) { return Y1 - p.y * (Y1 - Y0); }

  // Entrance stages: 0 axes and context, 1 offline full-stack systems (top left),
  // 2 restricted online systems (bottom right), 3 HLSE and the arrow.
  var STAGE = { trad: 0, rsinfer: 1, seis: 1, forge: 1, together: 2, evolving: 2, auto: 2, herschel: 2, hlse: 3 };
  var staged = [[], [], [], []];
  function stage(n, node) { node.classList.add('stage'); staged[n].push(node); return node; }

  var svg = el('svg', { viewBox: '0 0 ' + VW + ' ' + VH, role: 'group',
    'aria-label': 'Quadrant chart. Horizontal: how a change reaches users, from restart to apply to live with no restart. ' +
                  'Vertical: what the agent can change, from preset knobs to any layer.' });
  svg.classList.add('plot-idle');
  document.getElementById('plot').appendChild(svg);

  // ---- cells: tint grows toward the top right ----
  el('rect', { class: 'cell-0', x: X0, y: MY, width: MX - X0, height: Y1 - MY }, svg);
  el('rect', { class: 'cell-1', x: X0, y: Y0, width: MX - X0, height: MY - Y0 }, svg);
  el('rect', { class: 'cell-1', x: MX, y: MY, width: X1 - MX, height: Y1 - MY }, svg);
  el('rect', { class: 'cell-2', x: MX, y: Y0, width: X1 - MX, height: MY - Y0 }, svg);
  el('line', { class: 'mid', x1: MX, y1: Y0, x2: MX, y2: Y1 }, svg);
  el('line', { class: 'mid', x1: X0, y1: MY, x2: X1, y2: MY }, svg);

  el('text', { class: 't-quad', x: X0 + 12, y: Y0 + 22 }, svg, 'Changes any layer, but must restart');
  el('text', { class: 't-quad is-goal end-anchor', x: X1 - 12, y: Y0 + 22 }, svg, 'Changes any layer, live');
  el('text', { class: 't-quad', x: X0 + 12, y: Y1 - 12 }, svg, 'Tuned by hand, then restart');
  el('text', { class: 't-quad end-anchor', x: X1 - 12, y: Y1 - 12 }, svg, 'Live, but only preset knobs');

  // ---- axes ----
  el('path', { class: 'axis', d: 'M' + X0 + ' ' + (Y0 - 8) + ' V' + Y1 + ' H' + (X1 + 8) }, svg);
  el('path', { class: 'axis-head', d: 'M' + X0 + ' ' + (Y0 - 18) + ' l-5 11 h10 z' }, svg);
  el('path', { class: 'axis-head', d: 'M' + (X1 + 18) + ' ' + Y1 + ' l-11 -5 v10 z' }, svg);
  el('text', { class: 't-axis', transform: 'translate(' + (X0 - 14) + ' ' + MY + ') rotate(-90)' }, svg,
     'What the agent can change');
  el('text', { class: 't-axis', x: MX, y: Y1 + 26 }, svg, 'How a change reaches users');

  // ---- icons ----
  function stackIcon(g, x, y, filled) {            // four layers; filled = which ones the agent may change
    for (var i = 0; i < 4; i++) {
      el('rect', { class: 'ic-bar' + (filled.indexOf(i) >= 0 ? ' full' : ''), x: x, y: y + i * 8, width: 28, height: 5.5, rx: 1.5 }, g);
    }
  }
  function streamIcon(g, x, y, live, id) {         // tokens leaving the engine: stopped, or flowing
    el('rect', { class: 'ic-pipe', x: x, y: y, width: 46, height: 16, rx: 8 }, g);
    if (live) {
      var clip = el('clipPath', { id: id }, g);
      el('rect', { x: x + 3, y: y, width: 40, height: 16 }, clip);
      var c = el('g', { 'clip-path': 'url(#' + id + ')' }, g);
      var f = el('g', { class: 'ic-flow' }, c);
      for (var i = -1; i < 5; i++) el('circle', { class: 'ic-tok', cx: x + 7.5 + i * 9, cy: y + 8, r: 2.6 }, f);
    } else {
      el('circle', { class: 'ic-tok stopped', cx: x + 9, cy: y + 8, r: 2.6 }, g);
      el('circle', { class: 'ic-tok stopped', cx: x + 37, cy: y + 8, r: 2.6 }, g);
      el('rect', { class: 'ic-pause', x: x + 19, y: y + 3.5, width: 3, height: 9, rx: .8 }, g);
      el('rect', { class: 'ic-pause', x: x + 24.5, y: y + 3.5, width: 3, height: 9, rx: .8 }, g);
    }
  }

  var ends = {};
  // y = 1: full stack
  ends.y1 = el('g', { class: 'end' }, svg);
  stackIcon(ends.y1, 12, Y0 + 2, [0, 1, 2, 3]);
  el('text', { class: 't-end', x: 48, y: Y0 + 21 }, ends.y1, 'Any layer');
  el('text', { class: 't-sub', x: 12, y: Y0 + 52 }, ends.y1, 'scheduler, memory,');
  el('text', { class: 't-sub', x: 12, y: Y0 + 67 }, ends.y1, 'kernels, model');
  // y = 0: restricted
  ends.y0 = el('g', { class: 'end' }, svg);
  stackIcon(ends.y0, 12, Y1 - 78, [1]);
  el('text', { class: 't-end', x: 48, y: Y1 - 59 }, ends.y0, 'Preset knobs');
  el('text', { class: 't-sub', x: 12, y: Y1 - 28 }, ends.y0, 'one layer, or a fixed');
  el('text', { class: 't-sub', x: 12, y: Y1 - 13 }, ends.y0, 'set of knobs');
  // x = 0: offline
  ends.x0 = el('g', { class: 'end' }, svg);
  streamIcon(ends.x0, X0, Y1 + 14, false);
  el('text', { class: 't-end', x: X0 + 54, y: Y1 + 27 }, ends.x0, 'Restart to apply');
  el('text', { class: 't-sub', x: X0, y: Y1 + 50 }, ends.x0, 'tested offline, then');
  el('text', { class: 't-sub', x: X0, y: Y1 + 65 }, ends.x0, 'the server restarts');
  // x = 1: online
  ends.x1 = el('g', { class: 'end' }, svg);
  streamIcon(ends.x1, X1 - 46, Y1 + 14, true, 'clip-live');
  el('text', { class: 't-end end-anchor', x: X1 - 54, y: Y1 + 27 }, ends.x1, 'Live, no restart');
  el('text', { class: 't-sub end-anchor', x: X1, y: Y1 + 50 }, ends.x1, 'applied on live traffic;');
  el('text', { class: 't-sub end-anchor', x: X1, y: Y1 + 65 }, ends.x1, 'no restart, no dropped request');

  Array.prototype.slice.call(svg.childNodes).forEach(function (n) { stage(0, n); });

  // ---- guides, shift arrow, points ----
  var gx = el('line', { class: 'guide' }, svg), gy = el('line', { class: 'guide' }, svg);
  var shift = el('path', { class: 'shift' }, svg);
  var head = el('path', { class: 'shift-head' }, svg);

  var byId = {}, goal;
  POINTS.forEach(function (p) { byId[p.id] = p; if (p.goal) goal = p; });

  function drawShift(from, strong, t) {           // t in 0..1: how far the arrow has travelled
    if (t == null) t = 1;
    var ax = px(from), ay = py(from), bx = px(goal), by = py(goal);
    var dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1, ux = dx / len, uy = dy / len;
    var sx = ax + ux * 13, sy = ay + uy * 13;
    var full = len - 31, d = Math.max(12, full * t);   // start to tip
    var tx = sx + ux * d, ty = sy + uy * d;            // arrow tip
    var ex = tx - ux * 11, ey = ty - uy * 11;
    shift.setAttribute('d', 'M' + sx + ' ' + sy + ' L' + ex + ' ' + ey);
    head.setAttribute('d', 'M' + tx + ' ' + ty +
      ' L' + (ex - uy * 5.5) + ' ' + (ey + ux * 5.5) + ' L' + (ex + uy * 5.5) + ' ' + (ey - ux * 5.5) + ' Z');
    shift.classList.toggle('strong', !!strong);
    head.classList.toggle('strong', !!strong);
  }

  POINTS.forEach(function (p) {
    var x = px(p), y = py(p), left = (p.left || p.x > .72) && !p.goal;
    var g = el('g', { class: 'pt' + (p.goal ? ' is-goal lit' : '') + (p.old ? ' is-old' : ''),
                      tabindex: 0, role: 'button', 'aria-label': p.title + '. ' + p.text }, svg);
    stage(STAGE[p.id] || 0, g);
    el('circle', { class: 'hit', cx: x, cy: y, r: 17 }, g);
    el('circle', { class: 'ring', cx: x, cy: y, r: p.goal ? 14 : 8 }, g);
    el('circle', { class: 'dot', cx: x, cy: y, r: p.goal ? 8 : 5.5 }, g);
    var t = el('text', { class: 'name', x: x + (left ? -11 : (p.goal ? 21 : 11)), y: y + (p.goal ? 5.5 : 4.5) }, g, p.name);
    if (left) t.setAttribute('text-anchor', 'end');
    p.node = g;

    g.addEventListener('mouseenter', function () { show(p); });
    g.addEventListener('mouseleave', function (e) {
      var to = e.relatedTarget; if (to && to.closest && to.closest('.panel')) return;   // heading for the link
      show(pinned); });
    g.addEventListener('focus', function () { show(p); });
    g.addEventListener('blur', function () { show(pinned); });
    g.addEventListener('click', function (e) { e.stopPropagation(); pinned = pinned === p ? null : p; show(pinned || p); });
    g.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); g.dispatchEvent(new MouseEvent('click')); }
    });
  });

  // ---- detail panel under the plot ----
  var tip = document.getElementById('tip'), hint = document.getElementById('hint');
  tip.parentNode.addEventListener('mouseleave', function () { show(pinned); });
  var pinned = null;

  function esc(s) { return s.replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); }

  function show(p) {
    POINTS.forEach(function (q) { q.node.classList.toggle('on', q === p); });
    svg.classList.toggle('plot-idle', !p);
    svg.classList.toggle('plot-busy', !!p);
    ends.x0.classList.toggle('on', !!p && p.x < .5);
    ends.x1.classList.toggle('on', !!p && p.x >= .5);
    ends.y0.classList.toggle('on', !!p && p.y < .5);
    ends.y1.classList.toggle('on', !!p && p.y >= .5);
    gx.classList.toggle('on', !!p); gy.classList.toggle('on', !!p);

    if (!p) { tip.hidden = true; hint.hidden = false; drawShift(byId.trad, false); return; }

    var x = px(p), y = py(p);
    gx.setAttribute('x1', x); gx.setAttribute('x2', x); gx.setAttribute('y1', y + 9); gx.setAttribute('y2', Y1);
    gy.setAttribute('x1', X0); gy.setAttribute('x2', x - 9); gy.setAttribute('y1', y); gy.setAttribute('y2', y);
    drawShift(p.goal ? byId.trad : p, true);

    var gap = GAP[(p.x >= .5 ? '1' : '0') + (p.y >= .5 ? '1' : '0')];
    tip.innerHTML =
      '<div><h3>' + esc(p.title) + '</h3><p class="src">' + esc(p.src) + '</p>' +
        (p.url ? '<p class="src"><a href="' + esc(p.url) + '" target="_blank" rel="noopener">' + esc(p.url.replace(/^https?:\/\//, '')) + '</a></p>' : '') + '</div>' +
      '<dl><dt>A change reaches users</dt><dd>' + (p.x >= .5 ? 'Live, no restart' : 'After a restart') + '</dd>' +
      '<dt>Agent can change</dt><dd>' + (p.y >= .5 ? 'Any layer' : 'Preset knobs') + '</dd></dl>' +
      '<div><p>' + esc(p.text) + '</p>' +
      (gap ? '<p class="gap"><b>' + gap[0] + ':</b> ' + gap[1] + '</p>'
           : '<p class="gap"><b>Addresses both:</b> any layer can change, and the change reaches live traffic without a restart.</p>') + '</div>';
    tip.hidden = false; hint.hidden = true;
  }

  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') { pinned = null; show(null); } });
  svg.addEventListener('click', function () { pinned = null; show(null); });

  show(null);

  // ---- motion: the two groups that each solve half, then HLSE crossing to the corner that solves both ----
  var LINES = [
    [0, 'Two questions: what can the agent change, and how does a change reach users?'],
    [2.5, 'These agents can change any layer, but users get the result only after a restart.'],
    [6, 'These reach live traffic, but only through a fixed set of knobs.'],
    [9.5, 'HLSE does both: any layer can change, live.']
  ], PLAIN = hint.textContent;
  var pipe = ends.x0.querySelectorAll('.stopped');
  svg.querySelectorAll('.ic-flow').forEach(function (f) { f.classList.add('go'); });
  var player = playFigure({
    el: svg, length: 13, button: document.getElementById('replay'),
    draw: function (t, T) {
      var k = t < 2.5 ? 0 : t < 6 ? 1 : t < 9.5 ? 2 : 3;
      POINTS.forEach(function (p) {
        var lit = p.goal ? k === 3 : k === 0 || k === 3 || (k === 1 && p.x < .5 && p.y > .5) || (k === 2 && p.x > .5 && p.y < .5);
        p.node.classList.toggle('dim', !lit); p.node.classList.toggle('pick', lit && (k === 1 || k === 2));
      });
      svg.querySelectorAll('.t-quad').forEach(function (n, i) { n.classList.toggle('lit', i === [-1, 0, 3, 1][k]); });
      ends.x0.classList.toggle('on', k === 1); ends.y1.classList.toggle('on', k === 1 || k === 3);
      ends.y0.classList.toggle('on', k === 2); ends.x1.classList.toggle('on', k === 2 || k === 3);
      var go = ease(part(t, 9.7, 11.4));
      shift.style.opacity = head.style.opacity = k === 3 ? .9 : 0;
      drawShift(byId.trad, false, go);
      goal.node.classList.toggle('lit', go === 1); goal.node.classList.toggle('go', go === 1);
      // the stopped stream: a token runs up to the pause sign and goes no further
      pipe[0].style.transform = 'translateX(' + 5 * Math.min(1, (T % 1.6) / .5) + 'px)';
      if (hint.textContent !== LINES[k][1]) hint.textContent = LINES[k][1];
    }
  });
  // a reader pointing at a system takes over; the story goes on when they leave
  var showPoint = show;
  show = function (p) {
    player.hold(!!p || !!pinned);
    if (p) { POINTS.forEach(function (q) { q.node.classList.remove('dim', 'pick'); }); shift.style.opacity = head.style.opacity = ''; goal.node.classList.add('lit'); }
    showPoint(p);
    if (!p) player.seek(player.time);
  };
})();
