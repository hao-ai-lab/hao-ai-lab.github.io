/* Figure 11, the simple version: before and after, one workload at a time.
   Numbers are Rev 0 and the live-tuned end from Table 2. The bar only slides between the two measured values. */
(function () {
  'use strict';
  var ROWS = [
    { name: 'RL rollouts', what: 'Time for one round', from: 154.17, to: 71.52, max: 154.17, show: function (v) { return Math.round(v) + ' s'; }, gain: '54%', note: 'less time' },
    { name: 'Desktop agents', what: 'Requests finished per second', from: 160.28, to: 184.35, max: 184.35, show: function (v) { return Math.round(v); }, gain: '15%', note: 'more requests' },
    { name: 'Coding assistant', what: 'Requests that meet the latency target', from: .49, to: 11.86, max: 11.86, show: function (v) { return v.toFixed(1) + '%'; }, gain: '24×', note: 'more on time' }];
  var EACH = 3.4, FIRST = .8, box = document.getElementById('rows');
  ROWS.forEach(function (r) {
    var d = document.createElement('div'); d.className = 'row';
    d.innerHTML = '<div><div class="name">' + r.name + '</div><div class="soft">' + r.what + '</div></div><div class="bars"><div class="bar"><span class="soft">Before</span><div class="track"><div class="fill"></div><span class="val"></span></div></div>' +
      '<div class="bar after"><span>After</span><div class="track"><div class="fill"></div><span class="val"></span></div></div></div><div class="gain"><b>' + r.gain + '</b>' + r.note + '</div>';
    box.appendChild(d); r.fill = d.querySelectorAll('.fill'); r.val = d.querySelectorAll('.val'); r.box = d.querySelector('.gain');
    set(r, 0, r.from);
  });
  function set(r, i, v) { r.fill[i].style.width = 'calc((100% - 62px) * ' + v / r.max + ')'; r.val[i].textContent = r.show(v); }
  playFigure({
    el: document.getElementById('fig'), length: FIRST + EACH * 3, button: document.getElementById('play'),
    draw: function (t) {
      ROWS.forEach(function (r, i) { var a = FIRST + i * EACH, k = ease(part(t, a, a + 1.8)); set(r, 1, r.from + (r.to - r.from) * k); r.box.style.opacity = .15 + .85 * part(t, a + 1.5, a + 2.1); });
    }
  });
})();
