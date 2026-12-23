/* Shared playback for the HLSE figures.

   The rule: the picture is complete from the first frame, and the motion shows what the system
   does, not the drawing appearing. Every figure plays once while it is on screen and stops on
   its last frame. Off screen it waits. One button pauses it, and replays it at the end.

     playFigure({ el, length, draw, button, rest, on })
       el      element that must be on screen for the figure to play
       length  seconds until it stops
       draw    draw(t, T): t is the time in this run, T never goes back (for steady streams)
       button  the Pause / Play / Replay button
       rest    time of the frame shown with "reduce motion" or ?static=1 (default: the end)
       on      on(running), for figures that also run their own timers
       hands   element with the figure's own controls: using one stops the story, the button starts it over
       from    from(): where Replay starts (default 0); Play then also goes on from where the reader left off
       until   until(): where this run stops (default: length), for figures whose parts can play alone
     returns { pause, play, seek, hold(bool), time }

   ?t=3.5 draws that moment and stops, for checking and for exporting frames. */
(function () {
  'use strict';
  var Q = new URLSearchParams(location.search);
  var still = Q.get('static') === '1' || matchMedia('(prefers-reduced-motion: reduce)').matches;

  window.playFigure = function (o) {
    var t = 0, T = 0, last = 0, raf = 0, seen = false, wants = !still && !Q.has('t'), held = false, running = false, taken = false, done = still, END = o.length - .001;
    var rest = o.rest == null ? END : o.rest, b = o.button;
    if (Q.has('t')) t = T = +Q.get('t'); else if (still) t = T = rest;
    function label() {
      if (!b) return;
      var s = wants ? 'Pause' : done ? 'Replay' : 'Play';
      b.textContent = s;
      b.setAttribute('aria-label', s + ' the animation');
    }
    function tick(now) {
      var d = Math.max(0, Math.min(.1, (now - last) / 1000));   // a first frame can carry an earlier time
      last = now; T += d; t += d;
      var stop = o.until ? Math.min(END, o.until() - .001) : END;
      if (t >= stop) { t = stop; o.draw(t, T); done = true; wants = false; label(); sync(); return; }
      o.draw(t, T);
      if (running) raf = requestAnimationFrame(tick);
    }
    function freeze(stop) {                            // CSS and SVG animations inside the figure stop with it
      o.el.getAnimations({ subtree: true }).forEach(function (n) { if (stop) n.pause(); else if (n.playState === 'paused') n.play(); });
      var svgs = [].slice.call(o.el.querySelectorAll('svg')).concat(o.el.pauseAnimations ? [o.el] : []);
      svgs.forEach(function (n) { if (stop) n.pauseAnimations(); else n.unpauseAnimations(); });
    }
    function sync() {
      var go = wants && seen && !held && !document.hidden;
      if (go === running) return;
      running = go; cancelAnimationFrame(raf);
      if (go) { last = performance.now(); raf = requestAnimationFrame(tick); }
      if (o.on) o.on(go);
      if (go || (!held && !taken)) freeze(!go);
    }
    var me = {
      get time() { return t; }, get running() { return running; },
      pause: function () { wants = false; label(); sync(); },
      play: function () { if (done) { done = false; t = o.from ? o.from() : 0; o.draw(t, T); } wants = true; label(); sync(); },
      // while a reader points at something the story waits; after the end, letting go brings the last frame back
      hold: function (v) { held = v; if (!v && done && t < END) { t = END; o.draw(t, T); } sync(); },
      seek: function (v) { t = v; if (!held && v < END) { done = false; label(); } o.draw(t, T); }
    };
    if (b) { b.hidden = Q.get('static') === '1'; b.onclick = function () { if (wants) me.pause(); else me.play(); }; }
    if (o.hands) {
      var take = function (e) { if (e.isTrusted && !(b && b.contains(e.target)) && e.target.closest('button,input,select,[role=button]')) { taken = true; me.pause(); if (!running) freeze(false); } };
      o.hands.addEventListener('click', take, true); o.hands.addEventListener('input', take, true);
      var press = b.onclick; b.onclick = function () { if (taken && !wants) { taken = false; if (!o.from) me.seek(0); } press(); };
    }
    label(); o.draw(t, T);
    new IntersectionObserver(function (es) {
      var e = es[es.length - 1], H = (e.rootBounds || { height: innerHeight }).height;
      // a third of the figure, or a third of the screen when the figure is taller than that
      seen = e.isIntersecting && (e.intersectionRatio >= .33 || e.intersectionRect.height >= .33 * H);
      sync();
    }, { threshold: [0, .05, .1, .15, .2, .25, .3, .34, .4, .5] }).observe(o.el);
    document.addEventListener('visibilitychange', sync);
    return me;
  };

  /* a story as a list of [second, what happens]; use as draw */
  window.cues = function (list) {
    var next = 0, was = -1;
    return function (t) {
      if (t < was) next = 0;
      was = t;
      while (next < list.length && list[next][0] <= t) list[next++][1]();
    };
  };

  /* keep el as tall as its tallest state, so a playing figure never moves the text below it.
     visit(measure) must put the figure in each state and call measure() */
  window.steady = function (el, visit) {
    var width = 0;
    function fit() {
      if (el.clientWidth === width || !el.clientWidth) return;
      width = el.clientWidth; var h = 0; el.style.minHeight = '';
      visit(function () { h = Math.max(h, el.getBoundingClientRect().height); });
      el.style.minHeight = Math.ceil(h) + 'px';
    }
    fit(); new ResizeObserver(fit).observe(el);
  };

  /* easing and spans: part(t, 2, 3) runs 0 to 1 between second 2 and second 3 */
  window.part = function (t, a, b) { return Math.max(0, Math.min(1, (t - a) / (b - a))); };
  window.ease = function (p) { return p * p * (3 - 2 * p); };

  /* tokens moving along a path at a steady pace; call the result with (T, opacity, fill) */
  window.stream = function (parent, d, n, period, r, fill) {
    var NS = 'http://www.w3.org/2000/svg', p = document.createElementNS(NS, 'path'), dots = [];
    p.setAttribute('d', d); var L = p.getTotalLength();
    for (var i = 0; i < n; i++) {
      var c = document.createElementNS(NS, 'circle');
      c.setAttribute('r', r); c.style.fill = fill; c.style.pointerEvents = 'none'; parent.appendChild(c); dots.push(c);
    }
    return function (T, alpha, color) {
      dots.forEach(function (c, i) {
        var u = (T / period + i / n) % 1, q = p.getPointAtLength(u * L);
        c.setAttribute('cx', q.x); c.setAttribute('cy', q.y);
        c.style.opacity = (alpha == null ? 1 : alpha) * Math.min(1, u * 8, (1 - u) * 8);
        if (color) c.style.fill = color;
      });
    };
  };
})();
