+++
title = "HLSE: Humanity's Last Serving Engine"
date = 2026-12-21T00:00:00-08:00
authors = ["Hao AI Lab"]
author = "Hao AI Lab"
ShowReadingTime = true
authorOnNewLine = true
ShowToc = true
TocOpen = false
draft = false
math = true
contentClass = "post-content-justified"
summary = "We built Humanity's Last Serving Engine (HLSE), an LLM inference engine that is agent-native to recursively improve itself in production time."

[cover]
    image = "img/cover-light.png"
    darkImage = "img/cover-dark.png"
    alt = "HLSE: Humanity's Last Serving Engine — A Serving Engine That Improves Itself in Production"
    relative = true
    hiddenInSingle = true

[socialIcons]
  [[socialIcons.icon]]
    name = "twitter"
    url = "https://twitter.com/haoailab"
  [[socialIcons.icon]]
    name = "github"
    url = "https://github.com/hao-ai-lab/hlse"
+++

<style>
/* TL;DR callout */
.hlse-tldr {
  margin: 1.25rem 0 1.75rem;
  padding: 1.15rem 1.35rem;
  border-radius: 10px;
  background: #f6f5fc;
  border: 1px solid #d9d3f4;
  border-left: 4px solid #5b45c9;
}
body.dark .hlse-tldr {
  background: rgba(39, 35, 69, 0.55);
  border-color: #3d3670;
  border-left-color: #a594ff;
}
.hlse-tldr-label {
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #5b45c9;
  margin-bottom: 0.55rem;
}
body.dark .hlse-tldr-label { color: #a594ff; }
.hlse-tldr p { margin: 0.65rem 0; }
.hlse-tldr p:last-child { margin-bottom: 0; }

/* Interactive Note Tooltips (hover on desktop, tap/click on mobile) */
.hlse-fn-wrap {
  position: relative;
  display: inline-block;
  line-height: 1;
  vertical-align: baseline;
}
.hlse-fn-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  vertical-align: super;
  font-family: inherit;
  font-size: 0.72em;
  font-weight: 700;
  line-height: 1;
  min-width: 1.55em;
  height: 1.55em;
  padding: 0 4px;
  margin-left: 2px;
  border-radius: 4px;
  cursor: pointer;
  color: #5b45c9;
  background: rgba(91, 69, 201, 0.11);
  border: 1px solid rgba(91, 69, 201, 0.28);
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
  touch-action: manipulation;
}
body.dark .hlse-fn-btn {
  color: #a594ff;
  background: rgba(165, 148, 255, 0.16);
  border-color: rgba(165, 148, 255, 0.36);
}
.hlse-fn-wrap:hover .hlse-fn-btn,
.hlse-fn-wrap.is-open .hlse-fn-btn,
.hlse-fn-btn:focus-visible {
  background: #5b45c9;
  color: #ffffff;
  border-color: #5b45c9;
  outline: none;
}
body.dark .hlse-fn-wrap:hover .hlse-fn-btn,
body.dark .hlse-fn-wrap.is-open .hlse-fn-btn,
body.dark .hlse-fn-btn:focus-visible {
  background: #a594ff;
  color: #16171a;
  border-color: #a594ff;
}
.hlse-tooltip {
  position: absolute;
  left: 50%;
  bottom: calc(100% + 9px);
  transform: translateX(-50%);
  width: max-content;
  max-width: min(360px, calc(100vw - 24px));
  min-width: 200px;
  padding: 11px 13px;
  border-radius: 9px;
  z-index: 10001;
  background: #0f172a;
  color: #f8fafc;
  border: 1px solid #334155;
  box-shadow: 0 12px 28px rgba(15, 23, 42, 0.28);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 13.5px;
  line-height: 1.5;
  font-weight: 400;
  font-style: normal;
  text-align: left;
  white-space: normal;
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
  transition: opacity 0.14s ease, visibility 0.14s ease;
}
body.dark .hlse-tooltip {
  background: #1e293b;
  color: #f1f5f9;
  border-color: #475569;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
}
.hlse-tooltip.hlse-tip-below {
  bottom: auto;
  top: calc(100% + 9px);
}
/* Invisible hover bridge so moving the cursor from trigger to tooltip never closes it */
.hlse-tooltip::before {
  content: "";
  position: absolute;
  left: -8px;
  right: -8px;
  top: 100%;
  height: 14px;
}
.hlse-tooltip.hlse-tip-below::before {
  top: auto;
  bottom: 100%;
}
.hlse-fn-wrap.is-hover > .hlse-tooltip,
.hlse-fn-wrap.is-open > .hlse-tooltip,
.hlse-fn-wrap:focus-within > .hlse-tooltip {
  opacity: 1;
  visibility: visible;
  pointer-events: auto;
}
.hlse-tip-fn-label {
  display: block;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #a594ff;
  margin-bottom: 4px;
}
.hlse-tooltip a {
  color: #c4b5fd;
  text-decoration: underline;
  text-underline-offset: 2px;
}
.hlse-tooltip a:hover {
  color: #ffffff;
}

/* Distinct Reference Citation Tooltips (blue bracketed superscript, separate from violet Note pills) */
.hlse-ref-wrap {
  position: relative;
  display: inline-block;
  line-height: 1;
  vertical-align: baseline;
}
.hlse-ref-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  vertical-align: super;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.74em;
  font-weight: 600;
  line-height: 1;
  padding: 1px 3px;
  margin-left: 1px;
  border: 0;
  border-radius: 4px;
  background: transparent;
  color: #2563eb;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease;
  touch-action: manipulation;
}
body.dark .hlse-ref-btn { color: #60a5fa; }
.hlse-ref-wrap:hover .hlse-ref-btn,
.hlse-ref-wrap.is-open .hlse-ref-btn,
.hlse-ref-btn:focus-visible {
  background: rgba(37, 99, 235, 0.14);
  color: #1d4ed8;
  outline: none;
}
body.dark .hlse-ref-wrap:hover .hlse-ref-btn,
body.dark .hlse-ref-wrap.is-open .hlse-ref-btn,
body.dark .hlse-ref-btn:focus-visible {
  background: rgba(96, 165, 250, 0.2);
  color: #93c5fd;
}
.hlse-ref-wrap.is-hover > .hlse-tooltip,
.hlse-ref-wrap.is-open > .hlse-tooltip,
.hlse-ref-wrap:focus-within > .hlse-tooltip {
  opacity: 1;
  visibility: visible;
  pointer-events: auto;
}
.hlse-ref-wrap > .hlse-tooltip {
  border-left: 3px solid #3b82f6;
}
.hlse-tip-title {
  display: block;
  font-weight: 700;
  color: #ffffff;
  margin-bottom: 3px;
}
.hlse-tip-meta {
  display: block;
  font-size: 12px;
  color: #cbd5e1;
  margin-bottom: 6px;
}
.hlse-tip-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  font-weight: 600;
  color: #60a5fa !important;
  text-decoration: none !important;
}
.hlse-tip-link:hover {
  color: #93c5fd !important;
  text-decoration: underline !important;
}

/* TBD callout box & inline badge */
.hlse-tbd-inline {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 5px;
  font-size: 0.88em;
  font-weight: 600;
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #fcd34d;
}
body.dark .hlse-tbd-inline {
  background: rgba(180, 83, 9, 0.25);
  color: #fcd34d;
  border-color: rgba(252, 211, 77, 0.4);
}
.hlse-tbd-box {
  margin: 1.25rem 0 1.5rem;
  padding: 1rem 1.25rem;
  border-radius: 10px;
  background: #fffbeb;
  border: 1.5px dashed #f59e0b;
  color: #78350f;
}
body.dark .hlse-tbd-box {
  background: rgba(120, 53, 15, 0.22);
  border-color: #d97706;
  color: #fde68a;
}
.hlse-tbd-box h4 {
  margin: 0 0 0.4rem;
  font-size: 0.98rem;
  color: #b45309;
}
body.dark .hlse-tbd-box h4 { color: #fbbf24; }
.hlse-tbd-box p { margin: 0; font-size: 0.93rem; }

/* Collapsible deep-dive details */
details.hlse-details {
  margin: 16px 0 20px; padding: 0; border-radius: 10px; overflow: hidden;
  background: #f8fafc; border: 1px solid #e2e8f0;
}
body.dark details.hlse-details {
  background: rgba(30, 41, 59, 0.65); border-color: #334155;
}
details.hlse-details summary {
  list-style: none; display: flex; align-items: center; gap: 10px;
  padding: 13px 18px; cursor: pointer; font-weight: 600; color: #0f172a;
  user-select: none;
}
details.hlse-details summary::-webkit-details-marker { display: none; }
details.hlse-details summary::before {
  content: ""; display: inline-block; flex-shrink: 0;
  width: 7px; height: 7px;
  border-right: 2px solid #64748b; border-bottom: 2px solid #64748b;
  transform: rotate(-45deg); transition: transform 0.18s ease;
  margin-right: 2px;
}
details.hlse-details[open] summary::before { transform: rotate(45deg); }
details.hlse-details[open] summary { border-bottom: 1px solid #e2e8f0; }
body.dark details.hlse-details summary { color: #f1f5f9; }
body.dark details.hlse-details summary::before { border-color: #94a3b8; }
body.dark details.hlse-details[open] summary { border-bottom-color: #334155; }
details.hlse-details > *:not(summary) { padding: 0 18px; }
details.hlse-details > p:first-of-type, details.hlse-details > ul:first-of-type { margin-top: 14px; }
details.hlse-details > *:last-child { margin-bottom: 16px; }

/* Interactive figure container + dev-only view switcher */
.hlse-fig {
  margin: 1.65rem 0 1.85rem;
}
.hlse-fig-bar {
  display: none;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
body.hlse-dev-mode .hlse-fig-bar {
  display: flex;
}
.hlse-fig-tag {
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: #5b45c9;
}
body.dark .hlse-fig-tag { color: #a594ff; }
.hlse-fig-switch {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 3px;
  border-radius: 8px;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
}
body.dark .hlse-fig-switch {
  background: #24262a;
  border-color: #3a3d43;
}
.hlse-fig-switch button {
  cursor: pointer;
  border: 0;
  background: transparent;
  color: #475569;
  font-size: 12px;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 6px;
  transition: background 0.15s ease, color 0.15s ease;
}
.hlse-fig-switch button:hover { color: #0f172a; }
.hlse-fig-switch button[aria-pressed="true"] {
  background: #5b45c9;
  color: #ffffff;
}
body.dark .hlse-fig-switch button { color: #9a9fa8; }
body.dark .hlse-fig-switch button:hover { color: #f1f5f9; }
body.dark .hlse-fig-switch button[aria-pressed="true"] {
  background: #a594ff;
  color: #16171a;
}
.hlse-fig-frame-wrap {
  position: relative;
  width: 100%;
  border: 0;
  border-radius: 0;
  background: transparent;
}
body.dark .hlse-fig-frame-wrap {
  border-color: transparent;
  background: transparent;
}
.hlse-fig-frame-wrap iframe {
  display: block;
  width: 100%;
  border: 0;
  background: transparent;
}
.post-content .hlse-fig figcaption, .hlse-fig figcaption {
  font-size: 15.5px;
  font-weight: 400 !important;
  color: #64748b;
  text-align: left;
  margin-top: 0.5rem;
  line-height: 1.5;
}
body.dark .post-content .hlse-fig figcaption, body.dark .hlse-fig figcaption {
  color: #9a9fa8;
}

/* Publication-grade Table 1 benchmark grid */
.hlse-bench-wrap {
  margin: 1.5rem 0 1.75rem;
  overflow-x: auto;
}
.hlse-bench-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
  line-height: 1.35;
  font-variant-numeric: tabular-nums;
  background: transparent;
}
.hlse-bench-table th {
  text-align: left;
  padding: 10px 12px;
  font-size: 12.5px;
  font-weight: 700;
  color: #475569;
  border-bottom: 1.5px solid #cbd5e1;
  white-space: nowrap;
}
body.dark .hlse-bench-table th {
  color: #9a9fa8;
  border-bottom-color: #474b54;
}
.hlse-bench-table th.num, .hlse-bench-table td.num { text-align: right; }
.hlse-bench-table th .th-sub {
  display: block; font-size: 11px; font-weight: 500; opacity: 0.78; margin-top: 1px;
}
.hlse-bench-table td {
  padding: 11px 12px;
  border-bottom: 1px solid #e2e8f0;
  vertical-align: middle;
}
body.dark .hlse-bench-table td { border-bottom-color: #32353c; }
.hlse-bench-table tbody tr:hover { background: rgba(91, 69, 201, 0.04); }
body.dark .hlse-bench-table tbody tr:hover { background: rgba(165, 148, 255, 0.05); }
.hlse-m-name { display: block; font-weight: 700; color: #1c1e24; font-size: 14.5px; }
body.dark .hlse-m-name { color: #e6e7ea; }
.hlse-m-meta { display: block; font-size: 12px; color: #646a75; margin-top: 2px; }
body.dark .hlse-m-meta { color: #9a9fa8; }
.hlse-v-main { display: inline-flex; align-items: baseline; justify-content: flex-end; gap: 6px; white-space: nowrap; }
.hlse-v-hlse { font-weight: 700; color: #5b45c9; font-size: 14.5px; }
body.dark .hlse-v-hlse { color: #a594ff; }
.hlse-v-pill {
  display: inline-block; padding: 1px 6px; border-radius: 999px;
  font-size: 11.5px; font-weight: 700;
  color: #23785a; background: #e7f3ed; border: 1px solid #b9dfcc;
}
body.dark .hlse-v-pill { color: #5cc79d; background: #16302a; border-color: #24574a; }
.hlse-v-base { display: block; font-size: 12px; color: #646a75; margin-top: 2px; white-space: nowrap; }
body.dark .hlse-v-base { color: #9a9fa8; }
.hlse-range-pill {
  display: inline-block; padding: 3px 9px; border-radius: 999px;
  font-size: 13px; font-weight: 700; white-space: nowrap;
  color: #23785a; background: #e7f3ed; border: 1px solid #b9dfcc;
}
body.dark .hlse-range-pill { color: #5cc79d; background: #16302a; border-color: #24574a; }
.hlse-bench-cap {
  font-size: 15px; color: #808080; text-align: left; margin-top: 8px;
}

/* Clean top-right Copy button attached to native PaperMod BibTeX code block */
.hlse-native-copy-wrap { position: relative; }
.hlse-copy-btn {
  position: absolute; top: 10px; right: 10px; z-index: 3;
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 6px;
  font-size: 12px; font-weight: 600; cursor: pointer;
  border: 1px solid rgba(148, 163, 184, 0.45);
  background: rgba(15, 23, 42, 0.72); color: #f8fafc;
  backdrop-filter: blur(4px);
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
.hlse-copy-btn:hover { background: rgba(30, 41, 59, 0.92); border-color: #94a3b8; }
.hlse-copy-btn.copied {
  background: #059669 !important; color: #ffffff !important; border-color: #059669 !important;
}
</style>

<script>
// Dev mode flag: defaults to false. Enable via ?dev=1,
// window.HLSE_DEV_MODE = true, or localStorage.setItem('hlseDevMode', '1').
window.HLSE_DEV_MODE = window.HLSE_DEV_MODE === true;
(function () {
  if (window.__hlseStoryboardInit) return;
  window.__hlseStoryboardInit = true;

  function isDevMode() {
    if (window.HLSE_DEV_MODE) return true;
    try {
      var q = new URLSearchParams(window.location.search).get('dev');
      if (q === '1' || q === 'true') return true;
      if (q === '0' || q === 'false') return false;
      if (window.localStorage && localStorage.getItem('hlseDevMode') === '1') return true;
    } catch (e) {}
    return false;
  }

  function currentTheme() {
    return document.body.classList.contains('dark') ? 'dark' : 'light';
  }
  function withTheme(rawSrc) {
    if (!rawSrc) return '';
    var cleaned = rawSrc.replace(/([?&])theme=(light|dark)(&|$)/, function (_, p1, _t, p3) {
      return p3 ? p1 : '';
    }).replace(/[?&]$/, '');
    return cleaned + (cleaned.indexOf('?') < 0 ? '?' : '&') + 'theme=' + currentTheme();
  }

  function initFrames() {
    if (isDevMode()) document.body.classList.add('hlse-dev-mode');
    var frames = [].slice.call(document.querySelectorAll('iframe.hlse-interactive-frame'));
    frames.forEach(function (f) {
      var base = f.getAttribute('data-src');
      if (base) f.src = withTheme(base);
    });

    // View-switcher buttons (Cover, Figure 12a, Figure 12b)
    [].slice.call(document.querySelectorAll('.hlse-fig-switch')).forEach(function (sw) {
      var targetId = sw.getAttribute('data-target');
      var frame = document.getElementById(targetId);
      if (!frame) return;
      var btns = [].slice.call(sw.querySelectorAll('button[data-src]'));
      btns.forEach(function (btn) {
        btn.addEventListener('click', function () {
          btns.forEach(function (b) { b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'); });
          var nextSrc = btn.getAttribute('data-src');
          frame.setAttribute('data-src', nextSrc);
          frame.style.height = '';
          frame.src = withTheme(nextSrc);
        });
      });
    });

    // Auto-height resize via live-figure postMessage
    window.addEventListener('message', function (e) {
      if (!e.data || e.data.type !== 'live-figure' || !e.data.height) return;
      frames.forEach(function (f) {
        if (f.contentWindow === e.source) {
          f.style.aspectRatio = 'auto';
          f.style.height = Math.ceil(e.data.height) + 'px';
        }
      });
    });

    // Sync PaperMod light/dark mode toggle to all interactive iframes
    new MutationObserver(function () {
      frames.forEach(function (f) {
        var base = f.getAttribute('data-src');
        if (!base) return;
        var next = withTheme(base);
        if (f.getAttribute('src') !== next) f.src = next;
      });
    }).observe(document.body, { attributes: true, attributeFilter: ['class'] });

    // Interactive Note tooltips: hover (desktop), click/tap (mobile), edge clamping
    function clampTip(wrap) {
      var tip = wrap.querySelector('.hlse-tooltip');
      if (!tip) return;
      tip.classList.remove('hlse-tip-below');
      tip.style.left = '50%';
      tip.style.transform = 'translateX(-50%)';
      var rect = tip.getBoundingClientRect();
      var pad = 12;
      if (rect.top < pad) tip.classList.add('hlse-tip-below');
      var dx = 0;
      if (rect.left < pad) dx = pad - rect.left;
      else if (rect.right > window.innerWidth - pad) dx = (window.innerWidth - pad) - rect.right;
      if (dx !== 0) tip.style.transform = 'translateX(calc(-50% + ' + Math.round(dx) + 'px))';
    }
    function closeAllTips(except) {
      [].slice.call(document.querySelectorAll('.hlse-fn-wrap.is-open, .hlse-ref-wrap.is-open')).forEach(function (w) {
        if (w === except) return;
        w.classList.remove('is-open');
        var b = w.querySelector('.hlse-fn-btn, .hlse-ref-btn');
        if (b) b.setAttribute('aria-expanded', 'false');
      });
    }
    var hoverTimer = null;
    var activeHover = null;
    function setHover(wrap) {
      if (hoverTimer) { clearTimeout(hoverTimer); hoverTimer = null; }
      if (activeHover && activeHover !== wrap) activeHover.classList.remove('is-hover');
      activeHover = wrap;
      if (wrap) {
        wrap.classList.add('is-hover');
        clampTip(wrap);
      }
    }
    [].slice.call(document.querySelectorAll('.hlse-fn-wrap, .hlse-ref-wrap')).forEach(function (wrap) {
      wrap.addEventListener('pointerenter', function (e) {
        if (e.pointerType === 'touch') return;
        setHover(wrap);
      });
      wrap.addEventListener('pointerleave', function (e) {
        if (e.pointerType === 'touch') return;
        if (hoverTimer) clearTimeout(hoverTimer);
        hoverTimer = setTimeout(function () {
          wrap.classList.remove('is-hover');
          if (activeHover === wrap) activeHover = null;
        }, 260);
      });
    });
    document.addEventListener('focusin', function (e) {
      var w = e.target && e.target.closest ? e.target.closest('.hlse-fn-wrap, .hlse-ref-wrap') : null;
      if (w) clampTip(w);
    });
    document.addEventListener('click', function (e) {
      var btn = e.target && e.target.closest ? e.target.closest('.hlse-fn-btn, .hlse-ref-btn') : null;
      if (btn) {
        e.preventDefault();
        var wrap = btn.closest('.hlse-fn-wrap, .hlse-ref-wrap');
        var willOpen = !wrap.classList.contains('is-open');
        closeAllTips(wrap);
        wrap.classList.toggle('is-open', willOpen);
        btn.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
        if (willOpen) clampTip(wrap);
        return;
      }
      if (!e.target || !e.target.closest || !e.target.closest('.hlse-fn-wrap, .hlse-ref-wrap')) {
        closeAllTips(null);
      }
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') closeAllTips(null);
    });

    // Attach BibTeX copy button
    var h = document.getElementById('citation');
    if (h) {
      var el = h.nextElementSibling;
      while (el && el.tagName !== 'DIV' && el.tagName !== 'PRE') el = el.nextElementSibling;
      if (el && !el.querySelector('.hlse-copy-btn')) {
        el.classList.add('hlse-native-copy-wrap');
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'hlse-copy-btn';
        btn.textContent = 'Copy';
        btn.addEventListener('click', function () {
          var code = el.querySelector('code');
          if (!code) return;
          var done = function () {
            btn.classList.add('copied');
            btn.textContent = '✓ Copied';
            setTimeout(function () { btn.classList.remove('copied'); btn.textContent = 'Copy'; }, 1800);
          };
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(code.innerText).then(done);
          }
        });
        el.appendChild(btn);
      }
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initFrames);
  else initFrames();
})();
</script>

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 4px 0 18px;">
  <a href="https://github.com/hao-ai-lab/hlse" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/GitHub-HLSE-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub: HLSE" style="height: 28px; margin: 0;">
  </a>
  <a href="https://x.com/haoailab" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Follow-@haoailab-000000?style=for-the-badge&logo=x&logoColor=white" alt="X: @haoailab" style="height: 28px; margin: 0;">
  </a>
</div>

**TL;DR.** We built **Humanity's Last Serving Engine (HLSE)**, an LLM inference engine that is agent-native to recursively improve itself in production time. HLSE assumes any part of the codebase can be changed on the fly, and allows agents to continuously rewrite and hot-swap components without cold restarts or service interruptions under live production traffic.

Using HLSE, we show that an agent swarm can outperform vLLM and SGLang across four frontier open models by 1.11 ~ 1.43x. Under shifting live traffic across a few different request distributions, agents cut RL rollout makespan by 53.6% and code-completion tail latency by >5x.

More interestingly, as we put a DeepSeek-V4.1-Flash agent to rewrite itself on the HLSE engine that serves its tokens, HLSE gets 1.39 ~ 1.79x faster through 28 hot-updates within ~1.5 hours, without dropping requests or restarting the server.

We believe HLSE is a good first step for self-improving inference stacks.

<figure class="hlse-fig" id="fig-cover-wrap">
  <div class="hlse-fig-bar">
    <span class="hlse-fig-tag">Cover · DeepSeek-V4.1-Flash Self-Optimization</span>
    <div class="hlse-fig-switch" data-target="fig-cover">
      <button type="button" aria-pressed="true" data-src="/blogs/hlse/anim/cover-story/cover.html?v=3">Live story</button>
      <button type="button" aria-pressed="false" data-src="/blogs/hlse/anim/cover-climb/index.html?dev=0">Animated climb</button>
      <button type="button" aria-pressed="false" data-src="/blogs/hlse/anim/deepseek-rsi/index.html?part=trace">With cold-restart projection</button>
    </div>
  </div>
  <div class="hlse-fig-frame-wrap">
    <iframe id="fig-cover" class="hlse-interactive-frame" data-src="/blogs/hlse/anim/cover-story/cover.html?v=3" style="aspect-ratio: 876 / 562;" title="DeepSeek-V4.1-Flash improving its own live HLSE serving engine" loading="eager"></iframe>
  </div>
  <figcaption><strong>Cover.</strong> DeepSeek-V4.1-Flash rewriting its own live HLSE serving engine over 90 minutes on 4× NVIDIA GB200. The agent achieves <strong>1.39×–1.79×</strong> accepted decode throughput speedup across <code>BS=1</code> to <code>BS=4+</code>.</figcaption>
</figure>

---

## Introduction

Agents have become the primary authors to evolve LLM serving engines. Today, they have shown expert ability to optimize GPU kernels and system code beyond humans<span class="hlse-ref-wrap"><button type="button" class="hlse-ref-btn" aria-expanded="false" aria-label="Reference 1">[1]</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-title">[1] Agent-Assisted SGLang Development: An Initial Exploration</span><span class="hlse-tip-meta">SGLang Team · LMSYS Blog · July 2026</span><a class="hlse-tip-link" href="https://www.lmsys.org/blog/2026-07-02-agent-assisted-sglang-development" target="_blank" rel="noopener noreferrer">Open source ↗</a></span></span><span class="hlse-ref-wrap"><button type="button" class="hlse-ref-btn" aria-expanded="false" aria-label="Reference 2">[2]</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-title">[2] Serving Reflection Beam on vLLM from Day 0</span><span class="hlse-tip-meta">Inferact, Reflection, and NVIDIA · vLLM Blog · October 2026</span><a class="hlse-tip-link" href="https://vllm.ai/blog/2026-10-16-reflection-beam" target="_blank" rel="noopener noreferrer">Open source ↗</a></span></span><span class="hlse-ref-wrap"><button type="button" class="hlse-ref-btn" aria-expanded="false" aria-label="Reference 3">[3]</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-title">[3] Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly</span><span class="hlse-tip-meta">Benjamin Chislett · vLLM Blog · October 2026</span><a class="hlse-tip-link" href="https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel" target="_blank" rel="noopener noreferrer">Open source ↗</a></span></span>. As a result, supporting a continuous agent-driven optimization loop is becoming a first-class requirement of serving engine architecture. During this loop, agents continuously edit the codebase with promising changes, evaluate and profile it against specific workloads, and commit or roll back the change based on the evaluation. Making this loop practical, especially in production, requires the serving engine to run every iteration efficiently and correctly.

But are today's serving engines ready for an agent-native optimization loop? In practice, two structural problems get in the way:

- **Slow iteration:** Every code edit triggers a multi-minute cold restart, bottlenecking fast trial-and-error experimentation.
- **Tradeoff between flexibility and reliability in production:** Live tuning is either restricted to narrow preset knobs or unreliable to apply to a running engine.

We will explain both problems next.

First, **every code change requires a system restart, and the overhead is a huge bottleneck to experimentation.**

Figure 1 shows a concrete example where an agent edits a GPU kernel and validates it end to end by checking that a fixed request matches the baseline logits. Running that *real test* takes only 5 seconds. Yet every such change forces a multi-minute engine restart (~5 min) before the agent can even see the result.

A standalone unit test generally cannot replace this end-to-end check. Even if an isolated kernel passes unit tests, subtle bugs in tensor layouts, quantization scales, or interactions with real model weights often appear only in an end-to-end run. In general, end-to-end validation inside the full engine is the only reliable way to verify that a change preserves outputs.

Some existing mechanisms such as weight cache IPC ([vLLM](https://docs.vllm.ai/en/latest/training/weight_updates/engines/ipc/), [SGLang](https://www.lmsys.org/blog/2026-08-21-sglang-fast-recovery/)) or [NVIDIA Dynamo GMS](https://developer.nvidia.com/blog/nvidia-dynamo-snapshot-fast-startup-for-inference-workloads-on-kubernetes/#optimization_#3_gpu_memory_service) address the weight loading overhead (25%), but the other overheads still remain unignorable. Turning off certain features using eager mode (autotuning 26%, CUDA graph capture 16%) can accelerate restart time, but sacrifices performance.

Using NVIDIA Snapshot and a shadow engine can restart an engine within seconds, but generally requires the code to be frozen. As most short experiments can finish in just a few seconds, restarting the engine takes significantly longer and bottlenecks the frequency of experimentation.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 1 · Empirical Restart Overhead</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/anim/overhead-callouts/overhead-callouts.html?case=nemotron-warm&v=6" style="aspect-ratio: 876 / 322;" title="Overhead of a restart" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 1.</strong> Overhead analysis of an experimentation timeline on Nemotron Super 120B (nvfp4) with 4× GB200.</figcaption>
</figure>

Second, **code change at production time is either too narrow in scope or too risky to apply to a running system.**

An obvious way to support performance tuning in production time is to build such logic directly into the inference engine. For example, if a system wants to dynamically choose the correct P/D ratio by observing traffic changes (e.g. Together's TKCC and Evolving Infra), developers can first implement a narrow tuning logic into the engine, and let an agent or operator adjust preset knobs while observing the live traffic.

However, extending this approach to the full stack by exposing every complex policy (e.g. replacing a GPU kernel, scheduling policy, or KV cache memory layout) through hand-built hooks is expensive to build and maintain (even with the help of a coding agent). In addition, pre-built interfaces can only cover optimizations engineers anticipated in advance. This restricts what the agent can improve during runtime.

Another possibility is to support unrestricted code modification within a running engine and just let agents change it during runtime. It is technically possible in vLLM to use Python's dynamic execution (such as Python's built-in `exec` or monkey-patching) to dynamically load native code within a live worker without pre-built hooks. This way, suppose an agent observes the traffic and figures out a better implementation of a GPU kernel, it can hot-swap the code and apply the optimization immediately.

However, doing this naively without proper safeguards can easily crash production servers or, even worse, introduce silent bugs that degrade production traffic without notice. For example, a faulty kernel patch that triggers an illegal GPU memory access can crash a worker, or a buggy kernel can read the wrong KV cache entries, making the engine keep streaming corrupted outputs without raising an error. Rolling back such a bad change is also hard. The agent will need to identify the affected entries (which might already be hard to identify) and recompute or restore these entries. This kind of rollback can take more time and resources than restarting the system. Existing systems such as RSInfer<span class="hlse-ref-wrap"><button type="button" class="hlse-ref-btn" aria-expanded="false" aria-label="Reference 8">[8]</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-title">[8] RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement</span><span class="hlse-tip-meta">Tianyuan Wu et al. · arXiv:2612.05815 · 2026</span><a class="hlse-tip-link" href="https://arxiv.org/abs/2612.05815" target="_blank" rel="noopener noreferrer">Open source ↗</a></span></span> do not target this online case, because serving live traffic adds active client connections, in-flight requests, and worker crashes that cannot simply wait for an idle engine or a restart.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 2 · Preset Knobs vs. Unrestricted Live Patching</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/knobs-or-patching/index.html" style="aspect-ratio: 900 / 563;" title="Preset knobs vs unrestricted live patching" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 2.</strong> Reliability vs. flexibility in production: preset tuning knobs (left) only reach components with prebuilt hooks, whereas unrestricted live patching (right) lets a faulty kernel corrupt live KV-cache entries that keep poisoning decode output even after code rollback.</figcaption>
</figure>

In short, existing systems cannot combine fast, full-stack edits with uninterrupted live serving. What we need is a serving engine that applies code changes in seconds, catches or isolates bad edits before they affect live outputs, and rolls back cleanly without dropping active requests.

This motivates us to design HLSE.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 3 · Design Space Landscape</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/anim/quadrant/quadrant.html?v=3" style="aspect-ratio: 876 / 655;" title="What agents can change" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 3.</strong> What agents can change (preset knobs vs. full stack) and where they test it (separate test environment vs. live production traffic). Hover or click any system to inspect details.</figcaption>
</figure>

## Overview of HLSE

We realized that all of these limitations come from the same root cause: defining a clear boundary between state and code is hard, so today's engines leave that boundary implicit.<span class="hlse-fn-wrap"><button type="button" class="hlse-fn-btn" aria-expanded="false" aria-label="Show Note 1">1</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-fn-label">Note 1</span>For vLLM and SGLang, keeping everything inside one worker process and one CUDA context is convenient for development, because engineers can ship new models and features without tracking state ownership or cross-component dependencies. The tradeoff is that there are no explicit rules for who owns each piece of state or when it can change, so replacing code either forces a restart or risks corrupting what stays behind.</span></span>

To make this boundary explicit, HLSE splits the serving engine into three layers:

- **Persistent state (data plane):** long-lived state that must survive code updates, including model weights, committed KV caches, and active client connections and request records.
- **Verified core:** a small set of safety-critical control logic that enforces serving invariants, including request lifecycle transitions, KV-cache ownership, batch admission, and distributed commit coordination.
- **Swappable plugins (control plane):** mutable serving logic that agents freely rewrite, including schedulers, request handlers, model runners, and GPU kernels.

HLSE builds and protects this boundary in three steps:

- **Separate mutable logic from long-lived state with explicit ownership.** This makes hot-swapping fast and crash rollback clean, without contaminating the persistent state.
- **Protect shared state with a small formally verified core.** Because swappable code can still introduce logic bugs, the core enforces critical invariants that plugins cannot violate.
- **Shadow-validate new code and swap it safely under live traffic.** Because formal verification cannot cover every GPU kernel or live cutover timing, HLSE tests candidates in isolation first and rolls them out gradually at safe boundaries so production serving keeps flowing.

Below, we expand these three steps to show how our architecture evolves.

## P1. Separate Mutable Logic from Long-Lived State with Explicit Ownership

First, HLSE separates the control plane from the data plane such that mutable code does not own persistent states. Persistent states such as model weights, KV caches, and active requests can survive code crashing and be quickly reused by renewed logic components.<span class="hlse-fn-wrap"><button type="button" class="hlse-fn-btn" aria-expanded="false" aria-label="Show Note 2">2</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-fn-label">Note 2</span>In fact, HLSE borrows the concept of <strong><a href="https://en.wikipedia.org/wiki/Microkernel" target="_blank" rel="noopener noreferrer">"microkernel architecture"</a> from the OS community.</strong> The principle is to separate things by their lifecycle and criticality to the system.</span></span>

**Control plane.** The control plane contains logics such as schedulers, request handlers, and model runners. Each logic is in a separate **plugin**, a replaceable component that can be hot-swapped when an agent proposes a change.

When an agent changes the scheduler code, HLSE installs the updated plugin at the next scheduling step. The new policy takes effect while active requests retain their progress and model weights stay in GPU memory. Usually, the policy takes effect within a second.<span class="hlse-fn-wrap"><button type="button" class="hlse-fn-btn" aria-expanded="false" aria-label="Show Note 3">3</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-fn-label">Note 3</span>If it affects multiple ranks, we apply an algorithm similar to <a href="https://en.wikipedia.org/wiki/Two-phase_commit_protocol" target="_blank" rel="noopener noreferrer">two-phase commit (2PC)</a> to ensure consistency between different ranks.</span></span>

**Data plane.** The data plane holds the persistent states that must outlive an engine worker. In the data plane, a **leader daemon** keeps metadata in CPU memory, such as client connections and active request tokens. If an engine crashes, the daemon uses the persistent request records to resume the request on a replacement engine and continue streaming tokens over the same client connection. On each GPU node, a **storage server** retains model weights and KV caches outside any worker GPU context, so workers can be hot-swapped or restarted without reloading GPU memory.

<details class="hlse-details">
<summary>How the Storage Server stays outside any CUDA context (CUDA VMM &amp; Transfer Server)</summary>
<p><strong>CUDA context isolation.</strong> In standard CUDA applications, device allocations belong to the CUDA context of the process that created them. If a buggy candidate kernel triggers a sticky CUDA error (such as an illegal memory access or a device-side assert), that context is permanently poisoned; restarting the process or shutting down a worker during an upgrade destroys every weight and KV-cache buffer inside it.</p>
<p>CUDA provides <strong>CUDA Virtual Memory Management (VMM)</strong>, which turns GPU memory into file descriptors that can be exported and mapped by other processes without being bound to the CUDA context that created them. In HLSE, the storage server retains those VMM handles without initializing a CUDA context. When a control-plane worker fails, its replacement requests the file descriptors from the storage server and reattaches them directly.</p>
<p><strong>Decoupling transfers from storage.</strong> Retaining VMM handles without a CUDA context keeps the storage server resilient, yet a cluster still needs active CUDA contexts to allocate new device slabs, register host buffers, and execute cross-GPU or cross-node copies (over copy engines, NVLink, NIXL, or Mooncake). Hosting that copy context directly inside the storage server would re-couple it to driver stalls, transfer bugs, or RDMA transport crashes — any fatal copy fault would terminate the node daemon and drop retained handles and open client connections. HLSE instead delegates all device allocations and data transfers to a disposable <strong>transfer server</strong> child process that runs strictly on copy engines and NICs. If a transfer fails, only the child process restarts while the storage server and all physical allocations remain intact.</p>
</details>

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 4 · Two-Plane Separation &amp; Sub-Second Plugin Swap</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/two-planes/index.html?v=2" style="aspect-ratio: 900 / 553;" title="Two-plane architectural separation in HLSE" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 4.</strong> Architectural separation in HLSE (P1). Persistent state lives in the data plane (the leader daemon holding open sockets and request state, and the storage server retaining physical GPU memory handles), while control-plane plugins swap via two-phase commit in under a second without touching weights, KV slabs, or live client streams.</figcaption>
</figure>

**Memory ownership and permission.** To ensure a faulty worker never overwrites committed state in place, HLSE adopts Rust's **ownership model** to track each state and enforce strict access permissions across the stack. On the control plane, each engine owns a private workspace such that ephemeral GPU memory (CUDA Graphs, activations, and kernel scratch) shares the same lifetime as the worker. On the data plane, weights and committed KV caches stay read-only and are managed by the Storage Server.

<details class="hlse-details">
<summary>Hardware-enforced read-only weights, dual-arena KV cache, and guard pages</summary>
<p><em>Model weights.</em> HLSE treats model weights as static, read-only memory. When a worker maps shared weights into its address space via CUDA VMM, it sets their page permissions to read-only using <code>cuMemSetAccess (CU_MEM_ACCESS_FLAGS_PROT_READ)</code>. Because the GPU MMU enforces protection directly (the GPU equivalent of POSIX <code>mprotect(..., PROT_READ)</code>), any buggy kernel that attempts to modify weights immediately triggers a hardware fault (<code>CUDA_ERROR_ILLEGAL_ADDRESS</code>) inside its own CUDA context, leaving the underlying HBM untouched for every other process.</p>
<p><em>KV cache.</em> KV cache grows and shrinks on every decode iteration, yet a faulty kernel must never corrupt previously computed KV blocks. Flipping page permissions with <code>cuMemSetAccess</code> on the hot path is too slow and invalidates captured CUDA graphs.</p>
<p>HLSE solves both constraints by partitioning the KV cache into an <em>immutable arena</em> and a <em>mutable arena</em> inside a single GPU virtual address space. New KV entries are written into the private mutable arena, which holds only the uncommitted tail below the next block boundary. Once an active block fills up (or hits a checkpoint boundary for recurrent/SSM layers), HLSE promotes it via <strong>copy-on-publish</strong>: a small, trusted copy kernel copies the completed block into the immutable arena and updates the block table so subsequent steps read it from the immutable arena. Between the two arenas sits an unmapped <em>guard page</em> so any kernel that accidentally reads or writes past either boundary hits a hardware fault (<code>CUDA_ERROR_ILLEGAL_ADDRESS</code>) instead of silently corrupting outputs.</p>
<p>This separation makes rollback fast and exact. If a newly promoted kernel crashes or degrades outputs mid-generation, every block in the immutable arena is guaranteed clean by hardware: HLSE discards the worker's mutable arena and repoints the block table back to the immutable blocks.</p>
</details>

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 5 · Hardware Read-Only Dual-Arena &amp; GuardPage Traps</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/guard-page/index.html" style="aspect-ratio: 900 / 633;" title="Hardware read-only prefixes and GuardPage traps" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 5.</strong> Hardware read-only dual-arena protection (P1). Active steps write exclusively into private <code>kv_rw</code> before stream-ordered publication into hardware <code>PROT_READ</code> <code>kv_ro</code>. Stray TMA accesses hit the unmapped <code>GuardPage</code> (<code>TRAP #700</code>) instead of silently reading neighbor KV, and illegal writes to shared prefix blocks bounce off <code>PROT_READ</code>.</figcaption>
</figure>

With explicit memory ownership and lifetime, rollback becomes clean without tracking down which KV entries were corrupted. Suppose a newly promoted GPU kernel crashes mid-generation. HLSE can simply kill that worker process, drop its uncommitted workspace, and hand the unfinished request to a healthy worker (or a standby worker).<span class="hlse-fn-wrap"><button type="button" class="hlse-fn-btn" aria-expanded="false" aria-label="Show Note 4">4</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-fn-label">Note 4</span>The daemon keeps a write-ahead log (WAL) so request metadata and information are easy to recover.</span></span>

Separating state from code makes hot-swapping fast and crash recovery clean, but it does not stop a buggy plugin from violating core serving invariants.

## P2: Protect Shared State with a Formally Verified Core

Because HLSE allows agents to modify code across the serving stack, it must prevent arbitrary plugin changes from breaking critical invariants and leaving system state unsound.

HLSE therefore introduces a formally verified **core** that consolidates safety-critical logic in both control-plane and data-plane, and enforces these invariants by construction. The core handles request lifecycle transitions, KV-cache ownership, batch admission, and distributed commit coordination.<span class="hlse-fn-wrap"><button type="button" class="hlse-fn-btn" aria-expanded="false" aria-label="Show Note 5">5</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-fn-label">Note 5</span>Its implementation is verified using Verus for local state invariants and TLA+ (checked with TLAPS) for distributed coordination protocols. Note that agents can still modify the core — just like plugins, core updates are applied through hot-swapping. Changing the core, however, adds higher overhead because it requires re-running full formal verification before the updated core takes effect.</span></span>

For example, a scheduler plugin can propose which requests run next, but it cannot directly dispatch or commit the batch. Instead, the core inspects the proposed batch, checking that the requests fit within the token budget and that every request with unfinished work stays on its current worker group. If these checks pass, the core authorizes the batch to run, and commits the generated tokens only after all required ranks finish and the corresponding request state transition is recorded.

## P3: Test New Code First, and Isolate It If It Breaks

Formal verification cannot cover all logic in the serving stack. Some components depend on semantic and numerical correctness, such as optimized attention and matmul kernels. This limitation is especially important for GPU device code, because device code runs natively on the accelerator and cannot be contained inside a software sandbox (such as WebAssembly). A faulty kernel can therefore corrupt GPU memory, crash the device runtime, or silently produce wrong outputs.

**Shadow Validator.** HLSE introduces a **shadow validator**, a process that checks candidate changes under isolation before promoting into production. The shadow validator runs each candidate in an isolated process with dedicated writable memory, monitors it for runtime faults (such as illegal memory accesses or hangs), and compares its outputs against the production reference.

For example, a faulty GPU kernel can read the wrong KV-cache entry and still finish without raising an error. When such a kernel enters the shadow validator, HLSE replays mirrored live traffic through it and compares its outputs with the production reference. If the candidate completes multiple iterations without error and its outputs match within numerical tolerance, it passes quarantine and is promoted to serve live traffic.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 6 · Shadow Validator Pre-Cutover Quarantine</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/shadow-validator/index.html" style="aspect-ratio: 900 / 568;" title="Shadow Validator pre-cutover quarantine" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 6.</strong> Shadow Validator isolation boundary (P3). Mirrored live traffic evaluates a new kernel candidate against read-only VMM weights and KV with private writable scratch memory. (a) Because the output logit of the new version diverges too much, it is refused by the shadow validator; (b) the other kernel stays within the error limit with better performance, and therefore is promoted.</figcaption>
</figure>

Through formal verification and shadow validation, HLSE combines provable guarantees for critical control logic with empirical checks that stop faulty kernels from bringing down the system.

**Safe-boundary cutover and gradual rollout.** Even after formal verification and shadow validation, a promoted change can still misbehave under unseen live traffic, and swapping abruptly mid-flight can disrupt production serving.

The clean state/code boundaries let HLSE apply each change at a safe boundary or roll it out gradually without hurting service quality. Instead of switching all traffic at once, HLSE sends a small slice of requests to the new version while the old version keeps serving the rest, and shifts cluster-wide policies (such as P/D ratios) gradually so active requests keep flowing. If latency climbs or errors appear, HLSE falls back to the old version right away. In addition, HLSE keeps a standby worker ready so a crashed engine can be replaced in place without incurring cold initialization overhead.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 7 · WAL Zero-Recompute Recovery &amp; Five Failure Boundaries</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/failure-recovery/index.html" style="aspect-ratio: 900 / 739;" title="WAL recovery and five nested failure boundaries on an HLSE node" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 7.</strong> Unit of rollback and nested failure boundaries on an HLSE node (Rings 1–5). Click or hover any ring to inspect its blast radius and recovery path; Ring 4 demonstrates Worker A crashing while Standby Worker B attaches zero-copy to untouched <code>kv_ro</code> prefixes and replays only the short uncommitted tail from host-RAM <code>Wal</code> on the same client connections.</figcaption>
</figure>

### Putting it together: Evolve HLSE at Production Time

Together, these three steps let HLSE apply live updates across control logic, GPU kernels, and cluster topology without restarting the server or dropping active requests:

{{< table title="**Table 1.** How HLSE's three pillars combine to keep production serving flowing across live control, kernel, and topology updates." >}}
| Live Change | What Gets Swapped | How the 3 Steps Keep Serving Flowing |
| :--- | :--- | :--- |
| **Scheduling & admission policy** | Control-plane scheduler, priority/preemption rules, or SLA probes | **P1** hot-swaps at the next scheduling step (<1 s) while requests and KV stay put; **P2** (verified core) rejects any batch that breaks token budgets or request ownership. |
| **GPU kernels & execution graphs** | Attention/matmul kernels, fused paths, or model runners | **P3** (shadow validator) replays mirrored live traffic to catch crashes or logit drift before cutover; **P1** (read-only data plane) drops a faulty worker's scratch workspace without corrupting weights or KV cache. |
| **Parallelism & P/D topology** | Parallelism layout (TP8, TEP8, DP8 across trays) and P/D ratio (1P3D → 2P2D → 3P1D) | **P1** keeps weights and committed KV cache in the storage server across role flips; **P3** shifts traffic gradually without draining active connections. |
| **MoE expert placement & failover** | Expert routing (EPLB) and standby worker cutover | **P1** (leader daemon WAL) preserves active client streams; **P3** promotes a warm standby worker or rebalances experts while maintaining request SLAs. |
{{< /table >}}

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 8 · Live DeepSeek-V4.1 384-Expert TP4 → DEP4 Resharding &amp; EPLB</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/draft/expert-reshard/index.html" style="aspect-ratio: 900 / 636;" title="Live DeepSeek-V4.1 TP4 to DEP4 MoE resharding and EPLB" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 8.</strong> Demonstration of live parallelism resharding and EPLB on DeepSeek-V4.1-Flash across 4 GPUs.</figcaption>
</figure>

## HLSE Evaluation

We evaluate HLSE across static workloads and live traffic to show that agents have the flexibility to do code changes and make the inference engine better.

### 1. Static workload

<!--
**DeepSeek-V4.1-Flash AgentX Pareto Frontier.** <span class="hlse-tbd-inline">[TBD: Fill once local 1,800 MHz locked AgentX Pareto sweep vs. latest SGLang and vLLM finishes (matched quantization, sampling, and parallelism configurations across 4-GPU aggregated and multi-node disaggregated points).]</span>

<div class="hlse-tbd-box">
<h4>[TBD Figure Slot] DeepSeek-V4.1-Flash AgentX Pareto Frontier vs. Latest SGLang &amp; vLLM</h4>
<p>Reserved for the interactive DeepSeek-V4.1-Flash AgentX Pareto chart (per-user interactivity vs. per-GPU throughput, locked 1,800 MHz SM clocks on GB200, apples-to-apples local measurements against latest SGLang and vLLM releases with matched BF16 draft head / quantization and sampling).</p>
</div>
-->

**Setup.** We spawned an agent swarm to optimize four open models from scratch (Qwen3.6-35B-A3B, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Amazon Ergo), and iterate on their serving performance directly against a single live HLSE server.

**Result.** HLSE wins by 1.11× to 1.43× across all measured concurrency points across all four models, forming the throughput-interactivity Pareto frontier. Most of the gain comes from (1) cutting GPU kernel launch and layout overhead, (2) overlapping kernels with PDL and removing collective barriers, (3) matching kernel dispatch to real traffic, and (4) stacking low-level memory and instruction cleanups.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 9 · Multi-Model GB200 Decode Pareto Frontiers</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/anim/pareto/pareto.html?v=2" style="aspect-ratio: 920 / 650;" title="Speed against vLLM and SGLang" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 9.</strong> GB200 decode Pareto frontiers across four frontier open models (per-user tok/s vs. per-GPU tok/s from c1 through c64, 1,800 MHz locked SM clocks, 128K cached prefix + 4K suffix → 8K greedy decode). HLSE outperforms vLLM 0.34.0 and SGLang at all 20/20 measured concurrency points. We benchmarked HLSE against vLLM/SGLang on NVIDIA GB200 GPUs with SM clocks locked at 1,800 MHz under a fixed protocol: 128K-token prompts (124K cached prefix plus 4K unique suffix), 8K greedy output tokens, fixed accept length (DeepInfer-aligned 1 bonus + 3 proposals × 0.75 = 3.25; for Amazon Ergo, 3.0), and concurrencies {1, 8, 16, 32, 64}.</figcaption>
</figure>

<div class="hlse-bench-wrap">
  <table class="hlse-bench-table">
    <thead>
      <tr>
        <th>Model &amp; Configuration</th>
        <th>Baseline</th>
        <th class="num">c1<span class="th-sub">tok/s/user</span></th>
        <th class="num">Mid Concurrency<span class="th-sub">tok/s/GPU</span></th>
        <th class="num">c64<span class="th-sub">tok/s/GPU</span></th>
        <th class="num">Speedup<span class="th-sub">c1–c64</span></th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><span class="hlse-m-name">Qwen3.6-35B-A3B</span><span class="hlse-m-meta">BF16 · TP4 · 3 MTP drafts · τ=3.25</span></td>
        <td>vLLM 0.34.0</td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">1,190.9</span><span class="hlse-v-pill">1.43×</span></span><span class="hlse-v-base">vs. 832.4</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">3,078.4</span><span class="hlse-v-pill">1.13×</span></span><span class="hlse-v-base">c32 vs. 2,714.4</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">4,134.1</span><span class="hlse-v-pill">1.17×</span></span><span class="hlse-v-base">vs. 3,531.9</span></td>
        <td class="num"><span class="hlse-range-pill">1.13×–1.43×</span></td>
      </tr>
      <tr>
        <td><span class="hlse-m-name">DeepSeek-V4.1-Flash</span><span class="hlse-m-meta">TP4 · 3 DSpark drafts · τ=3.25</span></td>
        <td>vLLM 0.34.0</td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">819.2</span><span class="hlse-v-pill">1.34×</span></span><span class="hlse-v-base">vs. 612.2</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">2,452.1</span><span class="hlse-v-pill">1.15×</span></span><span class="hlse-v-base">c32 vs. 2,130.8</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">3,506.8</span><span class="hlse-v-pill">1.11×</span></span><span class="hlse-v-base">vs. 3,161.5</span></td>
        <td class="num"><span class="hlse-range-pill">1.11×–1.40×</span></td>
      </tr>
      <tr>
        <td><span class="hlse-m-name">Qwen3.8-Flash-Next</span><span class="hlse-m-meta">NVFP4 · TP8 (2 trays) · 3 MTP drafts · τ=3.25</span></td>
        <td>vLLM 0.34.0</td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">627.7</span><span class="hlse-v-pill">1.38×</span></span><span class="hlse-v-base">vs. 456.3</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">1,320.1</span><span class="hlse-v-pill">1.25×</span></span><span class="hlse-v-base">c32 vs. 1,059.5</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">1,914.8</span><span class="hlse-v-pill">1.12×</span></span><span class="hlse-v-base">vs. 1,715.8</span></td>
        <td class="num"><span class="hlse-range-pill">1.11×–1.38×</span></td>
      </tr>
      <tr>
        <td><span class="hlse-m-name">Amazon Ergo</span><span class="hlse-m-meta">MXFP4 · TEP8 (2 trays) · 7 DSpark drafts · τ=3.0</span></td>
        <td>SGLang</td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">329.6</span><span class="hlse-v-pill">1.27×</span></span><span class="hlse-v-base">vs. 259.0</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">363.2</span><span class="hlse-v-pill">1.18×</span></span><span class="hlse-v-base">c16 vs. 306.7</span></td>
        <td class="num"><span class="hlse-v-main"><span class="hlse-v-hlse">765.8</span><span class="hlse-v-pill">1.14×</span></span><span class="hlse-v-base">vs. 669.1</span></td>
        <td class="num"><span class="hlse-range-pill">1.14×–1.27×</span></td>
      </tr>
    </tbody>
  </table>
  <div class="hlse-bench-cap"><strong>Table 2.</strong> Static GB200 decode benchmark summary across four frontier open models (1,800 MHz locked SM clocks, 128K cached prefix + 4K suffix → 8K greedy decode).</div>
</div>

### 2. Live Tuning

We test live tuning in two settings: first, whether HLSE can reshape a live cluster's topology and P/D ratio without disrupting active traffic; second, whether an agent can autonomously adapt the engine when production workloads shift.

**Live cluster resharding and P/D configuration switching.** Because weights and committed KV caches stay resident in the Storage Server, HLSE can change parallelism layouts and replica roles on the fly without draining or restarting workers. We serve Qwen3.6-35B-A3B (BF16) across 8× GB200 hosts at 64 concurrent decode requests, and ran 24 consecutive live updates over ~20 minutes. These live updates include hot-swapping kernels, reshaping parallelism across different settings, and flipping P/D ratios (e.g. 1P3D → 2P2D → 3P1D).

All live updates completed without client errors or faulty token output. As shown in Figure 10, the decode throughput also transitioned smoothly without sudden spikes or bumps. P/D role flips finished in under a second with minimal impact on output token throughput — in the worst-case scenario, the pause across the full 24-update sequence was ~800 ms (757.5 ms measured), with P99 measured at 29.5 ms.

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 10 · 24 Consecutive Live Updates (8× GB200)</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/anim/live-tuning/live-tuning.html?view=updates&v=2" style="aspect-ratio: 876 / 562;" title="24 live topology, P/D, and kernel updates" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 10.</strong> Live updates on 8× NVIDIA GB200 serving Qwen3.6-35B-A3B (BF16) at 64 concurrent decode requests over 22.5 minutes, spanning kernel hot-swaps, parallelism resharding (TP8, TEP8, 2×TP4, 4×TP2, DP8), and P/D ratio flips (1P3D, 2P2D, 3P1D). All 24 live update transitions finish with 0 client errors and a 757.5 ms worst-case pause.</figcaption>
</figure>

**Autonomous live tuning under shifting workloads.** Next, we let an agent tune `Qwen3.6-35B-A3B` (BF16) live on a 4× 4-GB200 cluster as traffic shifts across three workloads that no single static configuration serves well:

- **W1:** Synchronous RL rollouts
- **W2:** Multimodal desktop GUI agents
- **W3:** Interactive IDE code completion with heavy background RAG

To mimic production traffic, we shift workloads at fixed intervals. These workloads are chosen such that no single static configuration can optimally serve all of them.

**Results.** Across all three workloads, the agent cut RL rollout wave makespan by 53.6% (W1), boosted GUI-agent throughput by 15.0% with 38% faster P95 TTFT (W2), and raised interactive IDE foreground SLA with >5× lower tail latency (W3). Across 777k serving requests, it shipped 13 accepted live updates (plus safe rollbacks), without failed requests or output stalls (Table 3).

- *W1 (RL Rollouts):* HLSE achieves over 2× faster RL rollout waves. The agent observed a straggler tail stalling synchronous waves, turned on multi-token prediction (trying deeper drafting and cleanly rolling back), and packed dense small-batch decode graphs to cut wave makespan by more than half.
- *W2 (GUI Agents):* HLSE achieves a 15% throughput increase and 38% faster P95 TTFT. Catching screenshot prefills stalling active decode, the agent rolled back a dead-end copy-budget tweak and wrote a custom paced-admission scheduler from scratch, tuning its burst cadence live until throughput and first-token latency both jumped.
- *W3 (IDE + Background RAG):* HLSE achieves 24× higher foreground SLA and >5× lower tail latency. Seeing interactive IDE completions crushed by heavy background RAG, the agent hot-plugged its own SLA and stall probes, wrote a priority scheduler with background preemption, tightened prefill caps, and dropped unneeded background checkpoints. That pulled P95 TTFT cleanly under target and slashed interactive tail latency more than 5× without dropping a single request.

{{< table title="**Table 3.** Autonomous live-tuning results on 16 NVIDIA GB200 GPUs serving Qwen3.6-35B-A3B (BF16) with HLSE. Each metric is measured over a 60-second steady-state window (W1: complete waves). Live updates count accepted non-rollback updates; failed requests cover the full run, and 1 s intervals with no output cover the tuning stage." >}}
| Workload | Primary metric | Better | Rev 0 (start) | No-change control (end) | Live-tuned (end) | Change vs Rev 0 | Live updates | Failed requests | 1 s intervals with no output |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1** | `wave_makespan_s` | lower | 154.17 s | 146.86 s | 71.52 s | **53.6% faster** | 3 | 0 of 22,272 | 0 of 2,401 |
| **W2** | `req_per_s` | higher | 160.28 | 164.77 | 184.35 | **15.0%** | 4 | 0 of 379,781 | 0 of 2,003 |
| **W3** | `sla_pct` | higher | 0.49% | 0.30% | 11.86% | **+11.4 points** | 6 | 0 of 375,003 | 0 of 2,401 |
{{< /table >}}

<figure class="hlse-fig">
  <div class="hlse-fig-bar"><span class="hlse-fig-tag">Figure 11 · Autonomous Live Tuning Across Shifting Workloads</span></div>
  <div class="hlse-fig-frame-wrap">
    <iframe class="hlse-interactive-frame" data-src="/blogs/hlse/anim/workloads/index.html?v=2" style="aspect-ratio: 876 / 393;" title="Autonomous live tuning across W1, W2, W3" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 11.</strong> Autonomous live tuning of one running HLSE engine across three workloads on 16× GB200 (777,056 requests, 0 failed).</figcaption>
</figure>

### 3. Self-Optimization Loop in Production: A Model Optimizing Its Own Live Engine

To demonstrate our ability to perform live optimization, we show a use case where **a model optimizes the serving engine that runs its own token generation.** Every kernel speedup it discovers is hot-swapped into HLSE immediately, accelerating its own next token generation without restarting the server or relying on an external model.

**Setup.** We deploy HLSE serving DeepSeek-V4.1-Flash (TP4, thinking mode, 1M context, native K=5 DSpark speculative drafting enabled) on 4× NVIDIA GB200 GPUs. We point a multi-agent coding swarm at that server as its sole live token API. Over a 90-minute live window, the swarm continuously profiles, rewrites, and hot-updates its own CUDA kernels and execution graph.

**Result.** Over the 90-minute optimization window, the swarm raises decode throughput by 1.39×–1.79× across different concurrency bands.

The agent swarm proposed 46 code changes and landed 28 live hot-updates into the engine, roughly one every 3.2 minutes. During this process, HLSE hot-reload accepted every validated change and prevented the server from restarting. No requests were dropped. HLSE's Shadow Validator intercepted and blocked 18 faulty candidates before cutover, catching numerical logit drift (up to 0.685 nats max), sandboxed GPU faults, and invalid graph captures without exposing live traffic or corrupting committed KV cache.

**Trace Analysis.** Inspecting the 28 promoted updates shows three stages of Blackwell SM100 systems engineering:

- **Removing wave tails, MoE fallbacks, and launch serialization.** The model noticed that multi-request batches were slipping off the fast fused path into six separate kernels, leaving GPU cores sitting idle between launches. It raised the batch cutoff, balanced work evenly across the GPU, and overlapped back-to-back kernels. High-batch throughput jumped 24.6%, and single-request speed jumped 29.5%.
- **Replacing spilling Triton attention and removing AllReduce staging.** Profiling then showed the Triton draft-attention kernel was running out of fast registers and spilling to slow memory. The model wrote a native Blackwell CUDA kernel from scratch with zero spills, giving the biggest single jump (+26.9% at BS=4+). It also cut redundant memory copies when GPUs sync results.
- **Pre-swizzling FP8 scales and scaling to 330K context.** Finally, it removed extra data-reformatting passes and added a lightweight index over long prompts so attention reads 8× less memory past 300K tokens. That held speed at 1.79× (BS=4+) and 1.39× (BS=1) even as contexts grew long.

<figure class="hlse-fig">
  <div class="hlse-fig-bar">
    <span class="hlse-fig-tag">Figure 12a · DeepSeek-V4.1-Flash Self-Optimization Trajectory</span>
    <div class="hlse-fig-switch" data-target="fig-12a">
      <button type="button" aria-pressed="true" data-src="/blogs/hlse/anim/cover-climb/index.html?v=8&dev=0&static=1">Step-by-step curve</button>
      <button type="button" aria-pressed="false" data-src="/blogs/hlse/anim/deepseek-rsi/index.html?part=trace">Against cold restarts</button>
    </div>
  </div>
  <div class="hlse-fig-frame-wrap">
    <iframe id="fig-12a" class="hlse-interactive-frame" data-src="/blogs/hlse/anim/cover-climb/index.html?v=8&dev=0&static=1" style="aspect-ratio: 876 / 562;" title="DeepSeek-V4.1-Flash self-optimization curve" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 12a.</strong> DeepSeek-V4.1-Flash optimizing its own live HLSE serving engine over 90 minutes on 4× NVIDIA GB200 (<code>TP4</code>, <code>1M</code> context, native <code>K=5</code> DSpark). Each step is one of 28 accepted live updates with zero restarts; crosses mark the 18 faulty candidates refused before cutover. Total decode throughput at <code>BS=4+</code> climbs from 1,037 to 1,855 tok/s (1.79×), while <code>BS=1</code>–<code>3</code> rise 1.39×–1.53×. Hover or click any step to inspect its change.</figcaption>
</figure>

<figure class="hlse-fig">
  <div class="hlse-fig-bar">
    <span class="hlse-fig-tag">Figure 12b · Inside the Blackwell GPU</span>
    <div class="hlse-fig-switch" data-target="fig-12b">
      <button type="button" aria-pressed="true" data-src="/blogs/hlse/anim/gpu-gains/index.html?v=1">Before vs. After clock</button>
      <button type="button" aria-pressed="false" data-src="/blogs/hlse/anim/deepseek-rsi/index.html?part=gpu">Hardware diagrams</button>
    </div>
  </div>
  <div class="hlse-fig-frame-wrap">
    <iframe id="fig-12b" class="hlse-interactive-frame" data-src="/blogs/hlse/anim/gpu-gains/index.html?v=1" style="aspect-ratio: 876 / 673;" title="Inside the Blackwell GPU gains" loading="lazy"></iframe>
  </div>
  <figcaption><strong>Figure 12b.</strong> Six hardware optimizations authored by DeepSeek-V4.1-Flash during the 90-minute live loop, shown before and after on the same clock.</figcaption>
</figure>

## The Dawn of Inference RSI

Following the bitter lesson<span class="hlse-ref-wrap"><button type="button" class="hlse-ref-btn" aria-expanded="false" aria-label="Reference 9">[9]</button><span class="hlse-tooltip" role="tooltip"><span class="hlse-tip-title">[9] The Bitter Lesson</span><span class="hlse-tip-meta">Rich Sutton · Essay · March 2019</span><a class="hlse-tip-link" href="https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf" target="_blank" rel="noopener noreferrer">Open source ↗</a></span></span>, we expect much of today's human-implemented logic and structure to be superseded by stronger agents. The future of inference optimization will be shaped by inference engine architectures that let agents freely rewrite, correctly verify, and deploy any part of the stack under live traffic, without risking persistent state or service continuity.

We think HLSE is our step toward that architecture. We hope HLSE can influence the future design of LLM serving engines such as vLLM and SGLang, and we are working with those communities to explore how HLSE can fit into mainstream production stacks.

## References

[1] SGLang Team. *Agent-Assisted SGLang Development: An Initial Exploration.* LMSYS Blog, July 2026. [https://www.lmsys.org/blog/2026-07-02-agent-assisted-sglang-development](https://www.lmsys.org/blog/2026-07-02-agent-assisted-sglang-development)

[2] Inferact, Reflection, and NVIDIA. *Serving Reflection Beam on vLLM from Day 0.* vLLM Blog, October 2026. [https://vllm.ai/blog/2026-10-16-reflection-beam](https://vllm.ai/blog/2026-10-16-reflection-beam)

[3] Benjamin Chislett. *Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly.* vLLM Blog, October 2026. [https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel](https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel)

[4] Zhen Xu, Jingyu Liu, Zongze Li, Tahseen Rabbani, and Ce Zhang. *SEIS: Self-Evolving Inference Systems.* arXiv:2610.04646, 2026. [https://arxiv.org/abs/2610.04646](https://arxiv.org/abs/2610.04646)

[5] Jesse Cai, Huimin Zeng, Yuxuan Lu, Dakuo Wang, and Kai-Wei Chang. *InferenceForge: Agents Optimizing Agentic Serving.* Agent Economics, November 2026. [https://agenteconomics.org/posts/inference-forge](https://agenteconomics.org/posts/inference-forge)

[6] Youhe Jiang et al. *Autopoiesis: A Self-Evolving System Paradigm for LLM Serving Under Runtime Dynamics.* arXiv:2604.07144, 2026. [https://arxiv.org/abs/2604.07144](https://arxiv.org/abs/2604.07144)

[7] Luping Wang et al. *Herschel: Continuous Optimization of Production LLM Inference through On-Demand Profiling.* arXiv:2609.40247, 2026. [https://arxiv.org/abs/2609.40247](https://arxiv.org/abs/2609.40247)

[8] Tianyuan Wu et al. *RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement.* arXiv:2612.05815, 2026. [https://arxiv.org/abs/2612.05815](https://arxiv.org/abs/2612.05815)

[9] Rich Sutton. *The Bitter Lesson.* [https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf)

## Acknowledgements

We are extremely grateful to the [vLLM project](https://vllm.ai/), [NVIDIA](https://www.nvidia.com/en-us/) and [MBZUAI](https://mbzuai.ac.ae/) for their continued sponsorship and support.

## Citation

```bibtex
@misc{hlse2026blog,
  title        = {{HLSE}: Humanity's Last Serving Engine},
  author       = {{Hao AI Lab}},
  year         = {2026},
  month        = dec,
  howpublished = {Hao AI Lab Blog},
  url          = {https://haoailab.com/blogs/hlse/}
}

@software{hlse2026code,
  title        = {{HLSE}: Humanity's Last Serving Engine},
  author       = {{Hao AI Lab}},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/hao-ai-lab/hlse}
}
```
