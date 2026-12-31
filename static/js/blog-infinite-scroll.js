/* Progressively enhance the static Hugo archive with automatic paging. */
(() => {
  "use strict";
  const list = document.querySelector(".blog-list");
  const fallback = document.querySelector(".blog-pagination");
  const sentinel = document.querySelector(".blog-scroll-sentinel");
  if (!list || !fallback || !sentinel || !("IntersectionObserver" in window) || !("fetch" in window)) return;
  const status = sentinel.querySelector(".blog-scroll-status");
  if (!status) return;

  const base = new URL(document.baseURI);
  const visited = new Set();
  let loading = false;
  let previousFailure = false;

  function readNext(nav, pageURL) {
    const a = nav?.querySelector('a[rel="next"]');
    if (!a) return null;
    const url = new URL(a.getAttribute("href"), pageURL);
    if (url.origin !== base.origin || !/\/blogs\/page\/\d+\/?$/.test(url.pathname)) {
      throw new Error("Unexpected blog page URL");
    }
    return url.href;
  }
  let next;
  try {
    next = readNext(fallback, base.href);
  } catch (_) {
    return; // Preserve static pagination when an unexpected URL is encountered.
  }

  function setStatus(state, message) {
    sentinel.dataset.state = state;
    status.textContent = message;
  }
  function finish() {
    observer.disconnect();
    setStatus("complete", "You’re all caught up.");
  }

  async function loadNext() {
    if (loading || !next) return;
    loading = true;
    const requested = next;
    observer.unobserve(sentinel);
    setStatus("loading", "Loading more posts…");
    try {
      if (visited.has(requested)) throw new Error("Repeated blog page");
      const response = await fetch(requested, { credentials: "same-origin" });
      if (!response.ok) throw new Error("Blog page request failed");
      const pageURL = response.url || requested;
      const parsed = new DOMParser().parseFromString(await response.text(), "text/html");
      const posts = parsed.querySelectorAll(".blog-list > article.post-preview");
      if (!posts.length) throw new Error("Blog page did not contain posts");
      const nextNav = parsed.querySelector(".blog-pagination");
      const following = readNext(nextNav, pageURL);
      if (following && (following === requested || visited.has(following))) throw new Error("Repeated next page");

      // Keep existing links and image URLs correct even if the fetched page uses relative paths.
      const batch = document.createDocumentFragment();
      posts.forEach(post => {
        const card = document.importNode(post, true);
        card.querySelectorAll("[href], [src]").forEach(element => {
          ["href", "src"].forEach(attribute => {
            const value = element.getAttribute(attribute);
            if (value && !value.startsWith("#")) {
              element.setAttribute(attribute, new URL(value, pageURL).href);
            }
          });
        });
        batch.appendChild(card);
      });
      list.appendChild(batch);

      // Keep a functioning static fallback for the most recently loaded archive page.
      if (nextNav) fallback.replaceChildren(...Array.from(nextNav.childNodes, node => document.importNode(node, true)));
      visited.add(requested);
      next = following;
      previousFailure = false;
      if (next) {
        setStatus("idle", "");
        observer.observe(sentinel);
      } else {
        finish();
      }
    } catch (_) {
      // Retry once automatically, then offer the crawlable fallback only if the network fails.
      if (!previousFailure) {
        previousFailure = true;
        setTimeout(() => { loading = false; loadNext(); }, 900);
        return;
      }
      observer.disconnect();
      setStatus("error", "Couldn’t load more posts automatically. Use the page links to continue.");
      fallback.hidden = false;
    } finally {
      loading = false;
    }
  }

  const observer = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) loadNext();
  }, { rootMargin: "0px 0px 800px 0px", threshold: 0 });

  fallback.hidden = true;
  sentinel.hidden = false;
  if (next) observer.observe(sentinel);
  else finish();
})();
