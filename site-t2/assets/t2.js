/* Vearl Testnet 2: navigation, reveal on scroll, words that light up, counters. No inline styles, no external requests. */
(function () {
  'use strict';
  var doc = document, body = doc.body;
  body.classList.remove('no-js');
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  function $(s, r) { return (r || doc).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || doc).querySelectorAll(s)); }

  /* one scroll loop for everything that follows the scroll (hero, progress line, words): read once, write once per frame */
  var scrollTasks = [], scrollPending = false;
  function requestScroll() {
    if (scrollPending) return;
    scrollPending = true;
    requestAnimationFrame(function () { scrollPending = false; for (var i = 0; i < scrollTasks.length; i++) scrollTasks[i](); });
  }
  window.addEventListener('scroll', requestScroll, { passive: true });

  /* ---- menu */
  var nav = $('#nav'), burger = $('#burger'), menu = $('#menu');
  if (nav && burger) {
    burger.addEventListener('click', function () {
      var open = nav.classList.toggle('open');
      burger.setAttribute('aria-expanded', String(open));
    });
    if (menu) menu.addEventListener('click', function (e) {
      if (e.target.closest('a')) { nav.classList.remove('open'); burger.setAttribute('aria-expanded', 'false'); }
    });
  }

  /* ---- reveal on scroll. Siblings that are revealed together follow one another (a stagger) unless the page already sets a delay. */
  var revealed = $$('.rv');
  $$('.lineup, .facts, .numbers, .flow, .cols3, .life, .faq, .atk tbody, .steps').forEach(function (g) {
    $$(':scope > .rv', g).forEach(function (el, i) {
      if (!/\bd[1-4]\b/.test(el.className) && i > 0) el.style.setProperty('--d', (Math.min(i, 6) * 0.09).toFixed(2) + 's');
    });
  });
  if ('IntersectionObserver' in window && !reduce) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { threshold: 0.12, rootMargin: '0px 0px -6% 0px' });
    revealed.forEach(function (el) { io.observe(el); });
  } else {
    revealed.forEach(function (el) { el.classList.add('in'); });
  }

  /* ---- the statement: words light up as the paragraph crosses the screen */
  var words = $('#words');
  if (words) {
    var text = words.textContent.trim().split(/\s+/);
    words.textContent = '';
    var spans = text.map(function (w, i) {
      var s = doc.createElement('span');
      s.textContent = w + (i < text.length - 1 ? ' ' : '');
      words.appendChild(s);
      return s;
    });
    var lastO = [];
    var paintWords = function () {
      var r = words.getBoundingClientRect(), vh = window.innerHeight || 800;
      if (r.bottom < -50 || r.top > vh + 50) return;
      var p = (vh * 0.80 - r.top) / (r.height + vh * 0.28);
      p = Math.max(0, Math.min(1, p));
      var n = spans.length, lead = p * (n + 5);          // a soft front of five words: each word fades in over its own stretch of scroll
      for (var i = 0; i < n; i++) {
        var o = reduce ? 1 : Math.max(0, Math.min(1, (lead - i) / 5));
        o = Math.round(o * 40) / 40;
        if (o === lastO[i]) continue;
        lastO[i] = o;
        spans[i].style.setProperty('--o', String(o));
        spans[i].classList.toggle('on', o >= 1);
      }
    };
    scrollTasks.push(paintWords);
    window.addEventListener('resize', function () { requestScroll(); });
    paintWords();
  }

  /* ---- counters */
  var counters = $$('[data-count]');
  function fmt(v, el) {
    var s = String(Math.round(v));
    if (el.getAttribute('data-sep')) s = s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    return s + (el.getAttribute('data-suffix') || '');
  }
  if (counters.length) {
    var run = function (el) {
      var to = parseFloat(el.getAttribute('data-count')), t0 = null, dur = 1900;
      if (reduce) { el.textContent = fmt(to, el); return; }
      var step = function (t) {
        if (t0 === null) t0 = t;
        var k = Math.min(1, (t - t0) / dur), e = k >= 1 ? 1 : 1 - Math.pow(2, -10 * k);
        el.textContent = fmt(to * e, el);
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    };
    if ('IntersectionObserver' in window) {
      var co = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { run(e.target); co.unobserve(e.target); } });
      }, { threshold: 0.4 });
      counters.forEach(function (el) { co.observe(el); });
    } else counters.forEach(run);
  }

  /* ---- which section is on screen: the menu entries and the chapter bars */
  function follow(links, key) {
    var map = {};
    links.forEach(function (a) { var id = a.getAttribute(key); if (id) map[id] = a; });
    var ids = Object.keys(map);
    if (!ids.length || !('IntersectionObserver' in window)) return;
    var so = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) { a.classList.remove('on'); });
        var a = map[e.target.id]; if (a) a.classList.add('on');
      });
    }, { rootMargin: '-35% 0px -55% 0px' });
    ids.forEach(function (id) { var el = doc.getElementById(id); if (el) so.observe(el); });
  }
  follow($$('#menu a[data-sec]'), 'data-sec');
  follow($$('.toc a'), 'data-t');
  follow($$('.mnav a'), 'data-m');

  /* ---- the hero follows the scroll, the reading line grows under the menu, the menu firms up */
  (function () {
    var hero = $('.hero'), nav2 = $('#nav'), sp = doc.createElement('div'), lastHp = -1, lastSp = -1, lastScrolled = null;
    sp.className = 'sp'; sp.setAttribute('aria-hidden', 'true'); body.appendChild(sp);
    scrollTasks.push(function () {
      var y = window.pageYOffset || 0, vh = window.innerHeight || 800;
      if (hero && !reduce) {
        var hp = Math.max(0, Math.min(1, y / (vh * 0.85)));
        hp = Math.round(hp * 200) / 200;
        if (hp !== lastHp) { lastHp = hp; hero.style.setProperty('--hp', String(hp)); }
      }
      var max = Math.max(1, doc.documentElement.scrollHeight - vh), p = Math.round(Math.min(1, y / max) * 1000) / 1000;
      if (p !== lastSp) { lastSp = p; sp.style.setProperty('--sp', String(p)); }
      var sc = y > 8;
      if (nav2 && sc !== lastScrolled) { lastScrolled = sc; nav2.classList.toggle('scrolled', sc); }
    });
    requestScroll();
  }());

  /* ---- the cards carry a soft light that follows the pointer */
  if (!reduce && window.matchMedia && matchMedia('(hover: hover)').matches) {
    $$('.card').forEach(function (c) {
      var raf = 0, px = 0, py = 0;
      c.addEventListener('pointermove', function (e) {
        px = e.clientX; py = e.clientY;
        if (raf) return;
        raf = requestAnimationFrame(function () {
          raf = 0;
          var r = c.getBoundingClientRect();
          c.style.setProperty('--mx', (px - r.left).toFixed(0) + 'px');
          c.style.setProperty('--my', (py - r.top).toFixed(0) + 'px');
        });
      }, { passive: true });
    });
  }

  /* ---- contact address, assembled here so that it is not in the page source in clear */
  $$('.mail').forEach(function (el) {
    var u = el.getAttribute('data-u'), d = el.getAttribute('data-d');
    if (!u || !d) return;
    var a = doc.createElement('a');
    a.href = 'mailto:' + u + '@' + d;
    a.textContent = el.getAttribute('data-label') || (u + '@' + d);
    el.replaceWith(a);
  });
}());

/* ---- launch countdown (Tuesday 12 January 2027, 14:00 UTC) */
(function () {
  'use strict';
  var T = Date.UTC(2027, 0, 12, 14, 0, 0), cd = document.getElementById('l-cd'), loc = document.getElementById('l-local');
  if (!cd) return;
  try {
    var f = new Intl.DateTimeFormat(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZoneName: 'short' });
    if (loc) loc.textContent = 'Your time: ' + f.format(new Date(T));
  } catch (e) { /* no Intl: the UTC time is enough */ }
  function p(n) { return (n < 10 ? '0' : '') + n; }
  function tick() {
    var s = Math.floor((T - Date.now()) / 1000);
    if (s <= 0) { cd.textContent = 'Starting now'; return; }
    var d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
    cd.textContent = d + 'd ' + p(h) + 'h ' + p(m) + 'm ' + p(x) + 's';
    setTimeout(tick, 1000);
  }
  tick();
}());

/* ---- the film: a poster and a play button; the file is only downloaded when someone presses play (preload none).
   Narrow screens and "save data" get the 720p copy. Without JavaScript the browser's own controls stay. */
(function () {
  'use strict';
  var box = document.getElementById('film-box'), v = document.getElementById('film-video'), btn = document.getElementById('film-play');
  if (!box || !v || !btn) return;
  box.classList.add('js-film');
  v.removeAttribute('controls');
  var small = false;
  try {
    small = (window.matchMedia && matchMedia('(max-width: 760px)').matches) || (navigator.connection && navigator.connection.saveData === true);
  } catch (e) { /* default to the large file */ }
  if (small) {
    var s = v.querySelector('source');
    if (s) { s.setAttribute('src', s.getAttribute('src').replace('-1080.mp4', '-720.mp4')); }
  }
  function start() {
    box.classList.add('film-on');
    v.setAttribute('controls', '');
    if (small) v.load();
    var p = v.play();
    if (p && p.catch) p.catch(function () { /* the browser refused: the controls are visible, the visitor can press play */ });
    v.focus({ preventScroll: true });
  }
  btn.addEventListener('click', start);
  v.addEventListener('play', function () { box.classList.add('film-on'); });
}());
