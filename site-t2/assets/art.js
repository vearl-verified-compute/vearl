/* Vearl Testnet 2: the pictures. Everything is drawn in code (canvas or text), nothing is downloaded.
   One animation loop for the whole page; a picture only moves while it is on screen. */
(function () {
  'use strict';
  var doc = document;
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var MINT = [159, 240, 226], LAV = [185, 166, 255], ROSE = [244, 188, 214];
  function lerp(a, b, t) { return a + (b - a) * t; }
  function mix(c1, c2, t) { return [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)]; }
  function nacre(t) { t = Math.max(0, Math.min(1, t)); return t < 0.55 ? mix(MINT, LAV, t / 0.55) : mix(LAV, ROSE, (t - 0.55) / 0.45); }
  function rgba(c, a) { return 'rgba(' + (c[0] | 0) + ',' + (c[1] | 0) + ',' + (c[2] | 0) + ',' + a.toFixed(3) + ')'; }
  function seeded(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

  var items = [];
  function register(item) { items.push(item); }

  /* ---------------------------------------------------------------- canvas plumbing */
  function fit(c) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return false;
    var W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    c.__dpr = dpr; c.__w = w; c.__h = h;
    return true;
  }
  function canvasItem(c, draw) {
    var it = { el: c, visible: false, draw: draw, t0: 0, slow: 0, q: 1 };
    if ('ResizeObserver' in window) new ResizeObserver(function () { fit(c); if (reduce) paintOnce(it); }).observe(c);
    fit(c);
    register(it);
    return it;
  }
  function paintOnce(it) {
    if (!fit(it.el)) return;
    var ctx = it.el.getContext('2d');
    ctx.setTransform(it.el.__dpr, 0, 0, it.el.__dpr, 0, 0);
    it.draw(ctx, it.el.__w, it.el.__h, 6000, it);
  }

  /* ---------------------------------------------------------------- the orb (hero) */
  function orb(c) {
    var N = 3400, P = [], i;
    for (i = 0; i < N; i++) {
      var y = 1 - 2 * (i + 0.5) / N, r = Math.sqrt(1 - y * y), th = i * 2.399963229728653;
      P.push([Math.cos(th) * r, y, Math.sin(th) * r]);
    }
    var mx = 0, my = 0, tx = 0, ty = 0, extra = 0, vel = 0, lastSy = window.pageYOffset || 0;
    window.addEventListener('pointermove', function (e) {
      tx = (e.clientX / window.innerWidth - 0.5) * 2; ty = (e.clientY / window.innerHeight - 0.5) * 2;
    }, { passive: true });
    function slerp(a, b, t) {
      var d = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])), om = Math.acos(d), so = Math.sin(om);
      if (so < 1e-4) return a;
      var k1 = Math.sin((1 - t) * om) / so, k2 = Math.sin(t * om) / so;
      return [a[0] * k1 + b[0] * k2, a[1] * k1 + b[1] * k2, a[2] * k1 + b[2] * k2];
    }
    return canvasItem(c, function (ctx, w, h, t, it) {
      mx += (tx - mx) * 0.04; my += (ty - my) * 0.04;
      var sy = window.pageYOffset || 0;                    // scrolling spins the sphere: it speeds up with the finger and settles by itself
      vel += ((sy - lastSy) - vel) * 0.12; lastSy = sy; extra += Math.max(-60, Math.min(60, vel)) * 0.0021;
      var stride = (it && it.q) || 1;
      ctx.clearRect(0, 0, w, h);
      var R = Math.min(w * 0.46, h * 0.47), cx = w / 2, cy = h * 0.5;
      var ay = t * 0.00013 + extra + mx * 0.35, ax = -0.42 + my * 0.18;
      var cyy = Math.cos(ay), syy = Math.sin(ay), cxx = Math.cos(ax), sxx = Math.sin(ax);
      function rot(p) {
        var x1 = p[0] * cyy + p[2] * syy, z1 = -p[0] * syy + p[2] * cyy;
        return [x1, p[1] * cxx - z1 * sxx, p[1] * sxx + z1 * cxx];
      }
      // two executors, far apart, and a wave that leaves each of them
      var A = [Math.cos(t * 0.00031) * 0.9, 0.42, Math.sin(t * 0.00031) * 0.9], B = [-A[0], -0.35, -A[2]];
      var la = Math.hypot(A[0], A[1], A[2]); A = [A[0] / la, A[1] / la, A[2] / la];
      var lb = Math.hypot(B[0], B[1], B[2]); B = [B[0] / lb, B[1] / lb, B[2] / lb];
      var phase = (((t * 0.00045 + extra * 0.35) % 1) + 1) % 1;
      var j, p, q, d, da, db, wave, depth, size, a, col;
      for (j = 0; j < N; j += stride) {
        p = P[j];
        da = Math.acos(Math.max(-1, Math.min(1, p[0] * A[0] + p[1] * A[1] + p[2] * A[2])));
        db = Math.acos(Math.max(-1, Math.min(1, p[0] * B[0] + p[1] * B[1] + p[2] * B[2])));
        d = Math.min(da, db);
        wave = Math.max(0, 1 - Math.abs(d / 3.14159 - phase) * 6.5);
        q = rot(p);
        depth = (q[2] + 1) / 2;
        size = (0.45 + depth * depth * 2.1 + wave * 2.2) * (R / 330) * (stride > 1 ? 1 + 0.3 * stride : 1);
        a = (0.16 + 0.84 * Math.pow(depth, 1.5)) * (0.62 + 0.38 * Math.min(1, 0.5 + wave));
        col = nacre(0.5 + 0.5 * Math.sin(Math.atan2(p[2], p[0]) * 1.0 + p[1] * 2.6 + t * 0.00018));
        if (wave > 0.05) col = mix(col, [255, 255, 255], wave * wave * 0.85);
        ctx.fillStyle = rgba(col, Math.min(1, a));
        ctx.beginPath();
        ctx.arc(cx + q[0] * R, cy + q[1] * R, Math.max(0.35, size), 0, 6.2832);
        ctx.fill();
      }
      // the handshake: a thin arc over the surface between the two executors
      ctx.lineWidth = 1.4;
      for (var s = 0; s < 90; s++) {
        var u = s / 90, m = slerp(A, B, u), lm = 1.04 + Math.sin(u * 3.14159) * 0.16;
        var r2 = rot([m[0] * lm, m[1] * lm, m[2] * lm]);
        if (r2[2] < -0.05) continue;
        ctx.fillStyle = rgba([255, 255, 255], 0.3 + 0.7 * Math.pow(Math.sin(u * 3.14159), 1.2) * (0.55 + 0.45 * Math.sin(t * 0.004 - u * 9)));
        ctx.beginPath(); ctx.arc(cx + r2[0] * R, cy + r2[1] * R, 1.2 + 1.3 * Math.sin(u * 3.14159), 0, 6.2832); ctx.fill();
      }
      [A, B].forEach(function (n, k) {
        var r3 = rot(n);
        var gx = cx + r3[0] * R, gy = cy + r3[1] * R, gr = R * 0.13, op = r3[2] > -0.2 ? 1 : 0.25;
        var g = ctx.createRadialGradient(gx, gy, 0, gx, gy, gr);
        g.addColorStop(0, rgba(k ? ROSE : MINT, 0.95 * op)); g.addColorStop(1, rgba(k ? ROSE : MINT, 0));
        ctx.fillStyle = g; ctx.beginPath(); ctx.arc(gx, gy, gr, 0, 6.2832); ctx.fill();
        ctx.fillStyle = 'rgba(255,255,255,' + (0.95 * op) + ')'; ctx.beginPath(); ctx.arc(gx, gy, R * 0.011, 0, 6.2832); ctx.fill();
      });
    });
  }

  /* ---------------------------------------------------------------- embeddings: a map of meaning */
  function embed(c) {
    var rnd = seeded(7), pts = [], K = 4, centers = [[0.28, 0.34], [0.72, 0.3], [0.3, 0.74], [0.74, 0.7]], i, k;
    for (i = 0; i < 74; i++) {
      k = i % K;
      pts.push({ k: k, ox: (rnd() - 0.5) * 0.26, oy: (rnd() - 0.5) * 0.26, ph: rnd() * 6.28, sp: 0.0003 + rnd() * 0.0004 });
    }
    var cols = [MINT, LAV, ROSE, [140, 200, 255]];
    return canvasItem(c, function (ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var P = pts.map(function (p) {
        var cc = centers[p.k];
        return [(cc[0] + p.ox + Math.sin(t * p.sp + p.ph) * 0.018) * w, (cc[1] + p.oy + Math.cos(t * p.sp * 1.2 + p.ph) * 0.018) * h];
      });
      // the query wanders from cluster to cluster; its nearest neighbours light up
      var qi = Math.floor(t / 3200) % K, cc = centers[qi], nx = centers[(qi + 1) % K], f = (t % 3200) / 3200, e = f < 0.7 ? 0 : (f - 0.7) / 0.3;
      var qx = (lerp(cc[0], nx[0], e * e * (3 - 2 * e))) * w, qy = (lerp(cc[1], nx[1], e * e * (3 - 2 * e))) * h;
      var order = P.map(function (p, ix) { return [Math.hypot(p[0] - qx, p[1] - qy), ix]; }).sort(function (a, b) { return a[0] - b[0]; }).slice(0, 5).map(function (o) { return o[1]; });
      ctx.lineWidth = 1;
      for (var a = 0; a < P.length; a++) for (var b = a + 1; b < P.length; b++) {
        var dd = Math.hypot(P[a][0] - P[b][0], P[a][1] - P[b][1]);
        if (dd < Math.min(w, h) * 0.13) { ctx.strokeStyle = 'rgba(245,245,247,' + (0.1 * (1 - dd / (Math.min(w, h) * 0.13))).toFixed(3) + ')'; ctx.beginPath(); ctx.moveTo(P[a][0], P[a][1]); ctx.lineTo(P[b][0], P[b][1]); ctx.stroke(); }
      }
      order.forEach(function (ix) {
        ctx.strokeStyle = 'rgba(159,240,226,0.55)'; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(P[ix][0], P[ix][1]); ctx.stroke();
      });
      P.forEach(function (p, ix) {
        var hot = order.indexOf(ix) >= 0;
        ctx.fillStyle = rgba(cols[pts[ix].k], hot ? 1 : 0.62);
        ctx.beginPath(); ctx.arc(p[0], p[1], hot ? 4.6 : 3, 0, 6.2832); ctx.fill();
      });
      var g = ctx.createRadialGradient(qx, qy, 0, qx, qy, 26);
      g.addColorStop(0, 'rgba(255,255,255,0.9)'); g.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(qx, qy, 26, 0, 6.2832); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(qx, qy, 8, 0, 6.2832); ctx.stroke();
      ctx.font = '500 11px "IBM Plex Mono", monospace'; ctx.fillStyle = 'rgba(245,245,247,0.7)';
      ctx.fillText('2,560 numbers per text', 24, h - 22);
    });
  }

  /* ---------------------------------------------------------------- protein: a helix and its residues */
  function protein(c) {
    var AA = 'ACDEFGHIKLMNPQRSTVWY', rnd = seeded(31), seq = [], i;
    for (i = 0; i < 80; i++) seq.push(AA[Math.floor(rnd() * AA.length)]);
    return canvasItem(c, function (ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var n = 44, scan = ((t * 0.00018) % 1) * (n + 6) - 3, rot = t * 0.0011;
      var x0 = w * 0.07, x1 = w * 0.93, cy = h * 0.52, amp = h * 0.2, pts = [];
      for (i = 0; i < n; i++) {
        var u = i / (n - 1), x = lerp(x0, x1, u), th = u * 15 + rot;
        var wob = Math.sin(u * 4 + t * 0.0004) * h * 0.06;
        pts.push({ x: x, y1: cy + wob + Math.sin(th) * amp, y2: cy + wob - Math.sin(th) * amp, z1: Math.cos(th), z2: -Math.cos(th), u: u });
      }
      pts.forEach(function (p, ix) {
        var near = Math.max(0, 1 - Math.abs(ix - scan) / 3.2);
        ctx.strokeStyle = 'rgba(245,245,247,' + (0.07 + 0.35 * near).toFixed(3) + ')'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(p.x, p.y1); ctx.lineTo(p.x, p.y2); ctx.stroke();
      });
      [1, 2].forEach(function (s) {
        pts.forEach(function (p, ix) {
          var y = s === 1 ? p.y1 : p.y2, z = s === 1 ? p.z1 : p.z2, d = (z + 1) / 2;
          var near = Math.max(0, 1 - Math.abs(ix - scan) / 3.2);
          var col = mix(nacre(p.u), [255, 255, 255], near * 0.7);
          ctx.fillStyle = rgba(col, 0.25 + 0.75 * d);
          ctx.beginPath(); ctx.arc(p.x, y, (2.4 + d * 4.2) * (1 + near * 0.5), 0, 6.2832); ctx.fill();
          if (s === 1 && d > 0.55 && ix % 3 === 0) {
            ctx.font = '500 ' + (10 + near * 4) + 'px "IBM Plex Mono", monospace'; ctx.fillStyle = 'rgba(245,245,247,' + (0.35 + near * 0.6).toFixed(3) + ')';
            ctx.fillText(seq[ix], p.x - 4, y - 12);
          }
        });
      });
      // the residue being read
      var si = Math.max(0, Math.min(n - 1, Math.round(scan)));
      ctx.font = '500 11px "IBM Plex Mono", monospace'; ctx.fillStyle = 'rgba(245,245,247,0.7)';
      ctx.fillText('residue ' + (si + 1) + ' of 380 → one vector of 2,560', 24, h - 22);
    });
  }

  /* ---------------------------------------------------------------- GPU: tensor tiles lighting up */
  function gpu(c) {
    return canvasItem(c, function (ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var cols = 14, rows = 12, pad = Math.min(w, h) * 0.1, gw = (w - pad * 2) / cols, gh = (h - pad * 2 - 18) / rows, gap = 4, x, y;
      for (y = 0; y < rows; y++) for (x = 0; x < cols; x++) {
        var d = (x + y * 0.8) / (cols + rows), wave = Math.max(0, 1 - Math.abs(((t * 0.0004) % 1.4) - d) * 5);
        var base = 0.07 + 0.05 * Math.sin(t * 0.0011 + x * 1.3 + y * 0.7);
        var col = nacre(d + 0.1);
        ctx.fillStyle = rgba(wave > 0.02 ? mix(col, [255, 255, 255], wave * 0.5) : [120, 120, 130], Math.min(1, base + wave * 0.9));
        var rx = pad + x * gw + gap / 2, ry = pad + y * gh + gap / 2, rw = gw - gap, rh = gh - gap, r = 5;
        ctx.beginPath(); ctx.moveTo(rx + r, ry); ctx.arcTo(rx + rw, ry, rx + rw, ry + rh, r); ctx.arcTo(rx + rw, ry + rh, rx, ry + rh, r); ctx.arcTo(rx, ry + rh, rx, ry, r); ctx.arcTo(rx, ry, rx + rw, ry, r); ctx.closePath(); ctx.fill();
      }
      ctx.font = '500 11px "IBM Plex Mono", monospace'; ctx.fillStyle = 'rgba(245,245,247,0.6)';
      ctx.fillText('int8 tensor cores · exact 32-bit sums · same bits as the CPU', pad, h - pad * 0.5);
    });
  }

  /* ---------------------------------------------------------------- text pictures: tokens, Lean */
  function node(tag, cls, txt) { var n = doc.createElement(tag); if (cls) n.className = cls; if (txt) n.textContent = txt; return n; }
  function textArt(el) {
    var toks = [' Paris', '.', ' The', ' capital', ' of', ' Germany', ' is', ' Berlin', '.', ' The', ' capital', ' of'];
    var timers = [], it = { el: el, visible: false, text: true };
    function build(final) {
      el.textContent = '';
      el.appendChild(node('span', 'c', '// Qwen3-4B · one job · every token committed'));
      el.appendChild(doc.createTextNode('\n\n'));
      el.appendChild(node('span', 'k', 'The capital of France is'));
      var spans = toks.map(function (tk) { var s = node('span', 'tok', tk); if (!final) s.hidden = true; else s.classList.add('ok'); el.appendChild(s); return s; });
      var caret = node('span', 'caret'); el.appendChild(caret);
      var note = node('span', 'note', '12 tokens · 2 executors agree · open to challenge'); el.appendChild(note);
      return { spans: spans, caret: caret };
    }
    function play() {
      timers.forEach(clearTimeout); timers = [];
      var b = build(false), i = 0;
      function next() {
        if (!it.visible) { timers.push(setTimeout(next, 600)); return; }
        if (i < b.spans.length) {
          var s = b.spans[i++]; s.hidden = false;
          timers.push(setTimeout(function () { s.classList.add('ok'); }, 380));
          timers.push(setTimeout(next, 520));
        } else timers.push(setTimeout(play, 4200));
      }
      timers.push(setTimeout(next, 700));
    }
    if (reduce) build(true); else play();
    register(it);
    return it;
  }
  function leanArt(el) {
    var lines = [
      [['c', '-- an illustrative example'], null],
      [['k', 'theorem'], ['f', ' add_comm_example'], ['', ' (a b : Nat) :'], null],
      [['', '    a + b = b + a := '], ['k', 'by'], null],
      [['', '  '], ['f', 'omega'], null]
    ];
    var flat = [];
    lines.forEach(function (l) { l.forEach(function (seg) { if (seg) flat.push(seg); }); flat.push(['', '\n']); });
    var timers = [], it = { el: el, visible: false, text: true };
    function draw(count) {
      el.textContent = '';
      var left = count, i, seg;
      for (i = 0; i < flat.length && left > 0; i++) {
        seg = flat[i];
        var s = seg[1].slice(0, left); left -= seg[1].length;
        el.appendChild(seg[0] ? node('span', seg[0], s) : doc.createTextNode(s));
      }
      if (count < total) el.appendChild(node('span', 'caret'));
      else el.appendChild(node('span', 'note', 'Lean checks the proof · Vearl checks the model'));
    }
    var total = flat.reduce(function (n, s) { return n + s[1].length; }, 0);
    function play() {
      timers.forEach(clearTimeout); timers = [];
      var n = 0;
      (function tick() {
        if (!it.visible) { timers.push(setTimeout(tick, 600)); return; }
        n += 2; draw(Math.min(n, total));
        if (n < total) timers.push(setTimeout(tick, 42)); else timers.push(setTimeout(play, 5200));
      }());
    }
    if (reduce) draw(total); else play();
    register(it);
    return it;
  }

  /* ---------------------------------------------------------------- start everything */
  var makers = { orb: orb, embed: embed, protein: protein, gpu: gpu };
  var orbEl = doc.getElementById('orb'); if (orbEl) makers.orb(orbEl);
  var gpuEl = doc.getElementById('gpu-art'); if (gpuEl) makers.gpu(gpuEl);
  Array.prototype.slice.call(doc.querySelectorAll('[data-art]')).forEach(function (el) {
    var k = el.getAttribute('data-art');
    if (k === 'embed') makers.embed(el);
    else if (k === 'protein') makers.protein(el);
    else if (k === 'text') textArt(el);
    else if (k === 'lean') leanArt(el);
  });

  if ('IntersectionObserver' in window) {
    var vo = new IntersectionObserver(function (es) {
      es.forEach(function (e) { items.forEach(function (it) { if (it.el === e.target) it.visible = e.isIntersecting; }); });
    }, { rootMargin: '80px' });
    items.forEach(function (it) { vo.observe(it.el); });
  } else items.forEach(function (it) { it.visible = true; });

  if (reduce) { items.forEach(function (it) { if (!it.text) paintOnce(it); }); return; }
  var running = false;
  function frame(t) {
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (it.text || !it.visible) continue;
      var c = it.el;
      if (!c.__w && !fit(c)) continue;                       // sizes are cached by the ResizeObserver: no layout read in the loop
      var ctx = c.getContext('2d');
      ctx.setTransform(c.__dpr, 0, 0, c.__dpr, 0, 0);
      var t0 = performance.now();
      it.draw(ctx, c.__w, c.__h, t, it);
      var dt = performance.now() - t0;
      it.ema = it.ema ? it.ema * 0.93 + dt * 0.07 : dt;   // a slow device draws fewer dots rather than dropping frames
      if (it.ema <= 9) it.slow = 0; else if ((it.q || 1) < 3 && ++it.slow > 45) { it.q = (it.q || 1) + 1; it.ema = 0; it.slow = 0; }
    }
    requestAnimationFrame(frame);
  }
  if (!running) { running = true; requestAnimationFrame(frame); }
}());
