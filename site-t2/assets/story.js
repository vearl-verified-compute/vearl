/* Vearl Testnet 2: the sticky "how it is proven" story, and the "catch a cheat" game. */
(function () {
  'use strict';
  var doc = document;
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  function $(s, r) { return (r || doc).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || doc).querySelectorAll(s)); }

  /* ---------------------------------------------------------------- the story */
  var stage = $('#stage'), steps = $$('#steps li');
  if (stage && steps.length) {
    var setStep = function (n) {
      stage.setAttribute('data-step', String(n));
      steps.forEach(function (li, i) { li.classList.toggle('cur', i === n); });
    };
    setStep(0);
    if ('IntersectionObserver' in window) {
      var so = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) setStep(parseInt(e.target.getAttribute('data-step'), 10) || 0); });
      }, { rootMargin: '-42% 0px -42% 0px' });
      steps.forEach(function (li) { so.observe(li); });
    } else steps.forEach(function (li) { li.classList.add('cur'); });
  }

  /* ---------------------------------------------------------------- catch a cheat */
  var strip = $('#strip');
  if (!strip) return;
  var CELLS = 32, cells = [], i;
  for (i = 0; i < CELLS; i++) { var c = doc.createElement('i'); strip.appendChild(c); cells.push(c); }

  var stageChips = $$('#hunt-stages span'), roundEl = $('#hunt-round'), msg = $('#hunt-msg'), btn = $('#hunt-go');
  var stRange = $('#st-range'), stRangeL = $('#st-range-l'), stRounds = $('#st-rounds'), stBytes = $('#st-bytes'), stRerun = $('#st-rerun');
  var aL = $('#a-l'), aR = $('#a-r'), bL = $('#b-l'), bR = $('#b-r');
  var TOTAL = 17, OPS = 649, CHUNKS = 20;
  var timer = null;

  function hex4(seed) { var s = (seed * 2654435761) >>> 0; return ('0000' + (s >>> 8 & 0xffff).toString(16)).slice(-4) + '…'; }
  function setHash(box, v, cls) { box.lastChild.textContent = v; box.className = cls || ''; }
  function fmtBytes(n) { return n < 1000 ? n + ' B' : (n / 1000).toFixed(1) + ' KB'; }
  function setStage(k) { stageChips.forEach(function (s, ix) { s.className = ix === k ? 'on' : ix < k ? 'done' : ''; }); }

  function reset() {
    clearTimeout(timer);
    cells.forEach(function (x) { x.className = ''; });
    setStage(-1);
    roundEl.textContent = 'Round 0 / ' + TOTAL;
    stRange.textContent = String(OPS); stRangeL.textContent = 'operations in doubt';
    stRounds.textContent = '0'; stBytes.textContent = '0 B'; stRerun.textContent = '0';
    [aL, aR, bL, bR].forEach(function (b) { setHash(b, '––––', ''); });
    msg.className = 'hunt-msg';
    msg.textContent = 'Both executors ran the same model on the same text. One of them is about to change a single number.';
  }

  function play() {
    reset();
    btn.disabled = true; btn.textContent = 'Playing…';
    var rangeN = OPS, round = 0, bytes = 0, cheat = Math.floor(Math.random() * OPS), lo = 0;
    var seedBase = (Math.random() * 1e9) | 0;
    // positions inside the strip: the cheat's relative place in the current range
    function show(rel) {
      cells.forEach(function (x, ix) { x.className = 'in' + (ix === Math.min(CELLS - 1, Math.floor(rel * CELLS)) ? ' cheat' : ''); });
    }
    var rel = (cheat - lo) / rangeN;
    show(rel);

    function tick() {
      round++;
      var stg = round <= 10 ? 0 : round <= 15 ? 1 : 2;
      setStage(stg);
      roundEl.textContent = 'Round ' + round + ' / ' + TOTAL;
      stRounds.textContent = String(round);

      if (stg < 2) {
        var half = Math.ceil(rangeN / 2), inLeft = (cheat - lo) < half;
        var h = seedBase + round * 7919;
        if (inLeft) { setHash(aL, hex4(h), 'diff'); setHash(bL, hex4(h + 5), 'diff'); setHash(aR, hex4(h + 1), 'same'); setHash(bR, hex4(h + 1), 'same'); }
        else { setHash(aL, hex4(h), 'same'); setHash(bL, hex4(h), 'same'); setHash(aR, hex4(h + 1), 'diff'); setHash(bR, hex4(h + 6), 'diff'); }
        // dim the half that matches, keep the other
        cells.forEach(function (x, ix) { var left = ix < CELLS / 2; if ((left && !inLeft) || (!left && inLeft)) x.classList.add('out'); });
        bytes += 128; stBytes.textContent = fmtBytes(bytes);
        msg.className = 'hunt-msg';
        msg.innerHTML = '';
        var b1 = doc.createElement('b'); b1.textContent = 'Round ' + round + '. ';
        msg.appendChild(b1);
        msg.appendChild(doc.createTextNode('Both sides post the fingerprint of each half. The ' + (inLeft ? 'right' : 'left') + ' halves match, the ' + (inLeft ? 'left' : 'right') + ' halves differ: keep the ' + (inLeft ? 'left' : 'right') + '.'));
        var newN = inLeft ? half : rangeN - half;
        if (!inLeft) lo += half;
        rangeN = newN;
        if (round === 10) { rangeN = CHUNKS; lo = 0; cheat = Math.floor(Math.random() * CHUNKS); }
        var delay = reduce ? 0 : 900;
        timer = setTimeout(function () {
          stRange.textContent = String(rangeN);
          stRangeL.textContent = round < 10 ? 'operations in doubt' : 'chunks of 1,024 values in doubt';
          show((cheat - lo) / Math.max(1, rangeN));
          next();
        }, delay);
        return;
      }
      if (round === 16) {
        bytes += 4096; stBytes.textContent = fmtBytes(bytes);
        stRange.textContent = '1,024'; stRangeL.textContent = 'values of one chunk, opened';
        cells.forEach(function (x) { x.className = 'in'; });
        cells[Math.floor(Math.random() * CELLS)].classList.add('cheat');
        setHash(aL, hex4(seedBase + 91), 'same'); setHash(aR, 'cell', 'same'); setHash(bL, hex4(seedBase + 92), 'diff'); setHash(bR, 'cell', 'diff');
        msg.textContent = '';
        var b2 = doc.createElement('b'); b2.textContent = 'Round 16. ';
        msg.appendChild(b2); msg.appendChild(doc.createTextNode('The executor that is right opens the chunk where the two disagree: 1,024 values, with their proofs.'));
        timer = setTimeout(next, reduce ? 0 : 1300);
        return;
      }
      // round 17: the judge
      bytes += 7168; stBytes.textContent = fmtBytes(bytes); stRerun.textContent = '1 cell';
      stRange.textContent = '1'; stRangeL.textContent = 'cell in doubt';
      msg.textContent = '';
      var b3 = doc.createElement('b'); b3.textContent = 'Round 17. ';
      msg.appendChild(b3); msg.appendChild(doc.createTextNode('The chain recomputes that one cell from its inputs and the model weights. Executor A matches. Executor B does not.'));
      timer = setTimeout(finish, reduce ? 0 : 1700);
    }
    function next() { tick(); }
    function finish() {
      msg.className = 'hunt-msg end';
      msg.textContent = '';
      var bb = doc.createElement('b'); bb.className = 'bad'; bb.textContent = 'Executor B lies. ';
      msg.appendChild(bb);
      msg.appendChild(doc.createTextNode('Its stake is taken: half goes to Executor A, half is burned. The model was never re-run on the chain, only one cell of it.'));
      btn.disabled = false; btn.textContent = 'Play it again';
    }
    timer = setTimeout(tick, reduce ? 0 : 500);
  }

  btn.addEventListener('click', play);
  reset();
}());
