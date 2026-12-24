/* Camera check: the first time the camera starts (and whenever "Camera check" is pressed), a
   short live checklist on the camera view: face, shoulders, hands, light, tracking speed.
   Most "it doesn't see my hands" moments are framing or light; this fixes them up front. */
(() => {
  'use strict';

  const E = window.Echo;
  const { el } = E;
  const DONE_KEY = 'echo_coach_done_v1';
  // Landmark vector layout (core.js): 2 hands × 21 × 3, then pose points
  // [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16] × 3, then 10 face points × 3.
  const SHOULDER_L = 126 + 5 * 3;
  const SHOULDER_R = 126 + 6 * 3;
  const FACE = 126 + 11 * 3;

  const CHECKS = [
    { key: 'face', label: 'Face in view', hint: 'Face the camera.' },
    { key: 'shoulders', label: 'Shoulders in view', hint: 'Move back until your shoulders are in the picture.' },
    { key: 'hands', label: 'Hands in view', hint: 'Raise both hands to chest height, in the picture.' },
    { key: 'light', label: 'Enough light', hint: 'Turn on a light or face a window. Avoid a bright window behind you.' },
    { key: 'speed', label: 'Tracking speed', hint: 'Tracking is slow here: close other apps and tabs, or use a newer browser.' },
  ];

  function done() {
    try {
      return localStorage.getItem(DONE_KEY) === '1';
    } catch (_) {
      return false;
    }
  }

  function markDone() {
    try {
      localStorage.setItem(DONE_KEY, '1');
    } catch (_) {}
  }

  /** create({ stage, video }) → { start(force), feed(trackedFrame), stop() } */
  function create(opts) {
    const box = el('div', 'coach hidden');
    box.setAttribute('role', 'status');
    box.setAttribute('aria-live', 'polite');
    const head = el('div', 'coach-head');
    head.append(el('span', 'coach-title', 'Camera check'));
    const skip = el('button', 'coach-skip', 'Got it');
    skip.type = 'button';
    head.append(skip);
    const list = el('ul', 'coach-list');
    const rows = {};
    CHECKS.forEach((c) => {
      const li = el('li', 'coach-row');
      li.append(el('span', 'coach-mark', ''), el('span', '', c.label));
      rows[c.key] = li;
      list.append(li);
    });
    const hint = el('p', 'coach-hint', 'Checking…');
    box.append(head, list, hint);
    opts.stage.append(box);

    const sample = document.createElement('canvas');
    sample.width = 32;
    sample.height = 24;
    const sctx = sample.getContext('2d', { willReadFrequently: true });

    let running = false;
    let recent = [];       // last ~1.5 s of tracked frames: {face, shoulders, hands, t}
    let light = null;
    let lightTimer = null;
    let okSince = 0;
    let closeTimer = null;
    let firstFrameAt = 0;

    function measureLight() {
      const v = opts.video;
      if (!v.videoWidth) return;
      try {
        sctx.drawImage(v, 0, 0, 32, 24);
        const px = sctx.getImageData(0, 0, 32, 24).data;
        let sum = 0;
        for (let i = 0; i < px.length; i += 4) sum += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
        light = sum / (px.length / 4);
      } catch (_) {
        light = null;
      }
    }

    const inPicture = (vec, o) => vec[o] > 0.01 && vec[o] < 0.99 && vec[o + 1] > 0.01 && vec[o + 1] < 0.99;

    function status() {
      const now = performance.now();
      recent = recent.filter((f) => now - f.t < 1500);
      const n = recent.length;
      const share = (k) => (n ? recent.filter((f) => f[k]).length / n : 0);
      const fps = n / 1.5;
      return {
        face: share('face') >= 0.6,
        shoulders: share('shoulders') >= 0.6,
        hands: share('hands') >= 0.4,
        light: light === null ? true : light >= 55,
        speed: now - firstFrameAt < 2500 ? true : fps >= 8,
      };
    }

    function render() {
      if (closeTimer) return; // "All set" is showing
      if (!firstFrameAt) {
        // Hand tracking is still starting: don't tell people to move yet.
        hint.textContent = 'Starting hand tracking…';
        return;
      }
      const st = status();
      let first = null;
      CHECKS.forEach((c) => {
        rows[c.key].classList.toggle('ok', st[c.key]);
        if (!st[c.key] && !first) first = c;
      });
      const now = performance.now();
      if (first) {
        okSince = 0;
        hint.textContent = first.hint;
        box.classList.remove('all-ok');
        return;
      }
      if (!okSince) okSince = now;
      hint.textContent = 'Looks good…';
      if (now - okSince > 1200) {
        hint.textContent = 'All set. Start signing.';
        box.classList.add('all-ok');
        markDone();
        closeTimer = setTimeout(stop, 1600);
      }
    }

    function start(force = false) {
      if (running || (!force && done())) return;
      running = true;
      recent = [];
      light = null;
      okSince = 0;
      firstFrameAt = 0;
      clearTimeout(closeTimer);
      closeTimer = null;
      hint.textContent = 'Checking…';
      box.classList.remove('hidden', 'all-ok');
      measureLight();
      lightTimer = setInterval(() => {
        measureLight();
        render();
      }, 700);
    }

    function stop() {
      running = false;
      clearInterval(lightTimer);
      clearTimeout(closeTimer);
      closeTimer = null;
      box.classList.add('hidden');
    }

    skip.addEventListener('click', () => {
      markDone();
      stop();
    });

    function feed(r) {
      if (!running || !r || !r.vector) return;
      const v = r.vector;
      if (!firstFrameAt) firstFrameAt = performance.now();
      recent.push({
        t: performance.now(),
        hands: !!r.hands,
        face: v[FACE] !== 0 || v[FACE + 1] !== 0,
        shoulders: inPicture(v, SHOULDER_L) && inPicture(v, SHOULDER_R),
      });
      if (recent.length % 6 === 0) render();
    }

    return { start, stop, feed, get running() { return running; } };
  }

  window.EchoCoach = { create };
})();
