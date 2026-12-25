/**
 * Echo — skeleton player.
 * Replays a real signer (hand, arm and face points from the CC BY training
 * datasets) as an animated skeleton.  Used by the sign dictionary (/signs)
 * and by prompted recording on /contribute.
 *
 *   const p = EchoPlayer.create(canvas);  p.setDemo(frames);  p.setSpeed(0.5);
 */
(() => {
  'use strict';

  function create(canvas) {
    // ---------------------------------------------------------------------
    const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
      [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
    const P = (k) => 42 + k; // pose points: 0 nose, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists
    const ARMS = [[P(5), P(6)], [P(5), P(7)], [P(7), P(9)], [P(6), P(8)], [P(8), P(10)]];
    const FPS = 30;

    const ctx = canvas.getContext('2d');
    let frames = [];
    let fit = null;
    let speed = 1;
    let t0 = performance.now();
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const seen = ([x, y]) => x !== 0 || y !== 0;

    // Hold a hand's last position through short tracking dropouts.
    function fillGaps(raw) {
      const out = raw.map((f) => f.map((p) => p.slice()));
      for (const [a, b] of [[0, 21], [21, 42], [42, 53], [53, 63]]) {
        let last = null;
        let gap = 0;
        for (const f of out) {
          if (f.slice(a, b).some(seen)) {
            last = f.slice(a, b).map((p) => p.slice());
            gap = 0;
          } else if (last && gap < 4) {
            gap += 1;
            for (let i = a; i < b; i += 1) f[i] = last[i - a].slice();
          }
        }
      }
      return out;
    }

    function computeFit(fr) {
      const pts = fr.flat().filter(seen);
      if (!pts.length) return null;
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const W = canvas.width;
      const H = canvas.height;
      const span = Math.max(maxX - minX, maxY - minY, 0.05);
      const s = (0.78 * Math.min(W, H)) / span;
      return { s, ox: W / 2 - ((minX + maxX) / 2) * s, oy: H / 2 - ((minY + maxY) / 2) * s, span };
    }

    let paused = false;

    function setDemo(raw) {
      frames = fillGaps(raw || []);
      fit = computeFit(frames);
      t0 = performance.now();
    }

    function frameAt(pos) {
      const i = Math.floor(pos);
      const j = Math.min(i + 1, frames.length - 1);
      const w = pos - i;
      return frames[i].map((p, k) => {
        const q = frames[j][k];
        if (!seen(p)) return q;
        if (!seen(q)) return p;
        return [p[0] + (q[0] - p[0]) * w, p[1] + (q[1] - p[1]) * w];
      });
    }

    function draw(now) {
      requestAnimationFrame(draw);
      if (paused) return;
      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      if (!frames.length || !fit) return;

      let f;
      if (frames.length === 1) {
        f = frames[0];
      } else {
        const hold = 0.7; // pause at the end before looping
        const dur = frames.length / FPS / speed;
        // The animation timestamp can be a little older than t0 (set by setDemo).
        const t = (Math.max(0, now - t0) / 1000) % (dur + hold);
        f = frameAt(Math.min(frames.length - 1, (t / dur) * (frames.length - 1)));
      }
      const breathe = frames.length === 1 && !reduceMotion ? 1 + Math.sin(now / 900) * 0.012 : 1;
      const X = (p) => W / 2 + (p[0] * fit.s + fit.ox - W / 2) * breathe;
      const Y = (p) => H / 2 + (p[1] * fit.s + fit.oy - H / 2) * breathe;
      const unit = fit.s * fit.span / 100; // stroke widths scale with the figure

      // Head and body
      const nose = f[P(0)];
      if (seen(nose) && seen(f[P(5)]) && seen(f[P(6)])) {
        const shoulderW = Math.hypot(f[P(5)][0] - f[P(6)][0], f[P(5)][1] - f[P(6)][1]);
        const r = shoulderW * 0.34 * fit.s;
        ctx.strokeStyle = 'rgba(245,245,247,0.22)';
        ctx.lineWidth = Math.max(2, unit * 0.9);
        ctx.beginPath();
        ctx.ellipse(X(nose), Y(nose) - r * 0.1, r * 0.82, r, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'rgba(245,245,247,0.32)';
      ctx.lineWidth = Math.max(3, unit * 1.6);
      for (const [a, b] of ARMS) {
        if (!seen(f[a]) || !seen(f[b])) continue;
        ctx.beginPath();
        ctx.moveTo(X(f[a]), Y(f[a]));
        ctx.lineTo(X(f[b]), Y(f[b]));
        ctx.stroke();
      }
      // forearm to the tracked hand
      for (const [w, h] of [[P(9), 0], [P(10), 21]]) {
        const hand = f[h];
        if (!seen(f[w]) || !seen(hand)) continue;
        ctx.beginPath();
        ctx.moveTo(X(f[w]), Y(f[w]));
        ctx.lineTo(X(hand), Y(hand));
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(245,245,247,0.45)';
      for (let k = 53; k < 63; k += 1) {
        if (!seen(f[k])) continue;
        ctx.beginPath();
        ctx.arc(X(f[k]), Y(f[k]), Math.max(1.5, unit * 0.45), 0, Math.PI * 2);
        ctx.fill();
      }

      // Hands
      for (const start of [0, 21]) {
        const hand = f.slice(start, start + 21);
        if (!hand.some(seen)) continue;
        ctx.strokeStyle = '#ff5b14';
        ctx.lineWidth = Math.max(2.5, unit * 0.95);
        ctx.shadowColor = 'rgba(255,91,20,0.55)';
        ctx.shadowBlur = 14;
        for (const [a, b] of HAND) {
          ctx.beginPath();
          ctx.moveTo(X(hand[a]), Y(hand[a]));
          ctx.lineTo(X(hand[b]), Y(hand[b]));
          ctx.stroke();
        }
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#f5f5f7';
        for (const p of hand) {
          ctx.beginPath();
          ctx.arc(X(p), Y(p), Math.max(2, unit * 0.62), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    requestAnimationFrame(draw);

    return {
      setDemo,
      setSpeed(v) { speed = v; t0 = performance.now(); },
      // Hidden (a closed sheet on a phone): stop drawing; play from the start when shown again.
      setPaused(v) {
        if (paused && !v) t0 = performance.now();
        paused = Boolean(v);
      },
      get speed() { return speed; },
      get empty() { return !frames.length; },
    };
  }

  window.EchoPlayer = { create };
})();
