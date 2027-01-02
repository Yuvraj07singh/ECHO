/* Echo engine: hand-shape features and the small NumPy-style networks (hand shapes, ISL letters).
 * Port of echo/pipeline/handshape.py and echo/pipeline/letters.py.  Weights come from the
 * model's .npz, converted at build time to <name>.json (shapes, labels) + <name>.bin (float32).
 */
(function (root) {
  'use strict';

  const PAIRS = [];
  for (let i = 0; i < 21; i += 1) for (let j = i + 1; j < 21; j += 1) PAIRS.push([i, j]);
  const FEATURE_DIM = 42 + PAIRS.length; // 252

  /** Palm size of (21, 2) points given as [[x, y], ...]: mean wrist -> MCP distance. */
  function palmScale(p) {
    let s = 0;
    for (const k of [5, 9, 13, 17]) s += Math.hypot(p[k][0] - p[0][0], p[k][1] - p[0][1]);
    return s / 4;
  }

  /** Features for one hand's isotropic points [[x, y] x 21] -> Float64Array(252). */
  function handFeatures(p) {
    const s = palmScale(p) + 1e-6;
    const q = p.map(([x, y]) => [(x - p[0][0]) / s, (y - p[0][1]) / s]);
    const f = new Float64Array(FEATURE_DIM);
    for (let i = 0; i < 21; i += 1) {
      f[i * 2] = q[i][0];
      f[i * 2 + 1] = q[i][1];
    }
    PAIRS.forEach(([i, j], k) => { f[42 + k] = Math.hypot(q[i][0] - q[j][0], q[i][1] - q[j][1]); });
    return f;
  }

  /** Load <base>.json + <base>.bin (written by scripts/build_static.py). */
  async function loadArrays(base) {
    // The release (?v=) the worker was started with, so a kept copy is replaced by a new one.
    const q = (root.location && root.location.search) || '';
    const meta = await (await fetch(`${base}.json${q}`)).json();
    let buf;
    if (root.EchoAssets) {
      const b = await root.EchoAssets.bytes(`${base}.bin${q}`, { label: 'hand shapes' });
      buf = b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? b.buffer : b.slice().buffer;
    } else {
      buf = await (await fetch(`${base}.bin${q}`)).arrayBuffer();
    }
    const arrays = {};
    for (const [name, a] of Object.entries(meta.arrays)) {
      arrays[name] = { data: new Float32Array(buf, a.offset, a.size), shape: a.shape };
    }
    return { meta, arrays };
  }

  /** Dense ReLU network with a softmax on top (weights W{i} (in, out), b{i}). */
  class MLP {
    constructor({ meta, arrays }) {
      this.mean = arrays.mean.data;
      this.std = arrays.std.data;
      this.layers = [];
      for (let i = 0; arrays[`W${i}`]; i += 1) this.layers.push([arrays[`W${i}`], arrays[`b${i}`].data]);
      this.labels = meta.labels;
      this.meta = meta.meta || {};
    }

    forward(x) {
      let h = new Float64Array(x.length);
      for (let i = 0; i < x.length; i += 1) h[i] = (x[i] - this.mean[i]) / this.std[i];
      this.layers.forEach(([W, b], k) => {
        const [nin, nout] = W.shape;
        const out = new Float64Array(nout);
        for (let o = 0; o < nout; o += 1) out[o] = b[o];
        for (let i = 0; i < nin; i += 1) {
          const v = h[i];
          if (v === 0) continue;
          const row = i * nout;
          for (let o = 0; o < nout; o += 1) out[o] += v * W.data[row + o];
        }
        if (k < this.layers.length - 1) for (let o = 0; o < nout; o += 1) if (out[o] < 0) out[o] = 0;
        h = out;
      });
      let mx = -Infinity;
      for (const v of h) mx = Math.max(mx, v);
      let sum = 0;
      const e = h.map((v) => { const z = Math.exp(v - mx); sum += z; return z; });
      return e.map((v) => v / sum);
    }
  }

  class HandshapeModel extends MLP {
    /** Class probabilities for one hand's isotropic points. */
    predictProba(points) { return this.forward(handFeatures(points)); }
  }

  // ---- ISL letters (two hands) ------------------------------------------------------------
  const LETTER_FEATURE_DIM = 2 * 252 + 2 + 2 * 42 + 2;
  const clip8 = (v) => Math.max(-8, Math.min(8, v));

  /** hands: [pts0, pts1] ((21, 2) each, left-to-right), present: [bool, bool]. */
  function twoHandFeatures(hands, present) {
    const f = new Float64Array(LETTER_FEATURE_DIM);
    const zero = () => Array.from({ length: 21 }, () => [0, 0]);
    const p = [present[0] ? hands[0] : zero(), present[1] ? hands[1] : zero()];
    [0, 1].forEach((k) => { if (present[k]) f.set(handFeatures(p[k]), k * 252); });
    const both = present[0] && present[1] ? 1 : 0;
    const s0 = palmScale(p[0]) + 1e-6;
    const s1 = palmScale(p[1]) + 1e-6;
    const w0 = p[0][0];
    const w1 = p[1][0];
    let o = 504;
    f[o] = clip8((w1[0] - w0[0]) / (0.5 * (s0 + s1))) * both;
    f[o + 1] = clip8((w1[1] - w0[1]) / (0.5 * (s0 + s1))) * both;
    o += 2;
    for (let i = 0; i < 21; i += 1) {
      f[o + i * 2] = clip8((p[1][i][0] - w0[0]) / s0) * both;
      f[o + i * 2 + 1] = clip8((p[1][i][1] - w0[1]) / s0) * both;
    }
    o += 42;
    for (let i = 0; i < 21; i += 1) {
      f[o + i * 2] = clip8((p[0][i][0] - w1[0]) / s1) * both;
      f[o + i * 2 + 1] = clip8((p[0][i][1] - w1[1]) / s1) * both;
    }
    o += 42;
    f[o] = present[0] ? 1 : 0;
    f[o + 1] = present[1] ? 1 : 0;
    for (let i = 0; i < f.length; i += 1) if (!Number.isFinite(f[i])) f[i] = 0;
    return f;
  }

  const meanX = (h) => h.reduce((a, q) => a + q[0], 0) / h.length;

  /** Flip left/right: x -> -x, then hands re-ordered left-to-right. */
  function mirrorHands(hands, present) {
    let p = hands.map((h) => h.map(([x, y]) => [-x, y]));
    const pr = present.slice();
    if (pr[0] && pr[1] && meanX(p[1]) < meanX(p[0])) p = [p[1], p[0]];
    return [p, pr];
  }

  /** Echo's frame -> [[left-to-right isotropic hands], [present, present]]. */
  function handsFromFrame(frame, aspect) {
    const found = [];
    for (const a of [0, 63]) {
      let any = false;
      for (let i = a; i < a + 63; i += 3) if (frame[i] !== 0 || frame[i + 1] !== 0) { any = true; break; }
      if (!any) continue;
      const h = [];
      for (let k = 0; k < 21; k += 1) h.push([frame[a + k * 3], frame[a + k * 3 + 1] * aspect]);
      found.push(h);
    }
    found.sort((x, y) => meanX(x) - meanX(y));
    const zero = () => Array.from({ length: 21 }, () => [0, 0]);
    const pts = [found[0] || zero(), found[1] || zero()];
    return [pts, [found.length > 0, found.length > 1]];
  }

  class LettersModel extends MLP {
    predictProba(hands, present) {
      const [mh, mp] = mirrorHands(hands, present);
      const a = this.forward(twoHandFeatures(hands, present));
      const b = this.forward(twoHandFeatures(mh, mp));
      return a.map((v, i) => 0.5 * (v + b[i]));
    }

    /** (T, 189) -> [letter index or -1 per frame, confidence per frame, probabilities, hand in view]. */
    track(frames, aspect) {
      const T = frames.length;
      const pts = [];
      const pr = [];
      // While someone spells, the same frames are read again and again: each is worked out once.
      if (!this.memo || this.memoAspect !== aspect) { this.memo = new WeakMap(); this.memoAspect = aspect; }
      const notes = frames.map((f) => {
        let n = this.memo.get(f);
        if (!n) { n = { hands: handsFromFrame(f, aspect), prob: null }; this.memo.set(f, n); }
        return n;
      });
      for (const n of notes) { pts.push(n.hands[0]); pr.push(n.hands[1]); }
      const probs = new Array(T).fill(null);
      const has = pr.map((p) => p[0] || p[1]);
      const idx = new Array(T).fill(-1);
      const conf = new Float64Array(T);
      if (!has.some(Boolean)) return [idx, conf, probs, has];
      for (let t = 0; t < T; t += 1) {
        if (!(pr[t][0] || pr[t][1])) continue;
        const prob = notes[t].prob || (notes[t].prob = this.predictProba(pts[t], pr[t]));
        probs[t] = prob;
        let k = 0;
        for (let i = 1; i < prob.length; i += 1) if (prob[i] > prob[k]) k = i;
        idx[t] = k;
        conf[t] = prob[k];
      }
      const move = new Float64Array(T);
      for (let t = 1; t < T; t += 1) {
        const same = (pr[t][0] + pr[t][1]) === (pr[t - 1][0] + pr[t - 1][1]);
        if (!same) { move[t] = 1; continue; }
        let d = 0;
        for (let h = 0; h < 2; h += 1) for (let k = 0; k < 21; k += 1) for (let c = 0; c < 2; c += 1) d += Math.abs(pts[t][h][k][c] - pts[t - 1][h][k][c]);
        move[t] = d / 84 / Math.max(palmScale(pts[t][0]), 1e-3);
      }
      const sm = new Float64Array(T);
      for (let t = 0; t < T; t += 1) sm[t] = ((t > 0 ? move[t - 1] : 0) + move[t] + (t < T - 1 ? move[t + 1] : 0)) / 3;
      for (let t = 0; t < T; t += 1) if (conf[t] < LettersModel.LETTER_ON || sm[t] > LettersModel.STILL) idx[t] = -1;
      return [idx, conf, probs, has];
    }

    spellingScore(frames, aspect) {
      const [idx] = this.track(frames, aspect);
      return idx.length ? idx.filter((k) => k >= 0).length / idx.length : 0;
    }

    /** Held letters in order -> [TEXT, confidence] or null. */
    spell(frames, aspect) {
      const [idx, conf] = this.track(frames, aspect);
      const runs = this.runs(idx);
      if (!runs.length) return null;
      const confs = runs.map(([, start, end]) => {
        let s = 0;
        for (let i = start; i <= end; i += 1) s += conf[i];
        return s / (end - start + 1);
      });
      return [runs.map(([k]) => this.labels[k]).join('').toUpperCase(), confs.reduce((a, b) => a + b, 0) / confs.length];
    }

    /** Letters held for HELD_RUN frames or more -> [each one's probabilities, share of the hands' time]. */
    held(frames, aspect) {
      const [idx, , probs, has] = this.track(frames, aspect);
      const runs = this.runs(idx, LettersModel.HELD_GAP).filter(([, start, , last]) => last - start + 1 >= LettersModel.HELD_RUN);
      if (!runs.length) return [[], 0];
      let time = 0;
      const means = runs.map(([, start, , last]) => {
        const mean = new Array(this.labels.length).fill(0);
        for (let i = start; i <= last; i += 1) if (probs[i]) for (let k = 0; k < mean.length; k += 1) mean[k] += probs[i][k];
        time += last - start + 1;
        return mean.map((v) => v / (last - start + 1));
      });
      return [means, time / Math.max(1, has.filter(Boolean).length)];
    }

    /** Per-frame letters -> [letter, first frame, end of its first stretch, last frame] for each hold. */
    runs(idx, gap = 4) {
      const sm = idx.slice();
      for (let t = 0; t < idx.length; t += 1) {
        const w = idx.slice(Math.max(0, t - 2), t + 3).filter((k) => k >= 0);
        if (!w.length) continue;
        const counts = new Map();
        for (const k of w) counts.set(k, (counts.get(k) || 0) + 1);
        let best = -1;
        let bestN = 0;
        for (const k of [...counts.keys()].sort((a, b) => a - b)) if (counts.get(k) > bestN) { best = k; bestN = counts.get(k); }
        sm[t] = idx[t] >= 0 || bestN >= 3 ? best : -1;
      }
      const runs = [];
      let t = 0;
      while (t < sm.length) {
        const k = sm[t];
        let end = t;
        while (end + 1 < sm.length && sm[end + 1] === k) end += 1;
        if (k >= 0 && end - t + 1 >= LettersModel.MIN_RUN) {
          const last = runs[runs.length - 1];
          if (last && last[0] === k && t - last[3] <= gap) last[3] = end;
          else runs.push([k, t, end, end]);
        }
        t = end + 1;
      }
      return runs;
    }
  }
  LettersModel.LETTER_ON = 0.45;
  LettersModel.STILL = 0.12;
  LettersModel.HELD_GAP = 10;
  LettersModel.HELD_RUN = 9;
  LettersModel.MIN_RUN = 5;

  root.EchoHandshape = { handFeatures, palmScale, loadArrays, HandshapeModel, LettersModel, FEATURE_DIM };
})(typeof self !== 'undefined' ? self : this);
