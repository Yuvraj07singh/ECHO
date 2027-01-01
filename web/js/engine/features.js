/* Echo engine: features for moving signs, and the live sign cutter.
 * A line-for-line port of echo/pipeline/sequence.py (clip_features, active_span, SignSegmenter),
 * so the browser reads signs exactly as the server does.  Frames are Echo's 189-number vectors:
 *   0:63 left hand, 63:126 right hand (21 x (x, y, z)), 126:159 pose (11 points), 159:189 face (10).
 */
(function (root) {
  'use strict';

  const SEQ_LEN = 32;
  const SPELLING_LABEL = '__spelling__';
  const POSE_PAIRS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]];
  const FACE_PAIRS = [[1, 4], [2, 5]];
  const SHOULDERS = [5, 6];
  const PARTS = [[0, 21], [63, 21], [126, 11], [159, 10]]; // [offset, points]: lh, rh, pose, face

  /** One part of every frame, y multiplied by aspect: [T][K*3] as Float64Arrays. */
  function part(seq, which, aspect) {
    const [off, k] = PARTS[which];
    return seq.map((f) => {
      const out = new Float64Array(k * 3);
      for (let i = 0; i < k; i += 1) {
        out[i * 3] = f[off + i * 3];
        out[i * 3 + 1] = f[off + i * 3 + 1] * aspect;
        out[i * 3 + 2] = f[off + i * 3 + 2];
      }
      return out;
    });
  }

  /** Frames where the part was detected (any x or y non-zero). */
  function present(points) {
    return points.map((p) => {
      for (let i = 0; i < p.length; i += 3) if (p[i] !== 0 || p[i + 1] !== 0) return true;
      return false;
    });
  }

  function handPresent(frame, off) {
    for (let i = off; i < off + 63; i += 3) if (frame[i] !== 0 || frame[i + 1] !== 0) return true;
    return false;
  }

  /** First/last frame with any hand visible (padded), or null. */
  function activeSpan(seq, pad = 2) {
    let first = -1;
    let last = -1;
    for (let t = 0; t < seq.length; t += 1) {
      if (handPresent(seq[t], 0) || handPresent(seq[t], 63)) {
        if (first < 0) first = t;
        last = t;
      }
    }
    if (first < 0) return null;
    return [Math.max(0, first - pad), Math.min(seq.length, last + 1 + pad)];
  }

  /** Linearly fill short dropouts of a tracked part (edges are held). */
  function fillGaps(points, pres) {
    const n = points.length;
    const good = [];
    for (let t = 0; t < n; t += 1) if (pres[t]) good.push(t);
    if (good.length === n || good.length === 0) return points;
    const out = points.map((p) => p.slice());
    let g = 0;
    for (let t = 0; t < n; t += 1) {
      if (pres[t]) continue;
      while (g < good.length && good[g] < t) g += 1;
      const next = g < good.length ? good[g] : -1;
      const prev = g > 0 ? good[g - 1] : -1;
      const row = out[t];
      if (prev < 0) row.set(points[next]);
      else if (next < 0) row.set(points[prev]);
      else {
        const w = (t - prev) / (next - prev);
        const a = points[prev];
        const b = points[next];
        for (let j = 0; j < row.length; j += 1) row[j] = a[j] + (b[j] - a[j]) * w;
      }
    }
    return out;
  }

  /** Resample rows (T, F) to (length, F) by linear interpolation in time (numpy.linspace positions). */
  function resample(rows, length) {
    const T = rows.length;
    if (length === T) return rows;
    const step = length > 1 ? (T - 1) / (length - 1) : 0;
    const out = [];
    for (let i = 0; i < length; i += 1) {
      const pos = i === length - 1 && length > 1 ? T - 1 : i * step;
      const lo = Math.floor(pos);
      const hi = Math.min(lo + 1, T - 1);
      const w = pos - lo;
      const a = rows[lo];
      const b = rows[hi];
      const r = new Float64Array(a.length);
      for (let j = 0; j < a.length; j += 1) r[j] = a[j] * (1 - w) + b[j] * w;
      out.push(r);
    }
    return out;
  }

  function sumTrue(a) {
    let n = 0;
    for (const v of a) if (v) n += 1;
    return n;
  }

  /** Wrist movement (sum of |dx| + |dy| between consecutive seen frames). */
  function motion(h, p) {
    if (sumTrue(p) < 2) return 0;
    let prev = null;
    let total = 0;
    for (let t = 0; t < h.length; t += 1) {
      if (!p[t]) continue;
      if (prev) total += Math.abs(h[t][0] - prev[0]) + Math.abs(h[t][1] - prev[1]);
      prev = h[t];
    }
    return total;
  }

  function swapPoints(rows, pairs) {
    for (const r of rows) {
      for (const [a, b] of pairs) {
        for (let c = 0; c < 3; c += 1) {
          const t = r[a * 3 + c];
          r[a * 3 + c] = r[b * 3 + c];
          r[b * 3 + c] = t;
        }
      }
    }
  }

  /**
   * (T, 189) frames -> (length, 422) features as an array of Float64Array rows, or null when no hand
   * is visible anywhere.  length = null keeps every frame (fingerspelling / the fluent reader).
   */
  function clipFeatures(seqIn, aspect, useFace = true, length = SEQ_LEN) {
    const span = activeSpan(seqIn);
    if (!span) return null;
    const seq = seqIn.slice(span[0], span[1]);
    const T = seq.length;
    let lh = part(seq, 0, aspect);
    let rh = part(seq, 1, aspect);
    const pose = part(seq, 2, aspect);
    const face = part(seq, 3, aspect);
    let lp = present(lh);
    let rp = present(rh);
    const pp = present(pose);
    const fp = present(face);

    // Dominant hand = the one seen more (ties: the one that moves more).
    const ln = sumTrue(lp);
    const rn = sumTrue(rp);
    const mirror = ln > rn || (ln === rn && motion(lh, lp) > motion(rh, rp));
    if (mirror) {
      [lh, rh] = [rh, lh];
      [lp, rp] = [rp, lp];
      for (const rows of [lh, rh, pose, face]) for (const r of rows) for (let i = 0; i < r.length; i += 3) r[i] = -r[i];
      swapPoints(pose, POSE_PAIRS);
      swapPoints(face, FACE_PAIRS);
    }

    // Body frame of reference: shoulder centre and width (fallbacks: face, hand).
    let cx = 0;
    let cy = 0;
    let scale = 0;
    if (pp.some(Boolean)) {
      let n = 0;
      for (let t = 0; t < T; t += 1) {
        if (!pp[t]) continue;
        const r = pose[t];
        const [a, b] = SHOULDERS;
        cx += r[a * 3] + r[b * 3];
        cy += r[a * 3 + 1] + r[b * 3 + 1];
        scale += Math.hypot(r[a * 3] - r[b * 3], r[a * 3 + 1] - r[b * 3 + 1]);
        n += 1;
      }
      cx /= 2 * n;
      cy /= 2 * n;
      scale /= n;
    } else if (fp.some(Boolean)) {
      let n = 0;
      let m = 0;
      for (let t = 0; t < T; t += 1) {
        if (!fp[t]) continue;
        const r = face[t];
        for (let k = 0; k < 10; k += 1) {
          cx += r[k * 3];
          cy += r[k * 3 + 1];
        }
        scale += Math.hypot(r[3] - r[12], r[4] - r[13]);
        n += 10;
        m += 1;
      }
      cx /= n;
      cy /= n;
      scale = (3 * scale) / m;
    } else {
      let n = 0;
      let m = 0;
      const hands = [];
      for (let t = 0; t < T; t += 1) if (rp[t]) hands.push(rh[t]);
      for (let t = 0; t < T; t += 1) if (lp[t]) hands.push(lh[t]);
      for (const h of hands) {
        for (let k = 0; k < 21; k += 1) {
          cx += h[k * 3];
          cy += h[k * 3 + 1];
        }
        scale += Math.hypot(h[27] - h[0], h[28] - h[1]);
        n += 21;
        m += 1;
      }
      cx /= n;
      cy = cy / n - 0.3;
      scale = (6 * scale) / m;
    }
    scale = Math.max(scale, 1e-3);

    const body = (rows) => rows.map((r) => {
      const q = new Float64Array(r.length);
      for (let i = 0; i < r.length; i += 3) {
        q[i] = (r[i] - cx) / scale;
        q[i + 1] = (r[i + 1] - cy) / scale;
        q[i + 2] = r[i + 2] / scale;
      }
      return q;
    });
    const rhN = body(fillGaps(rh, rp));
    const lhN = body(fillGaps(lh, lp));
    const poseN = body(fillGaps(pose, pp));
    const faceN = body(fillGaps(face, fp));
    const lAny = lp.some(Boolean);
    const zeroFace = !fp.some(Boolean) || !useFace;
    const zeroPose = !pp.some(Boolean);

    // Dominant-hand shape, independent of where the hand is.
    const local = (h) => {
      const palm = Math.hypot(h[27] - h[0], h[28] - h[1]) + 1e-4;
      const q = new Float64Array(63);
      for (let i = 0; i < 63; i += 3) {
        q[i] = (h[i] - h[0]) / palm;
        q[i + 1] = (h[i + 1] - h[1]) / palm;
        q[i + 2] = (h[i + 2] - h[2]) / palm;
      }
      return q;
    };

    let rows = [];
    for (let t = 0; t < T; t += 1) {
      const row = new Float64Array(296);
      row.set(rhN[t], 0);
      if (lAny) row.set(lhN[t], 63);
      row.set(local(rhN[t]), 126);
      if (lAny) row.set(local(lhN[t]), 189);
      if (!zeroPose) for (let k = 0; k < 11; k += 1) { row[252 + k * 2] = poseN[t][k * 3]; row[253 + k * 2] = poseN[t][k * 3 + 1]; }
      if (!zeroFace) for (let k = 0; k < 10; k += 1) { row[274 + k * 2] = faceN[t][k * 3]; row[275 + k * 2] = faceN[t][k * 3 + 1]; }
      row[294] = rp[t] ? 1 : 0;
      row[295] = lp[t] ? 1 : 0;
      rows.push(row);
    }
    if (length != null) rows = resample(rows, length);
    const out = [];
    for (let t = 0; t < rows.length; t += 1) {
      const f = new Float64Array(422);
      f.set(rows[t], 0);
      const prev = rows[t > 0 ? t - 1 : 0];
      for (let j = 0; j < 126; j += 1) f[296 + j] = rows[t][j] - prev[j];
      out.push(f);
    }
    return out;
  }

  /** Rows -> one Float32Array for a model input of shape [1, T, F]. */
  function flatten(rows) {
    const F = rows[0].length;
    const out = new Float32Array(rows.length * F);
    rows.forEach((r, t) => out.set(r, t * F));
    return out;
  }

  /** Cut a live landmark stream into single-sign clips (see echo/pipeline/sequence.py). */
  class SignSegmenter {
    constructor() { this.reset(); }

    reset() {
      this.frames = [];
      this.recording = false;
      this.moving = false;
      this.movingFrames = 0;
      this.stillSince = null;
      this.absent = 0;
      this.last = null;
      this.started = 0;
    }

    static wrists(frame, aspect) {
      const out = [];
      let palm = 0;
      for (const start of [0, 63]) {
        if (!handPresent(frame, start)) continue;
        const p = (k) => [frame[start + k * 3], frame[start + k * 3 + 1] * aspect];
        let x = 0;
        let y = 0;
        for (const k of [0, 5, 9, 13, 17]) { const q = p(k); x += q[0]; y += q[1]; }
        out.push([x / 5, y / 5]);
        const w = p(0);
        const m = p(9);
        palm = Math.max(palm, Math.hypot(m[0] - w[0], m[1] - w[1]));
      }
      return [out, palm];
    }

    /** Add one frame; returns a finished clip (array of frames) or null. */
    feed(frame, now, aspect) {
      const [centres, palm] = SignSegmenter.wrists(frame, aspect);
      if (!centres.length) {
        this.absent += 1;
        this.moving = false;
        this.last = null;
        if (this.recording) {
          this.frames.push(frame);
          if (this.absent >= SignSegmenter.END_ABSENT) return this.finish();
        }
        return null;
      }
      this.absent = 0;

      let speed = 0;
      if (this.last !== null && palm > 1e-4) {
        const dt = Math.max(now - this.last[0], 1e-3);
        const prev = this.last[1];
        if (prev.length === centres.length) {
          let best = 0;
          for (let i = 0; i < centres.length; i += 1) {
            best = Math.max(best, Math.hypot(centres[i][0] - prev[i][0], centres[i][1] - prev[i][1]));
          }
          speed = best / palm / dt;
        }
      }
      this.last = [now, centres];
      this.moving = speed > SignSegmenter.MOVE_SPEED;

      this.frames.push(frame);
      if (!this.recording) {
        if (this.moving) {
          this.recording = true;
          this.started = now;
          this.movingFrames = 1;
          this.stillSince = null;
          this.frames = this.frames.slice(-(SignSegmenter.PRE_ROLL + 1));
        } else {
          this.frames = this.frames.slice(-SignSegmenter.PRE_ROLL);
        }
        return null;
      }
      if (this.moving) {
        this.movingFrames += 1;
        this.stillSince = null;
      } else if (this.stillSince === null) {
        this.stillSince = now;
      }
      if (this.stillSince !== null && now - this.stillSince >= SignSegmenter.END_STILL) return this.finish();
      if (now - this.started > SignSegmenter.MAX_SECONDS) return this.finish();
      return null;
    }

    finish() {
      const clip = this.frames.length ? this.frames.slice() : null;
      const enough = this.movingFrames >= SignSegmenter.MIN_MOVING;
      const tail = this.absent === 0 ? this.frames.slice(-SignSegmenter.PRE_ROLL) : [];
      this.reset();
      this.frames = tail;
      if (clip === null || !enough || clip.length < 8) return null;
      return clip;
    }
  }
  SignSegmenter.PRE_ROLL = 8;
  SignSegmenter.MOVE_SPEED = 1.0;
  SignSegmenter.MIN_MOVING = 4;
  SignSegmenter.END_STILL = 0.22;
  SignSegmenter.END_ABSENT = 3;
  SignSegmenter.MAX_SECONDS = 3.5;

  root.EchoFeatures = {
    SEQ_LEN, SPELLING_LABEL, FEATURE_DIM: 422, clipFeatures, activeSpan, flatten, handPresent, SignSegmenter,
  };
})(typeof self !== 'undefined' ? self : this);
