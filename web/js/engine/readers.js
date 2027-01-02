/* Echo engine: the ONNX models and the readers built on them.
 * Port of echo/pipeline/sequence.py (SequenceModel), spelling.py (SpellingModel, plausible_spelling),
 * ctc_lm.py (NGramLM, beam_decode) and continuous.py (ContinuousModel, ContinuousReader).
 * Needs ONNX Runtime Web (global `ort`) and EchoFeatures.
 */
(function (root) {
  'use strict';

  const F = root.EchoFeatures;

  /** Round half to even, like numpy.round. */
  function roundHalfEven(v) {
    const r = Math.round(v);
    return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }

  /** The CTC models already output log-probabilities: split the (T*C) tensor into rows. */
  function logProbRows(data, T, C) {
    const out = [];
    for (let t = 0; t < T; t += 1) out.push(Float64Array.from(data.subarray(t * C, (t + 1) * C)));
    return out;
  }

  class OnnxModel {
    static async load(url, meta) {
      // The static build stores weights as 8-bit behind DequantizeLinear (scripts/quantize_model.py).
      // disable_quant_qdq lets ONNX Runtime fold those into float32 constants once, at load, so
      // the model runs as fast as a float32 one.
      const session = await root.ort.InferenceSession.create(url, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        extra: { session: { disable_quant_qdq: '1' } },
      });
      const m = new this();
      m.session = session;
      m.input = session.inputNames[0];
      m.meta = meta;
      return m;
    }

    /** rows: array of (F)-vectors for ONE clip -> outputs of a [1, T, F] run. */
    async run(rows) {
      const x = new root.ort.Tensor('float32', F.flatten(rows), [1, rows.length, rows[0].length]);
      return this.session.run({ [this.input]: x });
    }
  }

  /** The moving-sign model: probabilities and the sign's fingerprint (embedding). */
  class SequenceModel extends OnnxModel {
    get labels() { return this.meta.labels; }
    get useFace() { return this.meta.use_face !== false; }
    get hasEmbedding() { return this.session.outputNames.length > 1; }

    async predict(feats) {
      const out = await this.run(feats);
      const logits = out[this.session.outputNames[0]].data;
      let mx = -Infinity;
      for (const v of logits) mx = Math.max(mx, v);
      let sum = 0;
      const p = new Float64Array(logits.length);
      for (let i = 0; i < logits.length; i += 1) { p[i] = Math.exp(logits[i] - mx); sum += p[i]; }
      for (let i = 0; i < p.length; i += 1) p[i] /= sum;
      const emb = this.hasEmbedding ? Float64Array.from(out[this.session.outputNames[1]].data) : null;
      return [p, emb];
    }
  }

  // ---- context for CTC readers -------------------------------------------------------------
  const EOS = '</s>';
  const BOS = '<s>';

  class NGramLM {
    constructor(order, vocab, counts) {
      this.order = order;
      this.vocab = vocab;
      this.V = vocab.length + 1;
      this.counts = counts;
      this.tot = {};
      this.types = {};
      for (const [c, n] of Object.entries(counts)) {
        let s = 0;
        let k = 0;
        for (const v of Object.values(n)) { s += v; k += 1; }
        this.tot[c] = s;
        this.types[c] = k;
      }
      this.cache = new Map();
    }

    logp(context, token) {
      let ctx = this.order > 1 ? context.slice(-(this.order - 1)) : [];
      if (ctx.length < this.order - 1) ctx = Array(this.order - 1 - ctx.length).fill(BOS).concat(ctx);
      const key = `${ctx.join('\x1f')}\x1e${token}`;
      const hit = this.cache.get(key);
      if (hit !== undefined) return hit;
      let p = 1 / this.V;
      for (let k = 0; k < this.order; k += 1) {
        const c = k ? ctx.slice(ctx.length - k).join('\x1f') : '';
        const nxt = this.counts[c];
        if (!nxt) continue;
        const tot = this.tot[c];
        const lam = tot / (tot + this.types[c]);
        p = (lam * (nxt[token] || 0)) / tot + (1 - lam) * p;
      }
      const lp = Math.log(Math.max(p, 1e-12));
      if (this.cache.size < 500000) this.cache.set(key, lp);
      return lp;
    }
  }

  function lse(a, b) {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    const m = Math.max(a, b);
    return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
  }

  /** CTC prefix beam search with shallow LM fusion (logp: rows of 1 + symbols, index 0 = blank). */
  function beamDecode(logp, symbols, lm, alpha = 0.5, beta = 1.0, beam = 12, prune = -7.0, withSpans = false) {
    const T = logp.length;
    const keyOf = (prefix) => prefix.join(',');
    let beams = new Map([['', { prefix: [], pb: 0, pnb: -Infinity }]]);
    const lmScore = new Map([['', 0]]);
    const spans = new Map([['', []]]);
    const lmStep = (prefix, k) => (lm ? alpha * lm.logp(prefix.map((i) => symbols[i]), symbols[k]) + beta : 0);
    for (let t = 0; t < T; t += 1) {
      const row = logp[t];
      const cand = [];
      for (let k = 1; k < row.length; k += 1) if (row[k] > prune) cand.push(k);
      const nxt = new Map();
      const entry = (key, prefix) => {
        let e = nxt.get(key);
        if (!e) { e = { prefix, pb: -Infinity, pnb: -Infinity }; nxt.set(key, e); }
        return e;
      };
      for (const [key, { prefix, pb, pnb }] of beams) {
        const total = lse(pb, pnb);
        let e = entry(key, prefix);
        e.pb = lse(e.pb, total + row[0]);
        const last = prefix.length ? prefix[prefix.length - 1] + 1 : null;
        for (const k of cand) {
          const lk = row[k];
          const np = prefix.concat([k - 1]);
          const nk = keyOf(np);
          if (k === last) {
            e = entry(key, prefix);
            e.pnb = lse(e.pnb, pnb + lk);
            if (withSpans && spans.get(key).length) {
              const s = spans.get(key);
              spans.set(key, s.slice(0, -1).concat([[s[s.length - 1][0], t]]));
            }
            if (!lmScore.has(nk)) { lmScore.set(nk, lmScore.get(key) + lmStep(prefix, k - 1)); spans.set(nk, spans.get(key).concat([[t, t]])); }
            const e2 = entry(nk, np);
            e2.pnb = lse(e2.pnb, pb + lk);
          } else {
            if (!lmScore.has(nk)) { lmScore.set(nk, lmScore.get(key) + lmStep(prefix, k - 1)); spans.set(nk, spans.get(key).concat([[t, t]])); }
            const e2 = entry(nk, np);
            e2.pnb = lse(e2.pnb, total + lk);
          }
        }
      }
      const ranked = [...nxt.entries()].sort((a, b) => (lse(b[1].pb, b[1].pnb) + lmScore.get(b[0])) - (lse(a[1].pb, a[1].pnb) + lmScore.get(a[0])));
      beams = new Map(ranked.slice(0, beam));
    }
    let best = null;
    let bestScore = -Infinity;
    for (const [key, b] of beams) {
      let s = lse(b.pb, b.pnb) + lmScore.get(key);
      if (lm) s += alpha * lm.logp(b.prefix.map((i) => symbols[i]), EOS);
      if (best === null || s > bestScore) { best = [key, b]; bestScore = s; }
    }
    const [key, b] = best;
    const score = lse(b.pb, b.pnb) / Math.max(1, T);
    return withSpans ? [b.prefix, score, spans.get(key)] : [b.prefix, score];
  }

  /** False for letter strings no name or word looks like ("AA", "OLLL"). */
  function plausibleSpelling(text) {
    const letters = [...text.toUpperCase()].filter((c) => /\p{L}/u.test(c)).join('');
    if (!letters) return text.trim().length > 0;
    if (/([A-Z])\1\1/.test(letters)) return false;
    return !(letters.length >= 2 && new Set(letters).size === 1);
  }

  /** Could this be a spelled word or name?  Asked of spelling nobody announced (Spell mode is off). */
  function wordLike(text) {
    const words = text.toUpperCase().split(/\s+/).filter(Boolean);
    return words.length > 0 && words.every((w) => /^\p{L}{2,}$/u.test(w) && /[AEIOUY]/.test(w) && !/[^AEIOUY]{5}/.test(w));
  }

  const HELD_SHARE = 0.45;
  const HELD_CONTEXT = 0.3;
  const FLOWING_FRAMES = 330;

  /** Spell mode's reading: letters held one by one, or flowing spelling (see read_spelled in spelling.py). */
  async function readSpelled(model, letters, frames, aspect, live) {
    if (letters) {
      const [probs, share] = letters.held(frames, aspect);
      if (probs.length && share >= HELD_SHARE) {
        const best = probs.map((p) => p.reduce((b, v, k) => (v > p[b] ? k : b), 0));
        const text = best.map((k) => letters.labels[k]).join('');
        const conf = probs.reduce((s, p, i) => s + p[best[i]], 0) / probs.length;
        if (live || best.length < 2 || !model || !model.lm) return [text.toUpperCase(), conf];
        const chars = model.chars.map((c) => c.toLowerCase());
        const low = Math.log(1e-4);
        const logp = [];
        for (const p of probs) {
          const gap = new Array(chars.length + 1).fill(low);
          gap[0] = 0;
          const row = new Array(chars.length + 1).fill(low);
          letters.labels.forEach((label, k) => { row[1 + chars.indexOf(label)] = Math.log(Math.max(p[k], 1e-4)); });
          logp.push(gap, row);
        }
        const [ids] = beamDecode(logp, model.chars, model.lm, HELD_CONTEXT, model.lmBeta, model.lmBeam);
        const fixed = ids.map((i) => model.chars[i]).join('');
        return [(fixed.length === text.length ? fixed : text).toUpperCase(), conf];
      }
    }
    return model ? model.read(frames.slice(-FLOWING_FRAMES), aspect, !live, true) : null;
  }

  /** The ASL fingerspelling reader (CTC over characters). */
  class SpellingModel extends OnnxModel {
    get chars() { return this.meta.chars; }

    setLM(lmMeta) {
      if (!lmMeta) return;
      this.lm = new NGramLM(Number(lmMeta.order), lmMeta.vocab, lmMeta.counts);
      this.lmAlpha = Number(lmMeta.alpha ?? 0.5);
      this.lmBeta = Number(lmMeta.beta ?? 2.0);
      this.lmBeam = Number(lmMeta.beam ?? 12);
    }

    /** frames -> [text, confidence] or null when no hand. */
    async read(framesIn, aspect, useLm = true, lettersOnly = false) {
      let frames = framesIn;
      const maxFrames = Number(this.meta.max_frames || 320);
      if (frames.length > maxFrames) {
        const step = (frames.length - 1) / (maxFrames - 1);
        frames = Array.from({ length: maxFrames }, (_, i) => frames[roundHalfEven(i === maxFrames - 1 ? frames.length - 1 : i * step)]);
      }
      const feats = F.clipFeatures(frames, aspect, this.meta.use_face !== false, null);
      if (!feats || feats.length < 8) return null;
      const out = await this.run(feats);
      const t = out[this.session.outputNames[0]];
      const [, T, C] = t.dims;
      let logp = logProbRows(t.data, T, C);
      const chars = this.chars;
      if (lettersOnly) {
        const keep = [true].concat(chars.map((c) => /\p{L}/u.test(c) || c === ' '));
        logp = logp.map((row) => {
          const r = row.map((v, k) => (keep[k] ? v : -1e9));
          let m = -Infinity;
          for (const v of r) m = Math.max(m, v);
          let s = 0;
          for (const v of r) s += Math.exp(v - m);
          const z = m + Math.log(s);
          return r.map((v) => v - z);
        });
      }
      const text = [];
      const probs = [];
      let last = 0;
      for (const row of logp) {
        let k = 0;
        for (let i = 1; i < row.length; i += 1) if (row[i] > row[k]) k = i;
        if (k !== last && k !== 0) { text.push(chars[k - 1]); probs.push(Math.exp(row[k])); }
        last = k;
      }
      if (!text.length) return ['', 0];
      const conf = probs.reduce((a, b) => a + b, 0) / probs.length;
      if (useLm && this.lm && text.length >= 2) {
        const [ids] = beamDecode(logp, chars, this.lm, this.lmAlpha, this.lmBeta, this.lmBeam);
        if (ids.length) return [ids.map((i) => chars[i]).join(''), conf];
      }
      return [text.join(''), conf];
    }
  }

  /** The fluent reader's model: every sign in a stretch, each at the moment it was made (CTC). */
  class ContinuousModel extends OnnxModel {
    get labels() { return this.meta.labels; }
    get timeStep() { return Number(this.meta.time_step || 2); }

    async read(frames, aspect) {
      const span = F.activeSpan(frames);
      if (!span || span[1] - span[0] < 8) return [];
      const feats = F.clipFeatures(frames.slice(span[0], span[1]), aspect, this.meta.use_face !== false, null);
      if (!feats || feats.length < 8) return [];
      const out = await this.run(feats);
      const t = out[this.session.outputNames[0]];
      const [, T, C] = t.dims;
      const logp = logProbRows(t.data, T, C);
      const best = logp.map((row) => { let k = 0; for (let i = 1; i < row.length; i += 1) if (row[i] > row[k]) k = i; return k; });
      const res = [];
      let i = 0;
      while (i < best.length) {
        const k = best[i];
        let end = i;
        while (end + 1 < best.length && best[end + 1] === k) end += 1;
        if (k !== 0) {
          let mx = -Infinity;
          for (let j = i; j <= end; j += 1) mx = Math.max(mx, logp[j][k]);
          const frame = span[0] + this.timeStep * Math.floor((i + end) / 2) + Math.floor(this.timeStep / 2);
          res.push([this.labels[k - 1], frame, Math.exp(mx)]);
        }
        i = end + 1;
      }
      return res;
    }
  }

  /** Feed frames one at a time; words come back as soon as they are sure (see continuous.py). */
  class ContinuousReader {
    constructor(model, minConfidence = 0.5, detectSpelling = null, readSpelling = null) {
      this.model = model;
      this.minConfidence = minConfidence;
      this.detectSpelling = detectSpelling;
      this.readSpelling = readSpelling;
      this.reset();
    }

    reset() {
      this.frames = [];
      this.history = [];
      this.n = 0;
      this.sinceRead = 0;
      this.absent = 0;
      this.unread = false;
      this.said = [];
      this.lastPos = -1;
      this.spans = [];
      this.open = null;
      this.openLast = 0;
      this.openSteps = 0;
      this.checked = -1;
    }

    get spelling() { return this.open !== null && this.openSteps >= ContinuousReader.SPELL_MIN_STEPS; }

    async feed(frame, aspect) {
      const C = ContinuousReader;
      this.frames.push(frame);
      if (this.frames.length > C.WINDOW) this.frames.shift();
      this.history.push(frame);
      if (this.history.length > C.HISTORY) this.history.shift();
      this.n += 1;
      this.sinceRead += 1;
      let any = false;
      for (let i = 0; i < 126; i += 1) if (frame[i] !== 0) { any = true; break; }
      if (any) { this.absent = 0; this.unread = true; } else this.absent += 1;
      if (this.absent >= C.END_ABSENT) {
        if (!this.unread) return [];
        const out = (await this.closeSpelling(aspect)).concat(await this.read(aspect, true));
        this.unread = false;
        this.frames = [];
        return ContinuousReader.ordered(out);
      }
      if (this.absent === 0 && this.sinceRead >= C.STEP) {
        this.sinceRead = 0;
        const out = await this.checkSpelling(aspect);
        return ContinuousReader.ordered(out.concat(await this.read(aspect, false)));
      }
      return [];
    }

    static ordered(items) {
      return items.map((x, i) => [x, i]).sort((a, b) => a[0][3] - b[0][3] || a[1] - b[1]).map(([x]) => [x[0], x[1], x[2]]);
    }

    async checkSpelling(aspect) {
      const C = ContinuousReader;
      if (!this.detectSpelling || this.history.length < C.SPELL_WINDOW) { this.checked = this.n; return []; }
      const p = await this.detectSpelling(this.history.slice(-C.SPELL_WINDOW), aspect);
      let out = [];
      if (p >= C.SPELL_ON) {
        if (this.open === null) { this.open = this.n - C.SPELL_WINDOW; this.openSteps = 0; }
        this.openSteps += 1;
        this.openLast = this.n;
      } else if (this.open !== null) {
        out = await this.closeSpelling(aspect);
      }
      this.checked = this.n - Math.floor(C.SPELL_WINDOW / 2);
      return out;
    }

    async closeSpelling(aspect) {
      const C = ContinuousReader;
      let start = this.open;
      let end = this.openLast;
      const steps = this.openSteps;
      this.open = null;
      this.openSteps = 0;
      if (start === null || steps < C.SPELL_MIN_STEPS || !this.readSpelling) return [];
      this.spans.push([start, end]);
      this.spans = this.spans.slice(-6);
      start -= C.SPELL_PAD_BEFORE;
      end = Math.min(this.n, end + C.SPELL_PAD_AFTER);
      const first = this.n - this.history.length;
      const frames = this.history.slice(Math.max(0, start - first), Math.max(0, end - first));
      if (frames.length < 8) return [];
      const got = await this.readSpelling(frames, aspect);
      if (!got || !got[0].trim()) return [];
      if (!plausibleSpelling(got[0])) return [];
      this.lastPos = Math.max(this.lastPos, end);
      return [[got[0].trim(), got[1], 'spelled', start]];
    }

    inSpelling(pos) {
      if (this.open !== null && pos >= this.open) return true;
      return this.spans.some(([a, b]) => a <= pos && pos < b);
    }

    async read(aspect, final) {
      const C = ContinuousReader;
      if (!this.frames.length) return [];
      const start = this.n - this.frames.length;
      const out = [];
      for (const [word, rel, conf] of await this.model.read(this.frames, aspect)) {
        const pos = start + rel;
        if (pos <= this.lastPos) continue;
        if (!final && (pos > this.n - C.SETTLE || (this.detectSpelling && pos > this.checked))) break;
        if (conf < this.minConfidence || this.inSpelling(pos)) continue;
        const last = this.said[this.said.length - 1];
        if (last && last[0] === word && pos - last[1] < C.SAME_WORD_GAP) continue;
        this.said.push([word, pos]);
        this.said = this.said.slice(-8);
        this.lastPos = pos;
        out.push([word, conf, 'sign', pos]);
      }
      return out;
    }
  }
  Object.assign(ContinuousReader, {
    WINDOW: 150, STEP: 6, SETTLE: 14, END_ABSENT: 8, SAME_WORD_GAP: 36, SPELL_WINDOW: 24, SPELL_ON: 0.5,
    SPELL_MIN_STEPS: 3, HISTORY: 360, SPELL_PAD_BEFORE: 10, SPELL_PAD_AFTER: 6,
  });

  root.EchoReaders = {
    OnnxModel, SequenceModel, SpellingModel, ContinuousModel, ContinuousReader, NGramLM, beamDecode, plausibleSpelling, readSpelled, wordLike, roundHalfEven,
  };
})(typeof self !== 'undefined' ? self : this);
