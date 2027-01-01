/* Echo engine: the face over a sign (questions, feelings) and words -> sentences.
 * Port of echo/pipeline/expression.py and echo/pipeline/sentences.py (the rule-based writer;
 * AI sentence rewriting is a server option and stays off here).
 */
(function (root) {
  'use strict';

  const FACE_CHANNELS = [
    'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight',
    'eyeWideLeft', 'eyeWideRight', 'eyeSquintLeft', 'eyeSquintRight',
    'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight',
    'jawOpen', 'mouthPucker', 'cheekPuff', 'noseSneerLeft', 'noseSneerRight',
  ];
  const IX = Object.fromEntries(FACE_CHANNELS.map((n, i) => [n, i]));
  const WH_SIGNS = new Set(['what', 'where', 'who', 'why', 'when', 'how', 'which', 'how_many', 'how_much']);
  const BROWS_UP = 0.22;
  const BROWS_DOWN = 0.2;
  const SMILE = 0.28;
  const FROWN = 0.12;
  const EYES_WIDE = 0.2;
  const JAW = 0.25;
  const SNEER = 0.15;
  const r3 = (v) => Math.round(v * 1000) / 1000;

  /** The browser's blendshape list -> Float32Array clipped to 0..1, or null if absent / malformed. */
  function parseFaceVector(value) {
    if (!Array.isArray(value) || value.length !== FACE_CHANNELS.length) return null;
    const out = new Float32Array(value.length);
    for (let i = 0; i < value.length; i += 1) {
      const v = Number(value[i]);
      if (typeof value[i] !== 'number' || !Number.isFinite(v)) return null;
      out[i] = Math.max(0, Math.min(1, v));
    }
    return out;
  }

  class ExpressionReader {
    constructor() { this.reset(); }

    reset() {
      this.baseline = null;
      this.idleFrames = 0;
      this.recent = [];
    }

    get calibrated() { return this.baseline !== null && this.idleFrames >= 10; }

    feed(face, signing) {
      if (!face) return;
      if (!signing) {
        if (this.baseline === null) this.baseline = Float32Array.from(face);
        else for (let i = 0; i < face.length; i += 1) this.baseline[i] += ExpressionReader.BASELINE_RATE * (face[i] - this.baseline[i]);
        this.idleFrames += 1;
      }
      this.recent.push(face);
      if (this.recent.length > ExpressionReader.WINDOW) this.recent.shift();
    }

    read(frames, sign = '') {
      if (!this.recent.length) return null;
      const n = Math.max(3, Math.min(frames, this.recent.length));
      const win = this.recent.slice(-n);
      const base = this.baseline || new Float32Array(FACE_CHANNELS.length).fill(0.05);
      const k = Math.max(2, Math.floor(n / 3));
      const peak = FACE_CHANNELS.map((_, c) => {
        const col = win.map((f) => f[c] - base[c]).sort((a, b) => a - b).slice(-k);
        return col.reduce((a, b) => a + b, 0) / col.length;
      });
      const pair = (a, b) => (peak[IX[a]] + peak[IX[b]]) / 2;
      const browsUp = Math.max(peak[IX.browInnerUp], pair('browOuterUpLeft', 'browOuterUpRight'));
      const browsDown = pair('browDownLeft', 'browDownRight');
      const smile = pair('mouthSmileLeft', 'mouthSmileRight');
      const frown = pair('mouthFrownLeft', 'mouthFrownRight');
      const eyesWide = pair('eyeWideLeft', 'eyeWideRight');
      const jaw = peak[IX.jawOpen];
      const sneer = pair('noseSneerLeft', 'noseSneerRight');
      const squint = pair('eyeSquintLeft', 'eyeSquintRight');
      let mood = null;
      if (smile >= SMILE) mood = 'happy';
      else if (browsUp >= BROWS_UP && eyesWide >= EYES_WIDE && jaw >= JAW) mood = 'surprised';
      else if (frown >= FROWN && browsUp >= BROWS_UP * 0.6) mood = 'sad';
      else if (browsDown >= BROWS_DOWN && (sneer >= SNEER || squint >= SNEER) && !WH_SIGNS.has(sign)) mood = 'angry';
      let question = null;
      if (WH_SIGNS.has(sign) && (browsDown >= BROWS_DOWN * 0.7 || browsUp >= BROWS_UP)) question = 'wh';
      else if (browsUp >= BROWS_UP && mood !== 'surprised') question = 'yesno';
      return {
        mood,
        question,
        cues: { brows_up: r3(browsUp), brows_down: r3(browsDown), smile: r3(smile), frown: r3(frown), eyes_wide: r3(eyesWide), mouth_open: r3(jaw) },
        calibrated: this.calibrated,
      };
    }
  }
  ExpressionReader.BASELINE_RATE = 0.03;
  ExpressionReader.WINDOW = 90;

  // ---- sentences ----------------------------------------------------------------------------
  const SENTENCE_PAUSE_SECONDS = 1.6;
  const MAX_WORDS = 24;
  const PRONOUNS = { i: 'I', me: 'I', my: 'my', you: 'you', your: 'your' };
  const POSSESSIVES = new Set(['my', 'your', 'his', 'her', 'our', 'their']);
  const word = (s) => s.replace(/_/g, ' ').trim();
  const isLetter = (s) => [...s].length === 1 && /\p{L}/u.test(s);
  const capitalize = (s) => (s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s);
  const title = (s) => s.replace(/[a-z]+/g, (w) => w[0].toUpperCase() + w.slice(1));

  function compose(words, tail) {
    const tokens = [];
    let spelled = '';
    const flush = () => {
      if (spelled) tokens.push(spelled.length > 1 ? capitalize(spelled) : spelled);
      spelled = '';
    };
    for (const w of words) {
      const s = String(w.sign || '');
      if (w.kind === 'spelled') {
        flush();
        tokens.push(/^[a-z ]+$/.test(s) ? title(s) : s);
        continue;
      }
      if (w.kind === 'letter' || isLetter(s)) {
        spelled += s.toUpperCase();
        continue;
      }
      flush();
      tokens.push(word(s));
    }
    flush();
    const exprs = words.map((w) => w.expression || {}).concat(tail ? [tail] : []);
    let question = null;
    if (exprs.some((e) => e.question === 'wh') || (words.some((w) => WH_SIGNS.has(String(w.sign))) && exprs.some((e) => e.question))) question = 'wh';
    else if (exprs.slice(-3).some((e) => e.question === 'yesno')) question = 'yesno';
    const moods = exprs.map((e) => e.mood).filter(Boolean);
    let mood = null;
    if (moods.length) {
      const counts = new Map();
      for (const m of moods) counts.set(m, (counts.get(m) || 0) + 1);
      let best = 0;
      for (const [m, c] of counts) if (c > best) { best = c; mood = m; }
    }
    let lowered = tokens.map((t) => t.toLowerCase());
    const whAt = lowered.map((t, i) => (WH_SIGNS.has(t.replace(/ /g, '_')) ? i : -1)).filter((i) => i >= 0);
    if (whAt.length && whAt[whAt.length - 1] === tokens.length - 1 && tokens.length > 1) {
      tokens.unshift(tokens.pop());
      lowered = tokens.map((t) => t.toLowerCase());
      if (tokens.length > 1 && POSSESSIVES.has(lowered[1])) tokens.splice(1, 0, 'is');
      question = question || 'wh';
    }
    const mapped = tokens.map((t) => PRONOUNS[t.toLowerCase()] || t);
    let text = mapped.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();
    if (text) {
      text = text[0].toUpperCase() + text.slice(1);
      text += question ? '?' : ['surprised', 'happy', 'angry'].includes(mood) ? '!' : '.';
    }
    return { text, question, mood };
  }

  class SentenceBuilder {
    constructor() { this.reset(); }

    reset() {
      this.words = [];
      this.lastWordAt = 0;
      this.full = false;
      this.tail = null;
      this.count = 0;
    }

    add(sign, expression, now, kind = 'sign') {
      this.words.push({ sign, expression, kind });
      this.tail = null;
      this.lastWordAt = now;
      if (this.words.length >= MAX_WORDS) this.full = true;
    }

    setTail(expression) { if (this.words.length && expression) this.tail = expression; }

    retract(sign) { if (this.words.length && this.words[this.words.length - 1].sign === sign) this.words.pop(); }

    due(now, busy) {
      if (busy) {
        this.lastWordAt = Math.max(this.lastWordAt, now);
        return false;
      }
      return this.words.length > 0 && (this.full || now - this.lastWordAt >= SENTENCE_PAUSE_SECONDS);
    }

    finish() {
      this.count += 1;
      const words = this.words;
      const tail = this.tail;
      this.words = [];
      this.full = false;
      this.tail = null;
      const out = compose(words, tail);
      return Object.assign(out, { id: this.count, words: words.map((w) => w.sign), source: 'rules' });
    }
  }

  root.EchoLanguage = { FACE_CHANNELS, WH_SIGNS, parseFaceVector, ExpressionReader, compose, SentenceBuilder };
})(typeof self !== 'undefined' ? self : this);
