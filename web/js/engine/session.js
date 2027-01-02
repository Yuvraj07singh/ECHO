/* Echo engine: one signer's live recognition session.
 * A port of TranslationSession in echo/pipeline/realtime.py: the same decisions, thresholds and
 * replies, so a page gets exactly what the server would send.  Model calls are asynchronous here
 * (ONNX Runtime Web); frames must be processed one at a time, in order (see engine-worker.js).
 *
 * models: { sequence(lang), spelling(lang), letters(lang), continuous(lang), gesture, modelKey(lang) }
 * translate(text, targets) -> { lang: text or "" }  (offline phrases at once, online in the background)
 */
(function (root) {
  'use strict';

  const F = root.EchoFeatures;
  const G = root.EchoGesture;
  const L = root.EchoLanguage;
  const R = root.EchoReaders;
  const P = root.EchoPersonal;
  const Seg = F.SignSegmenter;

  const HOLD_FRAMES = 5;
  const HOLD_SECONDS = 0.4;
  const MIN_COMMIT_CONFIDENCE = 0.7;
  const REARM_IDLE_SECONDS = 0.8;
  const SEQ_MIN_CONFIDENCE = 0.6;
  const SEQ_MIN_MARGIN = 0.25;
  const SEQ_SURE_CONFIDENCE = 0.7;
  const SEQ_SURE_MARGIN = 0.3;
  const SEQ_JOIN_SECONDS = 0.5;
  const SPAN_MIN_CONFIDENCE = 0.7;
  const SPAN_MIN_MARGIN = 0.35;
  const SPAN_MAX_FRAMES = 150;
  const SPAN_MIN_FRAMES = 10;
  const SPELL_MAX_FRAMES = 330;
  const SPELL_LIVE_EVERY = 8;
  const SPELL_MODE_MAX_FRAMES = 1200;
  const SPELL_LIVE_MIN_FRAMES = 12;
  const SPELL_MODE_MIN_CONFIDENCE = 0.3;
  const SPELL_MODE_END_ABSENT = 15;
  const SPELL_MIN_CONFIDENCE = 0.45;
  const LETTERS_MIN_CONFIDENCE = 0.7;
  const SPELL_UNFLAGGED_CONFIDENCE = 0.7;
  const WORD_WEIGHT = 0.25; // see word_weights in echo/pipeline/sequence.py
  const USUAL = 4.5;
  const REPEAT_SECONDS = 2.0;
  const HANDS_DOWN_FRAMES = 10;
  const PERSONAL_SIMILARITY = 0.8;
  const PERSONAL_SURE_EXTRA = 0.04;
  const SHAPE_RETRACT_SECONDS = 2.0;
  const TEACH_MAX_FRAMES = 300;
  const FLUENT_MIN_CONFIDENCE = 0.5;
  const FLUENT_SHAPE_STILL_SECONDS = 0.6;
  const HELLO_HOLD_SECONDS = 1.0;
  const LANDMARK_ABS_MAX = 10.0;
  const LANG_CODE_RE = /^[A-Za-z]{2,3}(-[A-Za-z]{2,4})?$/;

  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  const r1 = (v) => Math.round(v * 10) / 10;
  const vocabKey = (w) => String(w).toLowerCase().replace(/[_ -]/g, '');

  function validateSignLanguage(value) {
    const v = String(value).trim().toLowerCase();
    if (v !== 'asl' && v !== 'isl') throw new Error(`unsupported sign_language '${String(value).slice(0, 12)}'`);
    return v;
  }
  function validateTargets(value) {
    if (typeof value === 'string') value = [value];
    if (!Array.isArray(value)) throw new Error('target_languages must be a list');
    if (value.length > 12) throw new Error('at most 12 target_languages allowed');
    const langs = [];
    for (const item of value) {
      const code = String(item).trim();
      if (!LANG_CODE_RE.test(code)) throw new Error(`invalid language code '${String(item).slice(0, 12)}'`);
      if (!langs.includes(code)) langs.push(code);
    }
    return langs;
  }
  function validateThreshold(value) {
    const t = typeof value === 'number' || typeof value === 'string' ? Number(value) : NaN;
    if (value === '' || Number.isNaN(t)) throw new Error('confidence_threshold must be a number');
    if (!Number.isFinite(t)) throw new Error('confidence_threshold must be finite');
    return Math.max(0.05, Math.min(0.99, t));
  }
  function validateAspect(value) {
    const a = typeof value === 'number' || typeof value === 'string' ? Number(value) : NaN;
    if (value === '' || Number.isNaN(a)) throw new Error('video_aspect must be a number');
    if (!Number.isFinite(a) || a < 0.3 || a > 3) throw new Error('video_aspect must be between 0.3 and 3');
    return a;
  }

  /** The browser's landmark list -> Float32Array(189), clipped to +-10; throws on malformed input. */
  function parseLandmarkVector(value, dim = 189) {
    if (!Array.isArray(value) || value.length !== dim) throw new Error(`landmarks must be a list of ${dim} numbers`);
    const out = new Float32Array(dim);
    for (let i = 0; i < dim; i += 1) {
      const v = value[i];
      if (typeof v !== 'number') throw new Error('landmarks must contain only numbers');
      if (!Number.isFinite(v)) throw new Error('landmarks must be finite numbers');
      out[i] = Math.max(-LANDMARK_ABS_MAX, Math.min(LANDMARK_ABS_MAX, v));
    }
    return out;
  }

  function hasHands(raw) {
    for (let i = 0; i < 126; i += 1) if (raw[i] !== 0) return true;
    return false;
  }

  /** A visible hand's palm is above the shoulder line (true when the shoulders aren't seen). */
  function handRaised(raw) {
    const s0 = [raw[141], raw[142]];
    const s1 = [raw[144], raw[145]];
    if (!((s0[0] !== 0 || s0[1] !== 0) && (s1[0] !== 0 || s1[1] !== 0))) return true;
    const line = (raw[142] + raw[145]) / 2;
    for (const start of [0, 63]) {
      if (!F.handPresent(raw, start)) continue;
      let y = 0;
      for (const k of [0, 5, 9, 13, 17]) y += raw[start + k * 3 + 1];
      if (y / 5 < line) return true;
    }
    return false;
  }

  class TranslationSession {
    constructor(models, translate, opts = {}) {
      this.models = models;
      this.translateFn = translate || (() => ({}));
      this.clock = opts.clock || (() => performance.now() / 1000);
      this.language = validateSignLanguage(opts.language || 'asl');
      this.confidenceThreshold = validateThreshold(opts.confidenceThreshold ?? 0.8);
      this.targetLanguages = opts.targetLanguages ? validateTargets(opts.targetLanguages) : [];
      this.videoAspect = null;
      this.segmenter = new Seg();
      this.expression = new L.ExpressionReader();
      this.sentence = new L.SentenceBuilder();
      this.fluent = false;
      this.spellMode = false;
      this.reader = null;
      this.readerLang = null;
      this.readerModel = null;
      this.fluentQueue = [];
      this.mine = new P.SessionSigns();
      this.teachFrames = null;
      this.teachLabel = '';
      this.frameTimes = [];
      this.latencies = [];
      this.lastClipTopK = [];
      this.lastClipEmb = null;
      this.lastClipLang = '';
      this.pieceTime = 0;
      this.lastClipLen = 0;
      this.unsaidFrames = 0;
      this.movedAt = -1e9;
      this.candidateSince = 0;
      this.emptyHandStreak = 0;
      this.lastCommitTime = 0;
      this.lastSignSeen = 0;
      this.resetState();
    }

    /** _reset_locked: what a new language, fluent switch or "reset" clears (timers are kept). */
    resetState() {
      this.segmenter.reset();
      this.staticBlocked = false;
      this.piece = null;
      this.pieceSaid = null;
      this.span = [];
      this.spanSaid = false;
      this.spanAbsent = 0;
      this.spelling = false;
      this.hitKind = 'sign';
      this.absentRun = 0;
      this.handsGoneSinceCommit = true;
      this.shapeWord = null;
      this.sentence.reset();
      if (this.reader) this.reader.reset();
      this.fluentQueue = [];
      this.spellBuf = [];
      this.spellAbsent = 0;
      this.spellReadAt = 0;
      this.candidate = null;
      this.candidateHits = 0;
      this.candidateMisses = 0;
      this.armed = true;
      this.lastCommittedSign = null;
    }

    reset() { this.resetState(); }

    get sequenceModel() { return this.models.sequence(this.language); }

    get movingVocab() {
      const m = this.sequenceModel;
      if (!m) return null;
      if (!m.vocabKeys) m.vocabKeys = new Set(m.labels.map(vocabKey));
      return m.vocabKeys;
    }

    knownLabels(language) {
      const m = this.models.sequence(language);
      if (!m) return new Set();
      if (!m.labelSet) m.labelSet = new Set(m.labels.filter((l) => l !== F.SPELLING_LABEL));
      return m.labelSet;
    }

    updateSettings(s) {
      if (s.fluent != null && typeof s.fluent !== 'boolean') throw new Error('fluent must be true or false');
      if (s.spell != null && typeof s.spell !== 'boolean') throw new Error('spell must be true or false');
      const lang = s.sign_language != null ? validateSignLanguage(s.sign_language) : null;
      const targets = s.target_languages != null ? validateTargets(s.target_languages) : null;
      const thresh = s.confidence_threshold != null ? validateThreshold(s.confidence_threshold) : null;
      const aspect = s.video_aspect != null ? validateAspect(s.video_aspect) : null;
      if (aspect !== null) this.videoAspect = aspect;
      if (lang !== null && lang !== this.language) { this.language = lang; this.resetState(); }
      if (targets !== null) this.targetLanguages = targets;
      if (thresh !== null) this.confidenceThreshold = thresh;
      if (s.fluent != null && s.fluent !== this.fluent) { this.fluent = s.fluent; this.resetState(); }
      if (s.spell != null && s.spell !== this.spellMode) { this.spellMode = s.spell; this.spellBuf = []; this.spellAbsent = 0; this.spellReadAt = 0; }
    }

    translate(text) {
      if (!this.targetLanguages.length) return {};
      return this.translateFn(text.replace(/_/g, ' '), this.targetLanguages);
    }

    // ------------------------------------------------------------------ frames
    async processLandmarks(raw, face) {
      const t0 = performance.now();
      const result = { landmarks_found: false, prediction: null, confidence: 0, top_k: [], translated_text: {}, commit: false };
      this.frameTimes.push(this.clock());
      if (this.frameTimes.length > 30) this.frameTimes.shift();
      try {
        return await this.process(raw, face, result);
      } finally {
        this.latencies.push(performance.now() - t0);
        if (this.latencies.length > 30) this.latencies.shift();
      }
    }

    async process(raw, face, result) {
      const now = this.clock();
      const aspect = this.videoAspect || G.DEFAULT_ASPECT;
      const hands = hasHands(raw);
      this.absentRun = hands ? 0 : this.absentRun + 1;
      if (this.absentRun > Seg.END_ABSENT) this.shapeWord = null;
      if (this.absentRun > HANDS_DOWN_FRAMES) this.handsGoneSinceCommit = true;

      if (this.spellMode) return this.spellStep(raw, hands, now, aspect, result);

      const clip = this.segmenter.feed(raw, now, aspect);
      if (this.segmenter.moving || !hands) this.staticBlocked = false;
      const signing = hands && (this.segmenter.recording || this.segmenter.moving || this.candidate !== null);
      this.expression.feed(face, signing);
      const busy = signing || (this.piece !== null && this.pieceSaid === null);
      if (busy) this.unsaidFrames += 1;
      else if (this.unsaidFrames >= 10) {
        this.sentence.setTail(this.expression.read(this.unsaidFrames + 8));
        this.unsaidFrames = 0;
      }
      if (this.sentence.due(now, busy)) result.sentence = this.sentence.finish();

      const reader = this.fluentReader();
      let hit = null;
      if (reader) {
        this.fluentQueue.push(...(await reader.feed(raw, aspect)));
        if (this.fluentQueue.length) {
          const [word, conf, kind] = this.fluentQueue.shift();
          hit = [word, conf, [{ label: word, confidence: r4(conf) }]];
          this.hitKind = kind;
          this.lastClipLen = 20;
          this.lastClipTopK = hit[2];
          this.handsGoneSinceCommit = true;
        }
      } else {
        hit = await this.movingSign(clip, now, aspect, hands);
        if (hit === null) hit = await this.spanSign(raw, hands, aspect);
      }
      if (hit !== null && hit[0] === this.lastCommittedSign && !this.handsGoneSinceCommit && now - this.lastCommitTime < REPEAT_SECONDS) {
        this.lastCommitTime = now;
        this.staticBlocked = true;
        hit = null;
      }
      if (hit !== null) {
        this.spanSaid = true;
        const [label, conf, topK] = hit;
        const kind = this.hitKind;
        this.hitKind = 'sign';
        if (kind === 'spelled') result.kind = 'spelled';
        result.clip_top_k = this.lastClipTopK;
        const shape = this.shapeWord;
        if (shape && shape[0] !== label && now - shape[1] < SHAPE_RETRACT_SECONDS) {
          result.retract = shape[0];
          this.sentence.retract(shape[0]);
        }
        this.shapeWord = null;
        this.handsGoneSinceCommit = false;
        result.expression = this.expression.read(this.lastClipLen, label);
        this.sentence.add(label, result.expression, now, kind);
        this.unsaidFrames = 0;
        Object.assign(result, { prediction: label, confidence: r4(conf), top_k: topK, commit: true });
        result.translated_text = this.translate(label);
        result.landmarks_found = hands;
        this.lastCommittedSign = label;
        this.lastCommitTime = now;
        this.armed = false;
        this.staticBlocked = true;
        this.candidate = null;
        this.candidateHits = 0;
        return result;
      }
      if (clip !== null) result.clip_top_k = this.lastClipTopK;

      if (!hands) {
        this.emptyHandStreak += 1;
        this.updateHold(null, now);
        if (this.emptyHandStreak >= 3) this.armed = true;
        return result;
      }
      this.emptyHandStreak = 0;
      result.landmarks_found = true;

      const [predLabel, confidence, topK] = this.models.gesture.predict(raw, this.language, this.videoAspect);
      const threshold = Math.max(this.confidenceThreshold, MIN_COMMIT_CONFIDENCE);
      let sign = predLabel && confidence >= threshold ? predLabel : null;
      const vocab = this.movingVocab;
      const heldHello = sign === 'hello' && handRaised(raw);
      if (sign && !G.HELD_SIGNS.has(sign) && !heldHello && vocab && vocab.size && vocab.has(vocabKey(sign))) sign = null;
      if (this.segmenter.recording || this.segmenter.moving || this.spelling) sign = null;
      if (this.segmenter.moving) this.movedAt = now;
      if (reader && (now - this.movedAt < FLUENT_SHAPE_STILL_SECONDS || reader.spelling)) sign = null;
      let stable = this.updateHold(sign, now);
      if (stable === 'hello' && vocab && vocab.size && vocab.has('hello') && now - this.candidateSince < HELLO_HOLD_SECONDS) stable = null;
      if (stable && !this.staticBlocked) {
        result.prediction = stable;
        result.confidence = r4(confidence);
        result.top_k = topK;
        if (stable !== this.lastCommittedSign || this.armed) {
          result.commit = true;
          result.expression = this.expression.read(15, stable);
          this.spanSaid = true;
          this.sentence.add(stable, result.expression, now);
          this.unsaidFrames = 0;
          this.shapeWord = [stable, now];
          this.handsGoneSinceCommit = false;
          this.lastCommittedSign = stable;
          this.lastCommitTime = now;
          this.armed = false;
        }
        result.translated_text = this.translate(stable);
      }
      return result;
    }

    // ------------------------------------------------------------------ moving signs
    async movingSign(clip, now, aspect, hands) {
      const piece = this.piece;
      const said = this.pieceSaid;
      const joinable = piece !== null;
      if (clip === null) {
        if (piece === null || this.segmenter.recording) return null;
        if (now - this.pieceTime > SEQ_JOIN_SECONDS || this.absentRun >= Seg.END_ABSENT) {
          this.piece = null;
          this.pieceSaid = null;
          if (said === null) return this.classifyClip(piece, aspect);
        }
        return null;
      }
      const ended = !hands;
      if (joinable && said !== null) {
        const whole = piece.concat(clip);
        const same = await this.classifyClip(whole, aspect);
        if (same !== null && same[0] === said) { this.keepPiece(ended ? null : whole, now, said); return null; }
        const hit = await this.classifyClip(clip, aspect, true);
        if (hit !== null && hit[0] !== said) { this.keepPiece(ended ? null : clip, now, hit[0]); return hit; }
        this.keepPiece(ended ? null : whole, now, said);
        return null;
      }
      const all = joinable ? piece.concat(clip) : clip;
      let hit = await this.classifyClip(all, aspect, !ended);
      if (hit === null && ended) hit = await this.classifyClip(all, aspect);
      if (hit !== null) { this.keepPiece(ended ? null : all, now, hit[0]); return hit; }
      this.keepPiece(ended ? null : all, now, null);
      return null;
    }

    async spanSign(frame, hands, aspect) {
      if (hands) {
        this.spanAbsent = 0;
        this.span.push(frame);
        const limit = this.spelling ? SPELL_MAX_FRAMES : SPAN_MAX_FRAMES;
        if (this.span.length > limit) { this.spanSaid = true; this.span = this.span.slice(-limit); }
        return null;
      }
      if (!this.span.length) return null;
      this.spanAbsent += 1;
      if (this.spanAbsent < Seg.END_ABSENT) { this.span.push(frame); return null; }
      const span = this.span;
      const said = this.spanSaid;
      const spelling = this.spelling;
      this.span = [];
      this.spanSaid = false;
      this.spelling = false;
      if (span.length < SPAN_MIN_FRAMES || this.piece !== null) return null;
      if (spelling) return this.readSpelling(span, aspect, SPELL_MIN_CONFIDENCE, 2);
      if (said) return null;
      let hit = await this.classifyClip(span, aspect, false, [SPAN_MIN_CONFIDENCE, SPAN_MIN_MARGIN]);
      if (hit === null && !this.spelling) hit = await this.readSpelling(span, aspect, SPELL_UNFLAGGED_CONFIDENCE, 3);
      this.spelling = false;
      return hit;
    }

    keepPiece(clip, now, said) {
      this.piece = clip;
      this.pieceTime = now;
      this.pieceSaid = said;
    }

    async classifyClip(clip, aspect, sure = false, need = null) {
      const model = this.sequenceModel;
      if (!model) return null;
      this.lastClipLen = clip.length;
      const feats = F.clipFeatures(clip, aspect, model.useFace);
      if (!feats) return null;
      const [raw, emb] = await model.predict(feats);
      const needMine = PERSONAL_SIMILARITY + (sure ? PERSONAL_SURE_EXTRA : 0);
      this.lastClipEmb = emb;
      this.lastClipLang = this.language;
      const mine = this.mine.match(this.language, emb, needMine, undefined, this.knownLabels(this.language));
      if (mine) {
        const topK = [{ label: mine.label, confidence: r4(mine.similarity), personal: true }];
        this.lastClipTopK = topK;
        return [mine.label, mine.similarity, topK];
      }
      const prob = this.weigh(model, raw);
      const order = Array.from(prob.keys()).sort((a, b) => prob[b] - prob[a]);
      if (model.labels[order[0]] === F.SPELLING_LABEL) {
        if (prob[order[0]] >= 0.4 && this.models.spelling(this.language)) this.spelling = true;
        this.lastClipTopK = [];
        return null;
      }
      const top = prob[order[0]];
      const second = prob[order[1]];
      const topK = order.slice(0, 5).map((i) => ({ label: model.labels[i], confidence: r4(prob[i]) }));
      this.lastClipTopK = topK;
      const bar = need || (sure ? [SEQ_SURE_CONFIDENCE, SEQ_SURE_MARGIN] : [SEQ_MIN_CONFIDENCE, SEQ_MIN_MARGIN]);
      if (top < bar[0] || top - second < bar[1]) return null;
      return [model.labels[order[0]], top, topK];
    }

    /** Words people say often count for more (models/word_prior.json). */
    weigh(model, prob) {
      const prior = this.models.wordPrior && this.models.wordPrior();
      if (!prior) return prob;
      if (!model.wordWeights || model.wordWeightsOf !== prior) {
        model.wordWeights = model.labels.map((w) => 10 ** (WORD_WEIGHT * ((Object.hasOwn(prior, w) ? prior[w] : USUAL) - USUAL)));
        model.wordWeightsOf = prior;
      }
      const out = prob.map((v, i) => v * model.wordWeights[i]);
      const sum = out.reduce((a, b) => a + b, 0);
      return out.map((v) => v / sum);
    }

    updateHold(sign, now) {
      if (sign !== null) this.lastSignSeen = now;
      else if (now - this.lastSignSeen >= REARM_IDLE_SECONDS) this.armed = true;
      if (sign !== null && sign === this.candidate) {
        this.candidateHits += 1;
        this.candidateMisses = 0;
      } else if (this.candidate !== null && this.candidateMisses === 0) {
        this.candidateMisses = 1;
      } else {
        this.candidate = sign;
        this.candidateHits = sign !== null ? 1 : 0;
        this.candidateMisses = 0;
        this.candidateSince = now;
      }
      if (this.candidate !== null && this.candidateMisses === 0 && this.candidateHits >= HOLD_FRAMES && now - this.candidateSince >= HOLD_SECONDS) return this.candidate;
      return null;
    }

    // ------------------------------------------------------------------ fingerspelling
    spellReader() {
      const model = this.models.spelling(this.language);
      const letters = this.models.letters(this.language);
      if (model) return (frames, aspect, live) => R.readSpelled(model, letters, frames, aspect, live);
      if (letters) return async (frames, aspect) => letters.spell(frames, aspect);
      return null;
    }

    async readSpelling(clip, aspect, need, minChars) {
      const model = this.models.spelling(this.language);
      if (!model) return null;
      const read = await model.read(clip, aspect, true, true); // letters only: see _read_spelling
      if (!read) return null;
      const text = read[0].trim();
      const conf = read[1];
      if (text.replace(/ /g, '').length < minChars || conf < need || !R.plausibleSpelling(text) || !R.wordLike(text)) return null;
      this.hitKind = 'spelled';
      this.lastClipLen = clip.length;
      return [text, conf, [{ label: text, confidence: r4(conf) }]];
    }

    async spellStep(raw, hands, now, aspect, result) {
      const reader = this.spellReader();
      if (hands) {
        result.landmarks_found = true;
        this.spellAbsent = 0;
        this.spellBuf.push(raw);
        if (this.spellBuf.length > SPELL_MODE_MAX_FRAMES) { this.spellBuf = this.spellBuf.slice(-SPELL_MODE_MAX_FRAMES); this.spellReadAt = 0; }
        const n = this.spellBuf.length;
        if (reader && n >= SPELL_LIVE_MIN_FRAMES && n - this.spellReadAt >= Math.max(SPELL_LIVE_EVERY, Math.floor(n / 40))) {
          this.spellReadAt = n;
          const read = await reader(this.spellBuf, aspect, true);
          if (read) result.spelling = { text: read[0].trim(), final: false };
        }
        return result;
      }
      if (!this.spellBuf.length) return result;
      this.spellAbsent += 1;
      if (this.spellAbsent < SPELL_MODE_END_ABSENT) { this.spellBuf.push(raw); return result; }
      const keep = this.spellBuf.length - (SPELL_MODE_END_ABSENT - 1);
      const clip = keep > 0 ? this.spellBuf.slice(0, keep) : this.spellBuf;
      this.spellBuf = [];
      this.spellAbsent = 0;
      this.spellReadAt = 0;
      const read = reader ? await reader(clip, aspect, false) : null;
      const text = read ? read[0].trim() : '';
      const conf = read ? read[1] : 0;
      if (!text || conf < SPELL_MODE_MIN_CONFIDENCE) { result.spelling = { text: '', final: true }; return result; }
      this.hitKind = 'spelled';
      this.lastClipTopK = [];
      this.lastClipEmb = null;
      Object.assign(result, { prediction: text, confidence: r4(conf), top_k: [{ label: text, confidence: r4(conf) }], commit: true, kind: 'spelled' });
      result.spelling = { text, final: true };
      this.sentence.add(text, null, now, 'spelled');
      result.translated_text = this.translate(text);
      this.lastCommittedSign = text;
      this.lastCommitTime = now;
      return result;
    }

    fluentReader() {
      if (!this.fluent) return null;
      const model = this.models.continuous(this.language);
      if (!model) return null;
      if (!this.reader || this.readerLang !== this.language || this.readerModel !== model) {
        let detect = null;
        let read = null;
        const seq = this.sequenceModel;
        const spelling = this.models.spelling(this.language);
        const letters = this.models.letters(this.language);
        if (seq && seq.labels.includes(F.SPELLING_LABEL) && spelling) {
          const spellIdx = seq.labels.indexOf(F.SPELLING_LABEL);
          detect = async (frames, aspect) => {
            const feats = F.clipFeatures(frames, aspect, seq.useFace);
            if (!feats) return 0;
            return (await seq.predict(feats))[0][spellIdx];
          };
          read = async (frames, aspect) => {
            const got = await spelling.read(frames, aspect, true, true);
            if (!got || got[1] < SPELL_MIN_CONFIDENCE || !R.wordLike(got[0])) return null;
            return got;
          };
        } else if (letters) {
          detect = async (frames, aspect) => letters.spellingScore(frames, aspect);
          read = async (frames, aspect) => {
            const got = letters.spell(frames, aspect);
            if (!got || got[0].length < 2 || got[1] < LETTERS_MIN_CONFIDENCE) return null;
            return got;
          };
        }
        this.reader = new R.ContinuousReader(model, Number(model.meta.min_confidence ?? FLUENT_MIN_CONFIDENCE), detect, read);
        this.readerLang = this.language;
        this.readerModel = model;
      }
      return this.reader;
    }

    // ------------------------------------------------------------------ Teach Echo
    personalLabel(language, value) {
      if (typeof value === 'string' && this.knownLabels(language).has(value)) return value;
      return P.cleanLabel(value);
    }

    async teach(command) {
      if (!command || typeof command !== 'object') throw new Error('teach must be an object');
      const action = command.action;
      if (action === 'start') {
        this.teachLabel = this.personalLabel(this.language, command.label);
        this.teachFrames = [];
        return { type: 'teach', status: 'recording', label: this.teachLabel };
      }
      if (action === 'cancel') { this.teachFrames = null; return { type: 'teach', status: 'cancelled' }; }
      if (action === 'correct') {
        const label = this.personalLabel(this.language, command.label);
        const emb = this.lastClipEmb;
        const lang = this.lastClipLang;
        const model = this.sequenceModel;
        if (!emb || lang !== this.language || !model) return { type: 'teach', status: 'no_sign', label };
        const examples = this.mine.add(lang, label, [emb]);
        const wrong = command.wrong;
        const words = this.sentence.words;
        if (typeof wrong === 'string' && wrong !== label && words.length && words[words.length - 1].sign === wrong) words[words.length - 1].sign = label;
        this.lastClipEmb = null;
        return {
          type: 'teach', status: 'done', corrected: true, label, language: lang, known: this.knownLabels(lang).has(label),
          model: this.models.modelKey(lang), examples, embedding: Array.from(emb, r4),
        };
      }
      if (action === 'forget') {
        const label = this.personalLabel(this.language, command.label);
        this.mine.remove(this.language, label);
        return { type: 'teach', status: 'forgotten', label };
      }
      if (action !== 'stop') throw new Error('unknown teach action');
      const frames = this.teachFrames;
      const label = this.teachLabel;
      this.teachFrames = null;
      if (!frames || !frames.length) throw new Error('nothing recorded');
      const model = this.sequenceModel;
      if (!model || !model.hasEmbedding) return { type: 'teach', status: 'unavailable', label };
      const aspect = this.videoAspect || G.DEFAULT_ASPECT;
      const clips = P.cutSigns(frames, aspect);
      const feats = [];
      const lens = [];
      for (const c of clips) {
        const f = F.clipFeatures(c, aspect, model.useFace);
        if (f) { feats.push(f); lens.push(c.length); }
      }
      if (!feats.length) return { type: 'teach', status: 'no_sign', label };
      let best = 0;
      for (let i = 1; i < feats.length; i += 1) if (lens[i] > lens[best]) best = i;
      const [, emb] = await model.predict(feats[best]);
      if (!emb) return { type: 'teach', status: 'unavailable', label };
      const examples = this.mine.add(this.language, label, [emb]);
      return {
        type: 'teach', status: 'done', label, language: this.language, known: this.knownLabels(this.language).has(label),
        model: this.models.modelKey(this.language), examples, embedding: Array.from(emb, r4),
      };
    }

    loadPersonal(items) {
      if (!Array.isArray(items) || items.length > P.SessionSigns.MAX_WORDS) throw new Error('personal must be a list of taught signs');
      let loaded = 0;
      let skipped = 0;
      for (const item of items) {
        try {
          if (!item || typeof item !== 'object') throw new Error();
          const lang = validateSignLanguage(item.language);
          if (!this.models.sequence(lang) || item.model !== this.models.modelKey(lang)) throw new Error();
          const emb = item.embeddings;
          if (!Array.isArray(emb) || !emb.length || emb.length > P.SessionSigns.MAX_EXAMPLES || emb.some((e) => !Array.isArray(e) || e.length !== P.EMBED_DIM)) throw new Error();
          this.mine.add(lang, this.personalLabel(lang, item.label), emb.map((e) => Float64Array.from(e, Number)));
          loaded += 1;
        } catch (_) {
          skipped += 1;
        }
      }
      return { type: 'personal', loaded, skipped };
    }

    // ------------------------------------------------------------------ replies
    stats() {
      let fps = 0;
      const ft = this.frameTimes;
      if (ft.length >= 2) {
        const span = ft[ft.length - 1] - ft[0];
        if (span > 1e-6) fps = (ft.length - 1) / span;
      }
      const lat = this.latencies.length ? this.latencies.reduce((a, b) => a + b, 0) / this.latencies.length : 0;
      return { fps: r1(fps), avg_latency_ms: r1(lat) };
    }

    /** What the server sends for one landmark message. */
    async processLandmarksPayload(value, face) {
      const vec = parseLandmarkVector(value);
      if (this.teachFrames !== null) {
        if (this.teachFrames.length < TEACH_MAX_FRAMES) this.teachFrames.push(vec);
        return { teaching: true, frames: this.teachFrames.length, landmarks_found: hasHands(vec) };
      }
      const raw = await this.processLandmarks(vec, L.parseFaceVector(face));
      const stats = this.stats();
      const payload = {
        landmarks_found: raw.landmarks_found,
        sign: raw.prediction || '',
        confidence: raw.confidence,
        top_k: raw.top_k,
        translation: raw.translated_text,
        fps: stats.fps,
        latency_ms: stats.avg_latency_ms,
        commit: raw.commit,
        demo_mode: this.models.demoMode ? this.models.demoMode() : !this.sequenceModel,
      };
      if ('clip_top_k' in raw) payload.clip_top_k = raw.clip_top_k;
      if (raw.expression) payload.expression = raw.expression;
      if (raw.sentence) payload.sentence = raw.sentence;
      if (raw.retract) payload.retract = raw.retract;
      if (raw.kind) payload.kind = raw.kind;
      if ('spelling' in raw) payload.spelling = raw.spelling;
      if (this.debug) {
        payload._debug = {
          recording: this.segmenter.recording, moving: this.segmenter.moving, candidate: this.candidate, hits: this.candidateHits,
          piece: this.piece ? this.piece.length : 0, pieceSaid: this.pieceSaid, span: this.span.length, spelling: this.spelling,
        };
      }
      return payload;
    }
  }

  root.EchoSession = { TranslationSession, parseLandmarkVector, handRaised };
})(typeof self !== 'undefined' ? self : this);
