/* Echo engine: signs a visitor taught Echo in this browser ("Teach Echo").
 * Port of SessionSigns, clean_label and cut_signs from echo/pipeline/personal.py.
 */
(function (root) {
  'use strict';

  const F = root.EchoFeatures;
  const MATCH_SIMILARITY = 0.8;
  const MATCH_MARGIN = 0.04;
  const MIN_EXAMPLES = 2;
  const EMBED_DIM = 256;

  /** A taught word as shown to people: letters (any script), digits, spaces, ' and -; at most 30. */
  function cleanLabel(value) {
    const label = String(value ?? '').split(/\s+/).filter(Boolean).join(' ');
    const chars = [...label];
    if (!label || chars.length > 30 || !/^[\p{L}\p{N}]/u.test(label) || !chars.every((c) => /[\p{L}\p{M}\p{N} '-]/u.test(c))) {
      throw new Error('use letters, numbers, spaces or dashes (up to 30)');
    }
    return label;
  }

  /** Cut a recording into single signs, as the live stream would. */
  function cutSigns(frames, aspect, fps = 30) {
    const seg = new F.SignSegmenter();
    const clips = [];
    let t = 0;
    const empty = new Float32Array(frames[0] ? frames[0].length : 189);
    const all = frames.concat(Array(F.SignSegmenter.END_ABSENT + 1).fill(empty));
    for (const f of all) {
      t += 1 / fps;
      const c = seg.feed(f, t, aspect);
      if (c) clips.push(c);
    }
    if (!clips.length) {
      const span = F.activeSpan(frames);
      if (span && span[1] - span[0] >= 8) clips.push(frames.slice(span[0], span[1]));
    }
    return clips;
  }

  const unit = (e) => {
    let n = 0;
    for (const v of e) n += v * v;
    n = Math.max(Math.sqrt(n), 1e-6);
    return Float64Array.from(e, (v) => v / n);
  };
  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
    return s;
  };

  class SessionSigns {
    constructor() { this.byLang = {}; } // lang -> [{label, emb}]

    add(language, label, embeddings) {
      const rows = embeddings.map((e) => {
        if (e.length !== EMBED_DIM || !Array.from(e).every(Number.isFinite)) throw new Error('bad fingerprint');
        return unit(e);
      });
      if (!rows.length) throw new Error('bad fingerprint');
      const list = this.byLang[language] || [];
      const labels = new Set(list.map((x) => x.label));
      if (!labels.has(label) && labels.size >= SessionSigns.MAX_WORDS) throw new Error(`at most ${SessionSigns.MAX_WORDS} taught signs`);
      const others = list.filter((x) => x.label !== label);
      const mine = list.filter((x) => x.label === label).map((x) => x.emb).concat(rows).slice(-SessionSigns.MAX_EXAMPLES);
      this.byLang[language] = others.concat(mine.map((emb) => ({ label, emb })));
      return mine.length;
    }

    remove(language, label) {
      if (this.byLang[language]) this.byLang[language] = this.byLang[language].filter((x) => x.label !== label);
    }

    /** Known words count after one correction; new words need MIN_EXAMPLES takes. */
    match(language, embedding, similarity = MATCH_SIMILARITY, margin = MATCH_MARGIN, known = null) {
      if (!embedding) return null;
      const list = this.byLang[language] || [];
      const counts = {};
      for (const x of list) counts[x.label] = (counts[x.label] || 0) + 1;
      const need = (lab) => (known && known.has(lab) ? 1 : MIN_EXAMPLES);
      const rows = list.filter((x) => counts[x.label] >= need(x.label));
      if (!rows.length) return null;
      const best = new Map();
      for (const x of rows) {
        const s = dot(x.emb, embedding);
        if (!best.has(x.label) || s > best.get(x.label)) best.set(x.label, s);
      }
      const ranked = [...best.entries()].sort((a, b) => b[1] - a[1]);
      const [top, topS] = ranked[0];
      const runner = ranked.length > 1 ? ranked[1][1] : -1;
      if (topS < similarity || topS - runner < margin) return null;
      return { label: top, similarity: topS, margin: topS - runner, examples: rows.filter((x) => x.label === top).length };
    }
  }
  SessionSigns.MAX_WORDS = 40;
  SessionSigns.MAX_EXAMPLES = 6;

  root.EchoPersonal = { SessionSigns, cleanLabel, cutSigns, EMBED_DIM };
})(typeof self !== 'undefined' ? self : this);
