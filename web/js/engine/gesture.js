/* Echo engine: still hand shapes -> signs (HELLO, GOOD, I LOVE YOU...).
 * Port of echo/pipeline/gesture_recognizer.py (built-in signs; server-side custom signs are not
 * part of the public demo).
 */
(function (root) {
  'use strict';

  const DEFAULT_ASPECT = 0.75;
  const LANGUAGE_SIGNS = {
    asl: ['hello', 'thank_you', 'please', 'i_love_you', 'yes', 'good', 'bad', 'ok', 'peace', 'help', 'call_me', 'one', 'three', 'four', 'W', 'L'],
    isl: ['namaste', 'hello', 'help', 'good', 'bad', 'ok', 'peace', 'i_love_you', 'call_me', 'one'],
  };
  const SHAPE_SIGN = {
    asl: { fist: 'yes', thumbs_up: 'good', thumbs_down: 'bad', ok: 'ok', one: 'one', v: 'peace', three: 'three', w: 'W', four: 'four', call: 'call_me', l: 'L' },
    isl: { thumbs_up: 'good', thumbs_down: 'bad', ok: 'ok', one: 'one', v: 'peace', call: 'call_me' },
  };
  const HELD_SIGNS = new Set(['i_love_you', 'one', 'three', 'four', 'W', 'L', 'peace', 'ok', 'good', 'bad']);
  const EDGE = 0.004;
  const MIN_PALM = 0.02;
  const THUMB_OUT = 0.68;
  const MOUTH_EYES = 0.8;

  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const centre = (p) => {
    let x = 0;
    let y = 0;
    for (const k of [0, 5, 9, 13, 17]) { x += p[k][0]; y += p[k][1]; }
    return [x / 5, y / 5];
  };
  const pointAt = (raw, off, k) => [raw[off + k * 3], raw[off + k * 3 + 1], raw[off + k * 3 + 2]];
  const seen = (q) => q[0] !== 0 || q[1] !== 0 || q[2] !== 0;

  class SignGestureRecognizer {
    constructor(model) { this.model = model || null; }

    vocabulary(lang) { return this.model ? LANGUAGE_SIGNS[lang] || LANGUAGE_SIGNS.asl : []; }

    static hands(raw, aspect) {
      const out = [];
      for (const [side, start] of [['left', 0], ['right', 63]]) {
        let any = false;
        for (let i = start; i < start + 63; i += 1) if (raw[i] !== 0) { any = true; break; }
        if (!any) continue;
        let cut = false;
        const iso = [];
        for (let k = 0; k < 21; k += 1) {
          const x = raw[start + k * 3];
          const y = raw[start + k * 3 + 1];
          if (x < EDGE || y < EDGE || x > 1 - EDGE || y > 1 - EDGE) cut = true;
          iso.push([x, y * aspect]);
        }
        let palm = 0;
        for (const k of [5, 9, 13, 17]) palm += dist(iso[k], iso[0]);
        palm /= 4;
        out.push({ side, iso, palm, cut, usable: !cut && palm >= MIN_PALM });
      }
      return out;
    }

    /** One 189-number frame -> [label | null, confidence, top_k]. */
    predict(raw, language, aspect) {
      const lang = LANGUAGE_SIGNS[language] ? language : 'asl';
      aspect = aspect || DEFAULT_ASPECT;
      const hands = SignGestureRecognizer.hands(raw, aspect).filter((h) => h.usable);
      if (!hands.length) return [null, 0, []];
      const pose = [];
      for (let k = 0; k < 11; k += 1) pose.push(pointAt(raw, 126, k));
      const face = [];
      for (let k = 0; k < 10; k += 1) face.push(pointAt(raw, 159, k));
      if (!this.model) return [null, 0, []];
      for (const h of hands) {
        // Either hand, as it is (gesture_recognizer.py passes the isotropic points straight in).
        const prob = this.model.predictProba(h.iso);
        h.shapes = {};
        this.model.labels.forEach((l, i) => { h.shapes[l] = prob[i]; });
      }
      const candidates = [];
      const offer = (label, conf) => {
        if (!label || !LANGUAGE_SIGNS[lang].includes(label)) return;
        const have = candidates.find((c) => c[0] === label);
        if (!have) candidates.push([label, conf]);
        else if (conf > have[1]) have[1] = conf;
      };
      if (hands.length === 2) for (const [l, c] of this.twoHandSigns(hands[0], hands[1])) offer(l, c);
      if (!candidates.length || Math.max(...candidates.map((c) => c[1])) < 0.6) {
        for (const h of hands) for (const [l, c] of this.oneHandSigns(h, lang, pose, face, aspect)) offer(l, c);
      }
      const ranked = candidates.slice().sort((a, b) => b[1] - a[1]);
      const topK = ranked.slice(0, 5).map(([label, c]) => ({ label, confidence: Math.round(c * 1e4) / 1e4 }));
      if (!ranked.length) return [null, 0, topK];
      const [label, conf] = ranked[0];
      if (ranked.length > 1 && conf - ranked[1][1] < 0.15) return [null, 0, topK];
      return [label, conf, topK];
    }

    oneHandSigns(h, lang, pose, face, aspect) {
      let shape = null;
      let conf = -1;
      for (const l of this.model.labels) if (h.shapes[l] > conf) { shape = l; conf = h.shapes[l]; }
      if (shape === 'none') return [];
      if (SHAPE_SIGN[lang][shape]) return [[SHAPE_SIGN[lang][shape], conf]];
      const p = h.iso;
      if (shape === 'rock') {
        const thumb = dist(p[4], p[5]) / h.palm;
        if (thumb >= THUMB_OUT) return [['i_love_you', conf * Math.max(0, Math.min(1, (thumb - 0.55) / 0.2))]];
        return [];
      }
      if (shape === 'open_hand') {
        if (lang === 'asl') {
          const place = SignGestureRecognizer.openHandPlace(p, h.palm, pose, face, aspect);
          if (place) return [[place, conf]];
        }
        return [['hello', conf]];
      }
      return [];
    }

    /** THANK YOU (fingers at the mouth/chin) or PLEASE (hand on the chest). */
    static openHandPlace(p, palm, pose, face, aspect) {
      const mouthPts = [face[3], face[7], face[8]].filter(seen);
      if (mouthPts.length) {
        const mouth = [0, 0];
        for (const q of mouthPts) { mouth[0] += q[0]; mouth[1] += q[1] * aspect; }
        mouth[0] /= mouthPts.length;
        mouth[1] /= mouthPts.length;
        const near = Math.min(dist(p[8], mouth), dist(p[12], mouth));
        const e0 = face[1];
        const e1 = face[4];
        const eyesSeen = (e0[0] !== 0 || e0[1] !== 0) && (e1[0] !== 0 || e1[1] !== 0);
        const eye = eyesSeen ? Math.hypot(e0[0] - e1[0], (e0[1] - e1[1]) * aspect) : 0;
        if (near / palm < 1.1 && (eye <= 0 || near / eye < MOUTH_EYES)) return 'thank_you';
      }
      const s0 = pose[5];
      const s1 = pose[6];
      const shSeen = seen(s0) && seen(s1);
      if (shSeen) {
        const c = centre(p);
        const mid = [(s0[0] + s1[0]) / 2, ((s0[1] + s1[1]) / 2) * aspect];
        const width = Math.abs(s0[0] - s1[0]);
        const below = c[1] - mid[1];
        if (below > 0.9 * palm && Math.abs(c[0] - mid[0]) < 0.45 * width) return 'please';
      }
      return null;
    }

    twoHandSigns(a, b) {
      const out = [];
      const palm = (a.palm + b.palm) / 2;
      const pa = a.shapes;
      const pb = b.shapes;
      const g = (o, k) => o[k] || 0;
      const flatA = g(pa, 'holy') + g(pa, 'open_hand');
      const flatB = g(pb, 'holy') + g(pb, 'open_hand');
      const wrists = dist(a.iso[0], b.iso[0]) / palm;
      const tips = dist(a.iso[12], b.iso[12]) / palm;
      if (wrists < 1.6 && tips < 1.0 && Math.max(g(pa, 'holy'), g(pb, 'holy')) > 0.3) out.push(['namaste', Math.min(flatA, flatB)]);
      if (dist(centre(a.iso), centre(b.iso)) / palm < 1.8) {
        const fistA = g(pa, 'fist') + g(pa, 'thumbs_up');
        const fistB = g(pb, 'fist') + g(pb, 'thumbs_up');
        const openA = g(pa, 'open_hand') + g(pa, 'holy');
        const openB = g(pb, 'open_hand') + g(pb, 'holy');
        out.push(['help', Math.max(Math.min(fistA, openB), Math.min(fistB, openA))]);
      }
      return out;
    }
  }

  root.EchoGesture = { SignGestureRecognizer, LANGUAGE_SIGNS, SHAPE_SIGN, HELD_SIGNS, DEFAULT_ASPECT };
})(typeof self !== 'undefined' ? self : this);
