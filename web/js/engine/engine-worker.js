/* Echo engine worker: Echo's /ws/translate server, running in the visitor's browser.
 * Gets the same messages a page sends the server and answers with the same replies
 * (see echo/api/websocket_handler.py), so the pages work unchanged on a static host.
 * Nothing leaves the device except words sent for translation (MyMemory), as on the server.
 */
'use strict';

const VERSION = new URL(self.location.href).searchParams.get('v') || '';
const withV = (u) => (VERSION ? `${u}${u.includes('?') ? '&' : '?'}v=${VERSION}` : u);
importScripts(
  withV('../../vendor/ort/ort.wasm.min.js'),
  withV('features.js'),
  withV('handshape.js'),
  withV('gesture.js'),
  withV('language.js'),
  withV('readers.js'),
  withV('personal.js'),
  withV('session.js')
);

const ORT = self.ort;
ORT.env.wasm.numThreads = 1; // no SharedArrayBuffer on a static host
ORT.env.wasm.wasmPaths = new URL('../../vendor/ort/', self.location.href).href;
ORT.env.logLevel = 'error';

const MANIFEST_URL = new URL('../../engine/manifest.json', self.location.href).href;
const SETTINGS_KEYS = ['sign_language', 'target_languages', 'confidence_threshold', 'video_aspect', 'fluent', 'spell'];
const MODEL_CACHE = 'echo-models-v1';

// ----------------------------------------------------------------------------- downloads
/** Model files never change under one name (the name carries a hash): keep them across visits. */
async function cachedBytes(url, label, blocking = false) {
  let cache = null;
  try {
    cache = await caches.open(MODEL_CACHE);
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (_) {
    cache = null; // private mode etc.: just download
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  let bytes;
  if (res.body && total) {
    const reader = res.body.getReader();
    bytes = new Uint8Array(total);
    let got = 0;
    let shown = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > bytes.length) {
        const grown = new Uint8Array(Math.max(bytes.length * 2, got + value.length));
        grown.set(bytes);
        bytes = grown;
      }
      bytes.set(value, got);
      got += value.length;
      if (got - shown > 1 << 19 || got === total) { shown = got; progress(label, got, total, blocking); }
    }
    bytes = bytes.subarray(0, got);
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }));
      pruneCache(cache, url);
    } catch (_) {}
  }
  return bytes;
}

/** Drop older versions of the same model (same file name before the hash). */
async function pruneCache(cache, keep) {
  const stem = (u) => new URL(u).pathname.replace(/\.[0-9a-f]{8,}\.[a-z]+$/, '');
  try {
    for (const req of await cache.keys()) if (req.url !== keep && stem(req.url) === stem(keep)) await cache.delete(req);
  } catch (_) {}
}

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

/** Download progress for the page (it shows only what visitors wait for: blocking downloads). */
const progressAt = {};
function progress(label, got, total, blocking) {
  const now = Date.now();
  if (now - (progressAt[label] || 0) < 200 && got < total) return;
  progressAt[label] = now;
  self.postMessage({ engine: 'progress', label, got, total, blocking });
}

// ----------------------------------------------------------------------------- models
let manifest = null;
const hub = { seq: {}, spell: {}, letters: {}, cont: {} };
/** What a TranslationSession reads its models from (null while one is still downloading). */
const models = {
  gesture: new self.EchoGesture.SignGestureRecognizer(null),
  sequence: (lang) => hub.seq[lang] || null,
  spelling: (lang) => hub.spell[lang] || null,
  letters: (lang) => hub.letters[lang] || null,
  continuous: (lang) => hub.cont[lang] || null,
  modelKey: (lang) => {
    const L = manifest && manifest.languages[lang];
    return (L && L.signs && L.signs.key) || '';
  },
  demoMode: () => !(manifest && Object.values(manifest.languages).some((l) => l.signs)),
};

const loads = new Map();
function once(key, fn) {
  if (!loads.has(key)) {
    const p = fn().then((v) => {
      self.postMessage({ engine: 'loaded', label: key });
      return v;
    }, (err) => {
      loads.delete(key); // try again next time
      self.postMessage({ engine: 'error', label: key, detail: String(err && err.message ? err.message : err).slice(0, 200) });
      throw err;
    });
    loads.set(key, p);
  }
  return loads.get(key);
}

const base = (u) => new URL(u, MANIFEST_URL).href;

function loadManifest() {
  return once('manifest', async () => {
    manifest = await fetchJSON(MANIFEST_URL);
    await Promise.all([loadHandshape(), loadTranslations()]);
  });
}

function loadHandshape() {
  return once('handshape', async () => {
    if (!manifest.handshape) return;
    const H = self.EchoHandshape;
    models.gesture.model = new H.HandshapeModel(await H.loadArrays(base(manifest.handshape)));
  });
}

/** ONNX Runtime's WebAssembly (15 MB): kept across visits like the models. */
function loadRuntime() {
  return once('runtime', async () => {
    const url = new URL(withV('../../vendor/ort/ort-wasm-simd-threaded.wasm'), self.location.href).href;
    ORT.env.wasm.wasmBinary = await cachedBytes(url, 'engine', true);
  });
}

async function onnx(Cls, entry, label, blocking = false) {
  const [meta, bytes] = await Promise.all([fetchJSON(base(entry.meta)), cachedBytes(base(entry.onnx), label, blocking), loadRuntime()]);
  return Cls.load(bytes, meta);
}

function loadSigns(lang) {
  const entry = manifest.languages[lang] && manifest.languages[lang].signs;
  if (!entry) return Promise.resolve(null);
  return once(`${lang}:signs`, async () => {
    hub.seq[lang] = await onnx(self.EchoReaders.SequenceModel, entry, `${lang}:signs`, true);
    self.postMessage({ engine: 'ready', label: `${lang}:signs` });
  });
}

function loadSpelling(lang) {
  const L = manifest.languages[lang] || {};
  if (L.spelling) {
    return once(`${lang}:spelling`, async () => {
      const [model, lm] = await Promise.all([
        onnx(self.EchoReaders.SpellingModel, L.spelling, `${lang.toUpperCase()} fingerspelling reader`),
        L.spelling.lm ? fetchJSON(base(L.spelling.lm)).catch(() => null) : null,
      ]);
      if (lm) model.setLM(lm);
      hub.spell[lang] = model;
    });
  }
  if (L.letters) {
    return once(`${lang}:letters`, async () => {
      const H = self.EchoHandshape;
      hub.letters[lang] = new H.LettersModel(await H.loadArrays(base(L.letters)));
    });
  }
  return Promise.resolve(null);
}

function loadContinuous(lang) {
  const entry = manifest.languages[lang] && manifest.languages[lang].continuous;
  if (!entry) return Promise.resolve(null);
  return once(`${lang}:continuous`, async () => {
    hub.cont[lang] = await onnx(self.EchoReaders.ContinuousModel, entry, `${lang.toUpperCase()} fluent reader`);
  });
}

/** The sign model first (needed for every frame), then the rest in the background. */
function prepare(lang, fluent) {
  const ready = loadSigns(lang);
  ready.then(() => {
    loadSpelling(lang).catch(() => {});
    if (fluent) loadContinuous(lang).catch(() => {});
  }, () => {});
  return ready;
}

// ----------------------------------------------------------------------------- translation
const tr = {
  offline: {},
  codes: {},
  cache: new Map(),
  pending: new Set(),
  cooldownUntil: 0,
};
const COOLDOWN_MS = 60000;

function loadTranslations() {
  return once('translate', async () => {
    if (!manifest.translate) return;
    const data = await fetchJSON(base(manifest.translate));
    tr.offline = data.offline || {};
    tr.codes = data.mymemory_codes || {};
  });
}

const normWords = (t) => String(t).toLowerCase().replace(/[^\p{L}\p{N}_\s]/gu, '').split(/\s+/).filter(Boolean).join(' ');

/** MyMemory, keeping only translations of exactly this sentence (see translator.py). */
async function myMemory(text, src, dst) {
  const url = `https://api.mymemory.translated.net/get?q=${encodeURIComponent(text)}&langpair=${encodeURIComponent(`${src}|${dst}`)}`;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 8000);
  try {
    const res = await fetch(url, { signal: ctl.signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    if (!res.ok) throw new Error(`MyMemory HTTP ${res.status}`);
    const data = await res.json();
    if (!['200', 'None', 'undefined'].includes(String(data.responseStatus))) throw new Error(`MyMemory status ${data.responseStatus}`);
    const want = normWords(text);
    const matches = Array.isArray(data.matches) ? data.matches : [];
    const exact = matches.filter((m) => normWords(m.segment || '') === want && m['created-by'] !== 'MT!' && Number(m.match || 0) >= 0.98);
    const machine = matches.filter((m) => m['created-by'] === 'MT!' && normWords(m.segment || '') === want);
    exact.sort((a, b) => String(a.translation || '').split(/\s+/).length - String(b.translation || '').split(/\s+/).length);
    const best = machine[0] || exact[0];
    return best && best.translation ? String(best.translation).trim() : null;
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTranslation(text, source, target, key) {
  if (Date.now() < tr.cooldownUntil) return '';
  const src = tr.codes[source];
  const dst = tr.codes[target];
  if (!src || !dst) return '';
  try {
    const got = await myMemory(text, src, dst);
    if (got && got.trim() && got.trim() !== text.trim()) {
      tr.cache.set(key, got);
      if (tr.cache.size > 1000) tr.cache.delete(tr.cache.keys().next().value);
      return got;
    }
  } catch (_) {
    tr.cooldownUntil = Date.now() + COOLDOWN_MS;
  }
  return '';
}

/** Offline phrases at once; anything else from the cache, or "" while it is fetched in the background. */
function translateNow(text, targets, source = 'en') {
  const out = {};
  if (!targets.length) return out;
  if (!text || !text.trim()) { targets.forEach((l) => { out[l] = ''; }); return out; }
  const entry = tr.offline[text.trim().toLowerCase().replace(/_/g, ' ')];
  for (const lang of targets) {
    if (entry && entry[lang]) out[lang] = entry[lang];
    else if (lang === source) out[lang] = text;
    else {
      const key = `${source}:${lang}:${text}`;
      if (tr.cache.has(key)) out[lang] = tr.cache.get(key);
      else {
        out[lang] = '';
        if (!tr.pending.has(key) && Date.now() >= tr.cooldownUntil) {
          tr.pending.add(key);
          fetchTranslation(text, source, lang, key).finally(() => tr.pending.delete(key));
        }
      }
    }
  }
  return out;
}

/** A whole sentence, waiting for the online translations. */
async function translateSentence(text, targets, source = 'en') {
  const entry = tr.offline[text.trim().toLowerCase().replace(/_/g, ' ')];
  const out = {};
  await Promise.all(targets.map(async (lang) => {
    if (entry && entry[lang]) out[lang] = entry[lang];
    else if (lang === source) out[lang] = text;
    else {
      const key = `${source}:${lang}:${text}`;
      out[lang] = tr.cache.has(key) ? tr.cache.get(key) : await fetchTranslation(text, source, lang, key);
    }
  }));
  return out;
}

// ----------------------------------------------------------------------------- connections
// One per page socket (LocalSocket in static-mode.js), each with its own session, answered in order.
const S = self.EchoSession;
const conns = new Map();
const error = (code, detail) => (detail ? { error: code, detail } : { error: code });
const LOCAL_ONLY = 'this version of Echo tracks hands in the browser only';

function reply(c, msg) {
  if (c.open) self.postMessage({ id: c.id, data: msg });
}

async function finishSentence(c, sentence, targets) {
  const text = sentence.text || '';
  let translation = {};
  if (targets.length && text) {
    try {
      const all = await translateSentence(text, targets);
      for (const [k, v] of Object.entries(all)) if (v && v.trim().toLowerCase() !== text.trim().toLowerCase()) translation[k] = v;
    } catch (_) {
      translation = {};
    }
  }
  reply(c, { type: 'sentence_final', id: sentence.id, text, source: 'rules', translation });
}

async function handle(c, raw) {
  const session = c.session;
  if (typeof raw !== 'string') { reply(c, error('server_tracking_busy', LOCAL_ONLY)); return; }
  let message;
  try {
    message = JSON.parse(raw);
  } catch (_) {
    message = { frame: raw };
  }
  if (!message || typeof message !== 'object' || Array.isArray(message)) { reply(c, error('invalid_message')); return; }

  await loadManifest();
  const hasSettings = SETTINGS_KEYS.some((k) => k in message);
  if (hasSettings) {
    try {
      session.updateSettings(message);
    } catch (err) {
      reply(c, error('invalid_settings', err.message));
      return;
    }
    prepare(session.language, session.fluent);
  }
  if (message.reset) session.reset();

  if ('teach' in message) {
    await loadSigns(session.language).catch(() => {});
    let r;
    try {
      r = await session.teach(message.teach);
    } catch (err) {
      r = { type: 'teach', status: 'error', detail: err.message };
    }
    reply(c, r);
    return;
  }
  if ('personal' in message) {
    const langs = Array.isArray(message.personal) ? message.personal.map((i) => i && i.language).filter((l) => l === 'asl' || l === 'isl') : [];
    await Promise.all([...new Set(langs)].map((l) => loadSigns(l).catch(() => {})));
    let r;
    try {
      r = session.loadPersonal(message.personal);
    } catch (err) {
      r = { type: 'personal', status: 'error', detail: err.message };
    }
    reply(c, r);
    return;
  }
  if (message.simulate) { reply(c, error('simulation_disabled')); return; }

  if ('landmarks' in message) {
    const lang = session.language;
    const L = manifest.languages[lang];
    if (!hub.seq[lang] && L && L.signs) {
      // This language's sign reader is still downloading: say so rather than guess without it.
      prepare(lang, session.fluent);
      const lm = message.landmarks;
      let hands = false;
      if (Array.isArray(lm)) for (let i = 0; i < Math.min(126, lm.length); i += 1) if (lm[i]) { hands = true; break; }
      const r = { landmarks_found: hands, sign: '', confidence: 0, top_k: [], translation: {}, fps: 0, latency_ms: 0, commit: false, demo_mode: false, loading: true };
      if (Number.isInteger(message.seq)) r.seq = message.seq;
      reply(c, r);
      return;
    }
    if (session.fluent) loadContinuous(lang).catch(() => {});
    let r;
    try {
      r = await session.processLandmarksPayload(message.landmarks, message.face);
    } catch (err) {
      const bad = /^landmarks /.test(err.message);
      if (!bad) console.error('Echo engine:', err);
      reply(c, bad ? error('invalid_landmarks', err.message) : error('processing_failed'));
      return;
    }
    if (Number.isInteger(message.seq)) r.seq = message.seq;
    if (r.sentence) r.sentence.ai = false;
    reply(c, r);
    if (r.sentence) finishSentence(c, r.sentence, session.targetLanguages.slice());
    return;
  }

  if (message.frame) { reply(c, error('server_tracking_busy', LOCAL_ONLY)); return; }
  if (hasSettings || message.reset) {
    reply(c, { status: 'settings_updated', sign_language: session.language, target_languages: session.targetLanguages, confidence_threshold: session.confidenceThreshold });
  } else {
    reply(c, error('no_frame'));
  }
}

self.onmessage = (evt) => {
  const m = evt.data || {};
  if (m.op === 'open') {
    const c = { id: m.id, open: true, queue: Promise.resolve() };
    c.session = new S.TranslationSession(models, (text, targets) => translateNow(text, targets));
    // Tests replay recordings with the recording's own clock (send {time}) so results don't depend on speed.
    if (m.manualClock) { c.now = 0; c.session.clock = () => c.now; }
    if (m.debug) c.session.debug = true;
    conns.set(m.id, c);
    loadManifest().then(() => prepare(c.session.language, false)).catch(() => {});
  } else if (m.op === 'close') {
    const c = conns.get(m.id);
    if (c) c.open = false;
    conns.delete(m.id);
  } else if (m.op === 'preload') {
    loadManifest().then(() => prepare(m.language === 'isl' ? 'isl' : 'asl', false)).catch(() => {});
  } else if (m.op === 'send') {
    const c = conns.get(m.id);
    if (!c) return;
    c.queue = c.queue.then(() => {
      if (!c.open) return null;
      if (typeof m.time === 'number' && 'now' in c) c.now = m.time;
      return handle(c, m.data);
    }).catch((err) => {
      console.error('Echo engine:', err);
      reply(c, error('processing_failed'));
    });
  }
};
