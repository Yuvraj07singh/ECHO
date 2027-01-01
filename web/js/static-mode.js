/* Echo without a server: the static build (scripts/build_static.py) loads this before every other
 * script.  The pages are unchanged; this file answers what they would ask the server:
 *   - /ws/translate  -> a local socket to the recognition engine in a Web Worker (js/engine/)
 *   - /api/...       -> files written at build time (dictionary, demos, config), or a clear "no"
 * Video and hand positions never leave the device; only words go out for translation (MyMemory).
 */
(function () {
  'use strict';

  const ROOT = '/static';
  const script = document.currentScript;
  const VERSION = (script && new URL(script.src, location.href).searchParams.get('v')) || '';
  const withV = (u) => (VERSION ? `${u}${u.includes('?') ? '&' : '?'}v=${VERSION}` : u);
  const RealWebSocket = window.WebSocket;
  const realFetch = window.fetch.bind(window);

  window.ECHO_STATIC = true;

  // ------------------------------------------------------------------ the engine worker
  let worker = null;
  let nextId = 1;
  const sockets = new Map();

  function engine() {
    if (worker) return worker;
    worker = new Worker(withV(`${ROOT}/js/engine/engine-worker.js`));
    worker.onmessage = (evt) => {
      const m = evt.data || {};
      if (m.engine) { status(m); return; }
      const sock = sockets.get(m.id);
      if (sock) sock._deliver(m.data);
    };
    worker.onerror = (evt) => {
      console.error('Echo engine failed to start:', evt.message || evt);
      status({ engine: 'error', label: 'engine', detail: evt.message || 'could not start' });
    };
    return worker;
  }

  /** Stands in for WebSocket('/ws/translate'): same events, same messages, no network. */
  class LocalSocket {
    constructor(url) {
      this.url = url;
      this.id = nextId++;
      this.readyState = LocalSocket.CONNECTING;
      this.binaryType = 'blob';
      this.protocol = '';
      this.extensions = '';
      this.bufferedAmount = 0;
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      this._listeners = {};
      sockets.set(this.id, this);
      let w;
      try {
        w = engine();
      } catch (err) {
        setTimeout(() => this._finish(1011, 'engine unavailable'), 0);
        return;
      }
      w.postMessage({ op: 'open', id: this.id });
      setTimeout(() => {
        if (this.readyState !== LocalSocket.CONNECTING) return;
        this.readyState = LocalSocket.OPEN;
        this._emit('open', new Event('open'));
      }, 0);
    }

    send(data) {
      if (this.readyState !== LocalSocket.OPEN) throw new DOMException('WebSocket is not open', 'InvalidStateError');
      engine().postMessage({ op: 'send', id: this.id, data: typeof data === 'string' ? data : null });
    }

    close(code = 1000, reason = '') {
      if (this.readyState >= LocalSocket.CLOSING) return;
      this.readyState = LocalSocket.CLOSING;
      setTimeout(() => this._finish(code, reason), 0);
    }

    addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); }
    removeEventListener(type, fn) { this._listeners[type] = (this._listeners[type] || []).filter((f) => f !== fn); }
    dispatchEvent(evt) { this._emit(evt.type, evt); return true; }

    _deliver(payload) {
      if (this.readyState !== LocalSocket.OPEN) return;
      count(payload);
      this._emit('message', new MessageEvent('message', { data: JSON.stringify(payload) }));
    }

    _finish(code, reason) {
      if (this.readyState === LocalSocket.CLOSED) return;
      this.readyState = LocalSocket.CLOSED;
      sockets.delete(this.id);
      if (worker) worker.postMessage({ op: 'close', id: this.id });
      const evt = new CloseEvent('close', { code, reason, wasClean: code === 1000 });
      this._emit('close', evt);
    }

    _emit(type, evt) {
      const handler = this[`on${type}`];
      if (typeof handler === 'function') handler.call(this, evt);
      (this._listeners[type] || []).slice().forEach((fn) => fn.call(this, evt));
    }
  }
  LocalSocket.CONNECTING = 0;
  LocalSocket.OPEN = 1;
  LocalSocket.CLOSING = 2;
  LocalSocket.CLOSED = 3;

  function EchoWebSocket(url, protocols) {
    let path = '';
    try {
      path = new URL(url, location.href).pathname;
    } catch (_) {}
    if (path === '/ws/translate') return new LocalSocket(url);
    return protocols === undefined ? new RealWebSocket(url) : new RealWebSocket(url, protocols);
  }
  EchoWebSocket.CONNECTING = 0;
  EchoWebSocket.OPEN = 1;
  EchoWebSocket.CLOSING = 2;
  EchoWebSocket.CLOSED = 3;
  EchoWebSocket.prototype = RealWebSocket.prototype;
  window.WebSocket = EchoWebSocket;

  // ------------------------------------------------------------------ a little status line
  // Only what the visitor waits for (the runtime and the sign reader, first visit only) is shown;
  // the rest downloads quietly in the background.
  let note = null;
  let noteTimer = null;
  const waiting = {};
  function status(m) {
    if (m.engine === 'progress' && m.blocking) {
      waiting[m.label] = m;
      let got = 0;
      let total = 0;
      Object.values(waiting).forEach((w) => { got += w.got; total += w.total; });
      if (got < total) show(`Getting Echo ready on this device: ${Math.round(got / 1048576)} of ${Math.round(total / 1048576)} MB (first visit only)`);
    } else if (m.engine === 'ready') {
      Object.keys(waiting).forEach((k) => delete waiting[k]);
      if (note) show('Echo is ready. Start signing.', 'success', 2500);
    } else if (m.engine === 'error') {
      show('Echo couldn’t finish downloading its sign reader. Check the connection and reload the page.', 'error', 8000);
    }
  }
  function show(text, type = 'info', hideAfter = 0) {
    if (!document.body) return;
    if (!note) {
      note = document.createElement('div');
      note.setAttribute('role', 'status');
      (document.getElementById('toast-container') || document.body).appendChild(note);
    }
    note.className = `toast toast-${type}`;
    note.textContent = text;
    clearTimeout(noteTimer);
    if (hideAfter) noteTimer = setTimeout(() => { if (note) { note.remove(); note = null; } }, hideAfter);
  }

  // ------------------------------------------------------------------ this browser's numbers (status page)
  const STATS_KEY = 'echo_static_stats_v1';
  let stats = { total_predictions: 0, total_connections: 0, fps: 0, avg_latency_ms: 0 };
  try { stats = Object.assign(stats, JSON.parse(localStorage.getItem(STATS_KEY)) || {}); } catch (_) {}
  let statsDirty = false;
  function count(p) {
    if (!p || p.error || p.type || p.teaching || p.status) return;
    if (p.commit) stats.total_predictions += 1;
    if (p.fps) stats.fps = p.fps;
    if (p.latency_ms) stats.avg_latency_ms = p.latency_ms;
    if (!statsDirty) {
      statsDirty = true;
      setTimeout(() => {
        statsDirty = false;
        try { localStorage.setItem(STATS_KEY, JSON.stringify(stats)); } catch (_) {}
      }, 2000);
    }
  }

  // ------------------------------------------------------------------ /api/* answered from files
  const json = (body, status = 200, headers = {}) =>
    new Response(JSON.stringify(body), { status, headers: Object.assign({ 'Content-Type': 'application/json' }, headers) });
  const file = async (name) => {
    const res = await realFetch(withV(`${ROOT}/api/${name}`));
    if (!res.ok) return json({ error: 'not available in this version of Echo' }, res.status === 404 ? 404 : 503);
    return json(await res.json());
  };
  const LANGS = ['asl', 'isl'];

  const demoIndex = {};
  function halfToFloat(h) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) return s * 2 ** -14 * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * 2 ** (e - 15) * (1 + f / 1024);
  }
  async function demo(lang, sign) {
    if (!LANGS.includes(lang)) return json({ error: 'unknown sign language' }, 400);
    if (!demoIndex[lang]) {
      demoIndex[lang] = realFetch(withV(`${ROOT}/api/demos/${lang}/index.json`)).then((r) => (r.ok ? r.json() : {}));
    }
    const index = await demoIndex[lang].catch(() => ({}));
    const hit = index[sign.slice(0, 80)];
    if (!hit) return json({ error: 'no demo for this sign' }, 404);
    const [n, T] = hit;
    const res = await realFetch(withV(`${ROOT}/api/demos/${lang}/${n}.bin`));
    if (!res.ok) return json({ error: 'no demo for this sign' }, 404);
    const half = new Uint16Array(await res.arrayBuffer());
    const frames = [];
    for (let t = 0, k = 0; t < T; t += 1) {
      const pts = [];
      for (let p = 0; p < 63; p += 1, k += 2) pts.push([Math.round(halfToFloat(half[k]) * 1e4) / 1e4, Math.round(halfToFloat(half[k + 1]) * 1e4) / 1e4]);
      frames.push(pts);
    }
    return json({ sign, language: lang, frames }, 200, { 'Cache-Control': 'public, max-age=86400' });
  }

  async function api(url, method) {
    const path = url.pathname.replace(/\/+$/, '');
    const q = url.searchParams;
    const lang = (q.get('lang') || 'asl').toLowerCase();
    if (method === 'GET' || method === 'HEAD') {
      switch (path) {
        case '/api/health':
        case '/api/ready':
        case '/api/config':
        case '/api/languages':
          return file(`${path.slice(5)}.json`);
        case '/api/community/stats':
          return file('community-stats.json');
        case '/api/stats': {
          const res = await file('stats.json');
          if (!res.ok) return res;
          const body = await res.json();
          return json(Object.assign(body, stats, { uptime_seconds: body.uptime_seconds }));
        }
        case '/api/signs':
          if (!LANGS.includes(lang)) return json({ error: 'unknown sign language' }, 400);
          return file(`signs-${lang}.json`);
        case '/api/dictionary':
          if (!LANGS.includes(lang)) return json({ error: 'unknown sign language' }, 400);
          return file(`dictionary-${lang}.json`);
        case '/api/dictionary/demo':
          return demo(lang, q.get('sign') || '');
        default:
          break;
      }
    }
    if (path === '/api/tts') return json({ error: 'tts unavailable' }, 503);
    if (path === '/api/settings' && method === 'POST') return json({ status: 'validated', settings: {} });
    if (path === '/api/csp-report') return new Response(null, { status: 204 });
    return json({ detail: 'Not available in the static version of Echo' }, 404);
  }

  window.fetch = function echoFetch(input, init) {
    let url;
    let method = 'GET';
    try {
      if (input instanceof Request) {
        url = new URL(input.url);
        method = input.method;
      } else {
        url = new URL(String(input), location.href);
      }
      if (init && init.method) method = String(init.method).toUpperCase();
    } catch (_) {
      return realFetch(input, init);
    }
    if (url.origin === location.origin && url.pathname.startsWith('/api/')) {
      return api(url, method).catch((err) => json({ error: String(err && err.message ? err.message : err) }, 503));
    }
    return realFetch(input, init);
  };

  // ------------------------------------------------------------------ get ready before the camera starts
  const CAMERA_PAGES = /^\/(talk|translator|signs)(\.html)?\/?$/;
  if (CAMERA_PAGES.test(location.pathname)) {
    const start = () => {
      let language = 'asl';
      try { language = (JSON.parse(localStorage.getItem('echo_settings_v1')) || {}).signLanguage === 'isl' ? 'isl' : 'asl'; } catch (_) {}
      try { engine().postMessage({ op: 'preload', language }); } catch (_) {}
    };
    if ('requestIdleCallback' in window) requestIdleCallback(start, { timeout: 2500 });
    else setTimeout(start, 1200);
  }
})();
