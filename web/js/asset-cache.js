/* Echo's file cache: the big downloads (tracking models, the recognition runtime and sign models)
   kept on this device between visits.
   Some hosts send big files through a one-time download link marked "don't cache" (Hugging Face
   static Spaces do), so the browser's own cache never reuses them: every visit to a camera page
   fetched the ~35 MB of tracking files again.  Here they are kept in Cache Storage under Echo's
   own address instead, which stays the same from visit to visit.
   opts.gz: the host also has a gzip-compressed copy (name + ".gz", made by the static build);
   fetch that and unpack it here.  Runs in pages and in workers (a classic script). */
(function (root) {
  'use strict';

  const CACHE = 'echo-assets-v1';
  const OLD_CACHES = ['echo-models-v1'];
  const inflight = new Map();

  async function openCache() {
    try {
      if (!root.caches) return null; // http:// (not a secure context) or a very old browser
      const cache = await root.caches.open(CACHE);
      if (!openCache.cleaned) {
        openCache.cleaned = true;
        OLD_CACHES.forEach((name) => root.caches.delete(name).catch(() => {}));
      }
      return cache;
    } catch (_) {
      return null; // private browsing in some browsers
    }
  }

  const absolute = (url) => new URL(url, root.location.href).href;

  /** The address of the compressed copy: /a/b.wasm?v=1 → /a/b.wasm.gz?v=1. */
  function gzAddress(url) {
    const u = new URL(url);
    u.pathname += '.gz';
    return u.href;
  }

  /** Same file, another version: same path once a content hash is left out (?v= is ignored). */
  const stem = (url) => new URL(url).pathname.replace(/\.[0-9a-f]{8,}(\.[a-z0-9]+)$/i, '$1');

  async function prune(cache, keep) {
    try {
      for (const req of await cache.keys()) {
        if (req.url !== keep && stem(req.url) === stem(keep)) await cache.delete(req);
      }
    } catch (_) {}
  }

  /** The body, unpacked if it is gzip data (checked from its first bytes, so a host that
   *  unpacks .gz files itself works too). */
  async function unpacked(stream) {
    const reader = stream.getReader();
    const first = await reader.read();
    const rest = new ReadableStream({
      start(ctrl) { if (!first.done) ctrl.enqueue(first.value); else ctrl.close(); },
      async pull(ctrl) {
        const r = await reader.read();
        if (r.done) ctrl.close();
        else ctrl.enqueue(r.value);
      },
      cancel(reason) { return reader.cancel(reason); },
    });
    const v = first.value;
    const gzip = !first.done && v.length >= 2 && v[0] === 0x1f && v[1] === 0x8b;
    return gzip ? rest.pipeThrough(new root.DecompressionStream('gzip')) : rest;
  }

  /** Download → a stream of the file's bytes, counting progress as it arrives. */
  async function download(url, opts) {
    const canUnpack = typeof root.DecompressionStream === 'function' && typeof ReadableStream === 'function';
    let res = null;
    if (opts.gz && canUnpack) {
      try {
        res = await fetch(gzAddress(url));
        if (!res.ok) res = null;
      } catch (_) {
        res = null;
      }
    }
    if (!res) res = await fetch(url);
    if (!res.ok) throw new Error(`${opts.label || url}: HTTP ${res.status}`);
    const total = Number(res.headers.get('content-length')) || 0;
    if (!res.body) return { stream: null, res, total };
    let body = res.body;
    if (opts.onProgress) {
      let got = 0;
      body = body.pipeThrough(new TransformStream({
        transform(chunk, ctrl) {
          got += chunk.length;
          try { opts.onProgress(got, total); } catch (_) {}
          ctrl.enqueue(chunk);
        },
      }));
    }
    return { stream: canUnpack ? await unpacked(body) : body, res, total };
  }

  async function fetchBytes(url, opts) {
    const cache = await openCache();
    if (cache) {
      const hit = await cache.match(url).catch(() => null);
      if (hit) return new Uint8Array(await hit.arrayBuffer());
    }
    const { stream, res } = await download(url, opts);
    const bytes = new Uint8Array(stream ? await new Response(stream).arrayBuffer() : await res.arrayBuffer());
    if (cache) {
      try {
        await cache.put(url, new Response(bytes, { headers: { 'Content-Type': opts.type || 'application/octet-stream' } }));
        prune(cache, url);
      } catch (_) {} // out of space: it still works, it just downloads again next time
    }
    return bytes;
  }

  /** Run fn with the file to itself across this site's pages and workers, so two threads
   *  starting at once download it once: the second finds it in the cache. */
  function exclusive(url, fn) {
    const locks = root.navigator && root.navigator.locks;
    if (!locks || typeof locks.request !== 'function') return fn();
    return locks.request(`echo-asset ${url}`, fn);
  }

  /** url → Promise<Uint8Array>.  opts: { gz, label, type, onProgress(got, total) }. */
  function bytes(url, opts = {}) {
    const key = absolute(url);
    if (!inflight.has(key)) {
      const p = exclusive(key, () => fetchBytes(key, opts));
      inflight.set(key, p);
      p.then(() => inflight.delete(key), () => inflight.delete(key));
    }
    return inflight.get(key);
  }

  /** url → Promise<string>: a blob: address of the cached file, for loaders that only take an
   *  address (MediaPipe's WebAssembly).  Call URL.revokeObjectURL when done with it. */
  async function objectURL(url, opts = {}) {
    const data = await bytes(url, opts);
    return URL.createObjectURL(new Blob([data], { type: opts.type || 'application/octet-stream' }));
  }

  /** Download into the cache without keeping the bytes (page prefetch while the visitor reads). */
  function warm(url, opts = {}) {
    return bytes(url, opts).then(() => true, () => false);
  }

  root.EchoAssets = { bytes, objectURL, warm, gzAddress, CACHE };
})(typeof self !== 'undefined' ? self : this);
