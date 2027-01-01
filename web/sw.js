/* Echo's service worker: makes Echo installable and shows an offline page when there is no
   connection.  It never caches API calls, the live stream or the app's own scripts (the browser's
   cache and the ?v= versions handle those), so a new release is never hidden behind an old copy.
   (The big tracking and recognition files are kept by the pages themselves: asset-cache.js.) */
'use strict';

const CACHE = 'echo-shell-v1';
const OFFLINE = '/static/offline.html';
const SHELL = [OFFLINE, '/static/icons/icon-192.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      // Only this worker's own older copies: the tracking and recognition files the pages keep
      // (asset-cache.js, 'echo-assets-*') must survive an update of this worker.
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('echo-shell-') && k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  // Only page loads: the network first, the offline page if there is none.
  if (event.request.mode !== 'navigate') return;
  event.respondWith(fetch(event.request).catch(() => caches.match(OFFLINE)));
});
