/* Installable app: registers the service worker (sw.js), which shows a friendly page when the
   phone is offline.  Everything else loads from the network as usual. */
(() => {
  'use strict';
  if ('serviceWorker' in navigator && location.protocol === 'https:') {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    });
  }
})();
