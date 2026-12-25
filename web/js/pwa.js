/* Installable app: registers the service worker (sw.js), which shows a friendly page when the
   phone is offline, and keeps the browser's install offer for the "Install Echo" item in the
   phone menu (shell.js).  Everything else loads from the network as usual. */
(() => {
  'use strict';
  if ('serviceWorker' in navigator && location.protocol === 'https:') {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    });
  }
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    window.EchoInstallPrompt = e;
  });
  window.addEventListener('appinstalled', () => {
    window.EchoInstallPrompt = null;
  });
})();
