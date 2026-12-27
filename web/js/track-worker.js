/* Hand tracking off the page's main thread.  On a phone, tracking one camera frame can take
   50-150 ms; done on the page itself, that froze scrolling and taps.  Here it runs in the
   background and the page only draws the result.  A classic (not module) worker: MediaPipe loads
   its WebAssembly runtime with importScripts, which module workers don't have. */
'use strict';

importScripts(`tracker-build.js${self.location.search}`);

let tracker = null;

self.onmessage = async (event) => {
  const m = event.data || {};
  if (m.type === 'init') {
    try {
      tracker = await self.EchoBuildTracker(m.cfg);
      self.postMessage({ type: 'ready', delegate: tracker.delegate, handTracker: tracker.handTracker, handDelegate: tracker.handDelegate });
    } catch (err) {
      self.postMessage({ type: 'error', message: String((err && err.message) || err) });
    }
    return;
  }
  if (m.type === 'frame') {
    try {
      if (!tracker) throw new Error('tracker not ready');
      self.postMessage({ type: 'result', r: tracker.detect(m.bitmap, m.ts) });
    } catch (err) {
      self.postMessage({ type: 'frame-error', message: String((err && err.message) || err) });
    } finally {
      if (m.bitmap && m.bitmap.close) m.bitmap.close();
    }
  }
};
