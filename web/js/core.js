/**
 * Echo — shared browser core
 *
 *   Echo.tracker   on-device hand/body tracking (MediaPipe Holistic, WASM)
 *   Echo.SignStream  camera → landmarks → /ws/translate → predictions
 *   Echo.speech    text-to-speech (queued) and speech-to-text
 *   + small UI helpers shared by every app page.
 *
 * Privacy: with on-device tracking, video frames never leave the browser —
 * only 189 numbers per frame (hand, upper-body and face key points) are sent.
 */
(() => {
  'use strict';

  const SETTINGS_KEY = 'echo_settings_v1';

  const DEFAULT_SETTINGS = {
    signLanguage: 'asl',
    targetLang: 'hi',
    targetLangs: ['hi', 'es', 'fr', 'de', 'ar', 'ja'],
    confidenceThreshold: 0.8,
    resolution: '640x480',
    showLandmarks: true,
    autoSpeak: false,
    hearingLang: '',
    speakSigns: true,
    // Read signs that flow into each other.  Off by default: on real webcam clips of everyday words
    // the one-sign-at-a-time reader got 4 of 5 right, the fluent reader 3 of 5.
    fluent: false,
    captionSize: 1,
    settingsVersion: 2,
  };

  const LANG_NAMES = {
    en: 'English', hi: 'Hindi', es: 'Spanish', fr: 'French', de: 'German',
    ar: 'Arabic', ja: 'Japanese', 'zh-CN': 'Chinese', ko: 'Korean',
    pt: 'Portuguese', ru: 'Russian', it: 'Italian',
  };

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];

  const MAX_IN_FLIGHT = 30;

  const SERVER_ERRORS = {
    server_busy: 'Echo is busy right now. Reconnecting shortly.',
    server_tracking_busy: 'This browser can’t track hands on your device. Try an up-to-date Chrome, Edge or Safari.',
    service_unavailable: 'Recognition is unavailable right now.',
    simulation_disabled: 'Simulation is turned off on this server.',
    invalid_settings: 'That setting isn’t supported.',
    collector_disabled: 'Contributing signs is turned off on this server.',
    invalid_label: 'Use letters, numbers, spaces or dashes.',
    consent_required: 'Tick the box to share your recording — this server only keeps shared recordings.',
    rate_limited: 'You’ve recorded a lot in the last hour. Take a break and try again later.',
    review_queue_full: 'The review queue is full right now. Please try again later.',
    too_many_sessions: 'Echo is already open in another tab. Close it to use Echo here.',
    too_many_connections: 'Reconnecting too often. Waiting a moment.',
    daily_limit: 'Echo has reached today’s limit for this free demo. Please come back tomorrow.',
  };
  // After these, wait before reconnecting (milliseconds).
  const HOLD_OFF = { too_many_sessions: 30000, too_many_connections: 30000, daily_limit: 600000 };

  // -----------------------------------------------------------------------
  // UI helpers
  // -----------------------------------------------------------------------
  function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4200);
  }

  function loadSettings() {
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {};
    } catch (_) {}
    const s = Object.assign({}, DEFAULT_SETTINGS, saved);
    // Version 2: fluent signing became opt-in; earlier visitors had it saved as on by default.
    if ((saved.settingsVersion || 1) < 2) {
      s.fluent = false;
      s.settingsVersion = 2;
    }
    if (!['asl', 'isl'].includes(s.signLanguage)) s.signLanguage = 'asl';
    if (!Array.isArray(s.targetLangs) || !s.targetLangs.length) s.targetLangs = DEFAULT_SETTINGS.targetLangs.slice();
    return s;
  }

  // ---- Teach Echo: the visitor's own signs, kept in this browser only ----------------------
  // Each taught sign is a few "fingerprints" (256 numbers from the sign model), never video or
  // hand positions.  They are sent to the visitor's own live session on every visit.
  const PERSONAL_KEY = 'echo_personal_v1';

  function loadPersonal() {
    try {
      const items = JSON.parse(localStorage.getItem(PERSONAL_KEY));
      return Array.isArray(items) ? items.filter((i) => i && i.label && Array.isArray(i.embeddings)) : [];
    } catch (_) {
      return [];
    }
  }

  let personalNames = null;
  function isPersonal(word) {
    if (!personalNames) personalNames = new Set(loadPersonal().filter((i) => !i.known).map((i) => i.label));
    return personalNames.has(word);
  }

  /**
   * The "Spell A–Z" switch: while it is on, Echo reads every raise of the hands as fingerspelling.
   * onChange(on) is called after a press (the page re-sends its settings).
   */
  function spellSwitch(button, onChange) {
    let on = false;
    const set = (v) => {
      on = v;
      button.setAttribute('aria-pressed', String(on));
      button.classList.toggle('on', on);
      // A button with an icon keeps it: only its label changes.
      (button.querySelector('.btn-label') || button).textContent = on ? 'Spelling… tap to stop' : 'Spell A–Z';
      const short = button.querySelector('.btn-short'); // phones' toolbar label
      if (short) short.textContent = on ? 'Done' : 'Spell';
    };
    button.addEventListener('click', () => {
      set(!on);
      if (onChange) onChange(on);
      showToast(on ? 'Spell mode: fingerspell, then lower your hands to finish the word.' : 'Back to signs.', 'info');
    });
    return { get on() { return on; }, set };
  }

  /** Letters spelled so far, for the big caption: "YUV" → "Y U V". */
  function spacedLetters(text) {
    return String(text || '').toUpperCase().replace(/\s+/g, '').split('').join(' ');
  }

  /** Words of a sentence, the first capitalised as given and the rest in lower case (names kept). */
  function sentenceWords(words) {
    return words.map((w, i) => (i === 0 || isPersonal(w) ? w : w.replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase())));
  }

  function savePersonal(items) {
    personalNames = null;
    try {
      localStorage.setItem(PERSONAL_KEY, JSON.stringify(items));
    } catch (_) {}
  }

  function rememberTaught(reply) {
    const items = loadPersonal();
    let item = items.find((i) => i.label === reply.label && i.language === reply.language);
    if (!item || item.model !== reply.model) {
      if (item) items.splice(items.indexOf(item), 1);
      item = { label: reply.label, language: reply.language, model: reply.model, embeddings: [] };
      if (reply.known) item.known = true; // a sign the model knows, in this person's version
      items.push(item);
    }
    item.embeddings.push(reply.embedding);
    item.embeddings = item.embeddings.slice(-6);
    savePersonal(items);
    return item;
  }

  function forgetTaught(label, language) {
    savePersonal(loadPersonal().filter((i) => !(i.label === label && i.language === language)));
  }

  function saveSettings(settings) {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    } catch (_) {}
  }

  /** "thank_you" → "Thank you", "i_love_you" → "I love you", "L" → "L" */
  function formatSign(sign) {
    if (!sign) return '';
    if (isPersonal(sign)) return String(sign); // taught by the visitor: keep it as they typed it
    const text = String(sign).replace(/_/g, ' ').trim();
    if (text.length <= 1 || /^ok$/i.test(text)) return text.toUpperCase();
    const lower = text.toLowerCase().replace(/\bi\b/g, 'I');
    return lower.charAt(0).toUpperCase() + lower.slice(1);
  }

  function wsUrl(path) {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${location.host}${path}`;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function getJSON(url, options) {
    const res = await fetch(url, Object.assign({ cache: 'no-store' }, options || {}));
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  }

  const healthPromise = getJSON('/api/health')
    .then((r) => {
      const h = r.data || {};
      if (h.collector_enabled === false) {
        document.querySelectorAll('[data-requires="collector"]').forEach((n) => n.classList.add('hidden'));
      }
      return h;
    })
    .catch(() => ({}));

  async function fetchVocabulary(lang) {
    try {
      const { ok, data } = await getJSON(`/api/signs?lang=${encodeURIComponent(lang)}`);
      return ok ? data.signs || [] : [];
    } catch (_) {
      return [];
    }
  }

  // Screen wake lock ------------------------------------------------------
  // A phone dims and locks after half a minute without a touch, even while
  // someone signs to it. Hold the screen on while the camera runs.
  const wake = (() => {
    let wanted = false;
    let lock = null;
    async function acquire() {
      if (!wanted || lock || !('wakeLock' in navigator) || document.visibilityState !== 'visible') return;
      try {
        lock = await navigator.wakeLock.request('screen');
        lock.addEventListener('release', () => {
          lock = null;
        });
      } catch (_) {
        lock = null;
      }
    }
    // The browser drops the lock when the page is hidden; take it again on return.
    document.addEventListener('visibilitychange', acquire);
    return (on) => {
      wanted = Boolean(on);
      if (wanted) acquire();
      else if (lock) {
        lock.release().catch(() => {});
        lock = null;
      }
    };
  })();

  /** True when the device has more than one camera (a phone's front and back). */
  async function hasSeveralCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === 'videoinput').length > 1;
    } catch (_) {
      return false;
    }
  }

  // Segmented control ----------------------------------------------------
  function segmented(root, initial, onChange) {
    const buttons = Array.from(root.querySelectorAll('button[data-value]'));
    const thumb = root.querySelector('.thumb');
    let value = initial;

    function layout() {
      const active = buttons.find((b) => b.dataset.value === value) || buttons[0];
      if (thumb && active) {
        thumb.style.width = `${active.offsetWidth}px`;
        thumb.style.transform = `translateX(${active.offsetLeft - 3}px)`;
      }
    }

    function set(v, notify) {
      value = v;
      buttons.forEach((b) => {
        const on = b.dataset.value === v;
        b.setAttribute('aria-checked', String(on));
        b.tabIndex = on ? 0 : -1;
      });
      layout();
      if (notify && onChange) onChange(v);
    }

    buttons.forEach((b, i) => {
      b.addEventListener('click', () => {
        if (b.dataset.value !== value) set(b.dataset.value, true);
      });
      b.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        e.preventDefault();
        const next = buttons[(i + (e.key === 'ArrowRight' ? 1 : buttons.length - 1)) % buttons.length];
        next.focus();
        set(next.dataset.value, true);
      });
    });

    window.addEventListener('resize', layout);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(layout);
    set(initial, false);
    return { get value() { return value; }, set: (v) => set(v, false) };
  }

  // Landmark overlay -------------------------------------------------------
  function drawLandmarks(canvas, video, landmarks) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.round(rect.width * dpr));
    const ch = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, cw, ch);
    if (!landmarks || !landmarks.length) return;

    // Match the video box (object-fit: contain or cover, and where object-position puts it).
    let dx = 0;
    let dy = 0;
    let dw = cw;
    let dh = ch;
    if (video && video.videoWidth && video.videoHeight) {
      const ar = video.videoWidth / video.videoHeight;
      const style = getComputedStyle(video);
      const cover = style.objectFit === 'cover';
      const at = (style.objectPosition || '').split(' ').map((v) => (/%$/.test(v) ? parseFloat(v) / 100 : 0.5));
      if ((ar > cw / ch) !== cover) {
        dh = cw / ar;
        dy = (ch - dh) * (at[1] ?? 0.5);
      } else {
        dw = ch * ar;
        dx = (cw - dw) * (at[0] ?? 0.5);
      }
    }
    // The front camera is shown mirrored, like a mirror; the back camera as it is.
    const mirrored = !video || video.dataset.facing !== 'environment';
    const X = (p) => dx + (mirrored ? 1 - p.x : p.x) * dw;
    const Y = (p) => dy + p.y * dh;
    const valid = (p) => p && !(p.x === 0 && p.y === 0);

    const drawHand = (pts) => {
      if (!pts || pts.length < 21 || !pts.some(valid)) return;
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'rgba(255, 91, 20, 0.95)';
      ctx.lineWidth = 3 * dpr;
      ctx.shadowColor = 'rgba(255, 91, 20, 0.6)';
      ctx.shadowBlur = 10 * dpr;
      for (const [i, j] of HAND_CONNECTIONS) {
        const a = pts[i];
        const b = pts[j];
        if (!valid(a) || !valid(b)) continue;
        ctx.beginPath();
        ctx.moveTo(X(a), Y(a));
        ctx.lineTo(X(b), Y(b));
        ctx.stroke();
      }
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#ffffff';
      for (const p of pts) {
        if (!valid(p)) continue;
        ctx.beginPath();
        ctx.arc(X(p), Y(p), 3.5 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    if (landmarks.length >= 42) {
      drawHand(landmarks.slice(0, 21));
      drawHand(landmarks.slice(21, 42));
    } else {
      drawHand(landmarks);
    }
  }

  function mountPlaceholderHand(id, pose) {
    const svg = document.getElementById(id);
    if (!svg || !window.EchoHand) return null;
    const h = window.EchoHand.createHand(svg, {
      cx: 150, cy: 262, scale: 340, stroke: 3, r: 4, glow: true, sway: 0.7,
      color: '#ff5b14', joint: '#f5f5f7',
    });
    h.setPose(pose, 1);
    return h;
  }

  // -----------------------------------------------------------------------
  // On-device tracking (MediaPipe Holistic in WebAssembly)
  // -----------------------------------------------------------------------
  const MP_BASE = '/static/vendor/mediapipe';
  const MP_VER = '1.2.3';
  // Must match the server's LandmarkExtractor (config.yaml → landmarks).
  const POSE_IDX = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16];
  const FACE_IDX = [1, 33, 61, 199, 263, 291, 4, 13, 14, 78];
  // Facial expression scores sent with each frame; the face is grammar in
  // sign language (questions, feelings).  Order must match the server's
  // echo/pipeline/expression.py FACE_CHANNELS.
  const FACE_CHANNELS = [
    'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight',
    'eyeWideLeft', 'eyeWideRight', 'eyeSquintLeft', 'eyeSquintRight',
    'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight',
    'jawOpen', 'mouthPucker', 'cheekPuff', 'noseSneerLeft', 'noseSneerRight',
  ];
  let trackerPromise = null;
  let cpuTrackerPromise = null;
  // Bump when tracker-build.js or track-worker.js change (browsers cache them).
  const TRACKER_V = '5';
  let builderPromise = null;
  // ?hands=cpu|gpu on a camera page picks the hand tracker's processor (to compare on one phone).
  const HAND_DELEGATE = (() => {
    try {
      const v = (new URLSearchParams(location.search).get('hands') || '').toUpperCase();
      return v === 'CPU' || v === 'GPU' ? v : undefined;
    } catch (_) { return undefined; }
  })();
  // ?track=split|holistic picks the tracking pipeline (default: split on phones and tablets,
  // Holistic on computers; see tracker-build.js).  Must match EchoTrackPipeline there.
  const TRACK_PIPELINE = (() => {
    let want = '';
    try { want = (new URLSearchParams(location.search).get('track') || '').toLowerCase(); } catch (_) {}
    if (want === 'split' || want === 'holistic') return want;
    return /Android|iPhone|iPad|iPod|Mobi/i.test(navigator.userAgent || '') ? 'split' : 'holistic';
  })();
  // gz: the static build keeps gzip-compressed copies of the tracking files (asset-cache.js).
  const trackerCfg = (forceCPU) => ({
    MP_BASE, MP_VER, forceCPU, handDelegate: HAND_DELEGATE, pipeline: TRACK_PIPELINE, POSE_IDX, FACE_IDX, FACE_CHANNELS,
    gz: !!window.ECHO_STATIC,
  });

  const scriptPromises = {};
  function loadScript(src) {
    if (!scriptPromises[src]) {
      scriptPromises[src] = new Promise((resolve, reject) => {
        const tag = document.createElement('script');
        tag.src = src;
        tag.onload = () => resolve();
        tag.onerror = () => {
          delete scriptPromises[src];
          reject(new Error('Couldn’t load hand tracking.'));
        };
        document.head.appendChild(tag);
      });
    }
    return scriptPromises[src];
  }
  const loadAssetCache = () => (self.EchoAssets ? Promise.resolve() : loadScript(`/static/js/asset-cache.js?v=${TRACKER_V}`));

  function loadTrackerBuilder() {
    if (self.EchoBuildTracker) return Promise.resolve();
    if (!builderPromise) {
      builderPromise = loadAssetCache()
        .then(() => loadScript(`/static/js/tracker-build.js?v=${TRACKER_V}`))
        .catch((err) => { builderPromise = null; throw err; });
    }
    return builderPromise;
  }

  // Tracking in a background thread (track-worker.js), so a slow phone's tracking never blocks
  // scrolling or taps.  One frame at a time: detectAsync(video) resolves with the result.
  let workerPromise = null;
  let cpuWorkerPromise = null;
  // ?par=0 keeps a phone's split tracking in one thread; ?gpu=0 tracks on the main processor only
  // (to compare on one phone).
  const PARALLEL = (() => {
    try { return new URLSearchParams(location.search).get('par') !== '0'; } catch (_) { return true; }
  })();
  const FORCE_CPU = (() => {
    try { return new URLSearchParams(location.search).get('gpu') === '0'; } catch (_) { return false; }
  })();

  /** Start one tracking thread → { info, run(frameMsg, transfer) → Promise<result>, terminate() }. */
  function startTrackWorker(cfg) {
    return new Promise((resolve, reject) => {
      let worker;
      try {
        worker = new Worker(`/static/js/track-worker.js?v=${TRACKER_V}`);
      } catch (err) {
        reject(err);
        return;
      }
      let pending = null; // { id, resolve, reject }
      let nextId = 0;
      let ready = false;
      const fail = (message) => {
        if (pending) {
          const p = pending;
          pending = null;
          p.reject(new Error(message));
        }
      };
      // The models are ~25 MB: allow a slow phone connection time to fetch them.
      const timer = setTimeout(() => {
        worker.terminate();
        reject(new Error('background tracking took too long to start'));
      }, 120000);
      worker.onmessage = (e) => {
        const m = e.data || {};
        if (m.type === 'ready') {
          ready = true;
          clearTimeout(timer);
          resolve({
            info: m,
            run(msg, transfer) {
              return new Promise((res, rej) => {
                fail('superseded');
                nextId += 1;
                const mine = { id: nextId, resolve: res, reject: rej };
                pending = mine;
                worker.postMessage({ ...msg, id: mine.id }, transfer || []);
                // Never wait forever on one frame (a stuck worker would stop tracking for good).
                setTimeout(() => {
                  if (pending === mine) fail('tracking frame timed out');
                }, 4000);
              });
            },
            terminate() {
              fail('stopped');
              worker.terminate();
            },
          });
        } else if (m.type === 'error') {
          clearTimeout(timer);
          worker.terminate();
          reject(new Error(m.message));
        } else if (m.type === 'result') {
          // A late answer to a frame that already timed out is dropped, not given to the next one.
          if (pending && (m.id === undefined || m.id === pending.id)) {
            const p = pending;
            pending = null;
            p.resolve(m.r);
          }
        } else if (m.type === 'frame-error') {
          if (pending && (m.id === undefined || m.id === pending.id)) fail(m.message);
        }
      };
      worker.onerror = (e) => {
        if (e && e.preventDefault) e.preventDefault();
        const message = (e && e.message) || 'background tracking failed';
        fail(message);
        if (!ready) {
          clearTimeout(timer);
          worker.terminate();
          reject(new Error(message));
        }
      };
      worker.postMessage({ type: 'init', cfg });
    });
  }

  function loadWorkerTracker(forceCPU = false) {
    if (forceCPU && cpuWorkerPromise) return cpuWorkerPromise;
    if (!forceCPU && workerPromise) return workerPromise;
    const forget = () => {
      if (forceCPU) cpuWorkerPromise = null;
      else workerPromise = null;
    };
    const promise = (async () => {
      if (typeof Worker !== 'function' || typeof createImageBitmap !== 'function' || typeof OffscreenCanvas !== 'function') {
        throw new Error('background tracking unavailable');
      }
      const cfg = trackerCfg(forceCPU);
      if (TRACK_PIPELINE === 'split' && PARALLEL) {
        // Hands in one thread, body and face in another, side by side: the hands, which the
        // reader needs most, are tracked as often as the hand tracker alone allows.
        const [h, b] = await Promise.allSettled([
          startTrackWorker({ ...cfg, role: 'hands' }),
          startTrackWorker({ ...cfg, role: 'body' }),
        ]);
        if (h.status === 'fulfilled' && b.status === 'fulfilled') return pairedTracker(h.value, b.value, cfg, forget);
        if (h.status === 'fulfilled') h.value.terminate();
        if (b.status === 'fulfilled') b.value.terminate();
        console.warn('Two tracking threads didn’t start; using one.', (h.reason || b.reason || {}).message);
      }
      const w = await startTrackWorker(cfg);
      return {
        delegate: w.info.delegate,
        pipeline: w.info.pipeline,
        handTracker: w.info.handTracker,
        handDelegate: w.info.handDelegate,
        inWorker: true,
        async detectAsync(video) {
          const ts = performance.now();
          const bitmap = await createImageBitmap(video);
          return w.run({ type: 'frame', bitmap, ts }, [bitmap]);
        },
        terminate() {
          w.terminate();
          forget();
        },
      };
    })();
    promise.catch(forget);
    if (forceCPU) cpuWorkerPromise = promise;
    else workerPromise = promise;
    return promise;
  }

  /** Split tracking on two threads: every frame goes to the hands thread with the body thread's
   *  latest answer; the body thread takes a new frame whenever it is free. */
  function pairedTracker(handsW, bodyW, cfg, forget) {
    let latest = null;
    let busy = false;
    let errors = 0;
    let off = false;
    let cpuTried = cfg.forceCPU;
    const bodyFailed = () => {
      errors += 1;
      if (errors <= 8) return;
      // The body thread keeps failing: its graphics chip, most likely.  Once on the main
      // processor; after that, hands only (a reader can still go by the hands).
      errors = 0;
      bodyW.terminate();
      latest = null;
      if (cpuTried) {
        off = true;
        console.warn('Body and face tracking stopped; tracking hands only.');
        return;
      }
      cpuTried = true;
      busy = true;
      startTrackWorker({ ...cfg, forceCPU: true, role: 'body' }).then(
        (w) => { bodyW = w; busy = false; },
        () => { off = true; busy = false; },
      );
    };
    return {
      delegate: bodyW.info.delegate,
      pipeline: 'split',
      parallel: true,
      handTracker: true,
      handDelegate: handsW.info.handDelegate,
      inWorker: true,
      async detectAsync(video) {
        const ts = performance.now();
        if (!busy && !off) {
          busy = true;
          const w = bodyW;
          createImageBitmap(video)
            .then((bitmap) => w.run({ type: 'frame', bitmap, ts }, [bitmap]))
            .then((b) => {
              if (w !== bodyW) return;
              busy = false;
              errors = 0;
              b.at = ts;
              latest = b;
            }, () => {
              if (w !== bodyW) return;
              busy = false;
              bodyFailed();
            });
        }
        const bitmap = await createImageBitmap(video);
        // A body answer more than a second old (a stalled thread) is no answer.
        const body = latest && ts - latest.at < 1000 ? latest : null;
        return handsW.run({ type: 'frame', bitmap, ts, body }, [bitmap]);
      },
      terminate() {
        handsW.terminate();
        bodyW.terminate();
        forget();
      },
    };
  }

  /** Background tracking where the browser supports it, otherwise on the page. */
  async function loadBestTracker(forceCPU = false) {
    let onPage = false;
    try {
      onPage = localStorage.getItem('echo_tracking') === 'page'; // escape hatch / comparison
    } catch (_) {}
    if (onPage) return loadTracker(forceCPU);
    try {
      return await loadWorkerTracker(forceCPU);
    } catch (err) {
      console.warn('Tracking on the page instead of in the background:', err && err.message);
      return loadTracker(forceCPU);
    }
  }
  let prefetched = false;

  // Start downloading the tracking models (about 25 MB) as soon as a camera page opens, so they are
  // usually on the device by the time the person presses Start.  The big files go into Echo's own
  // cache (asset-cache.js), which the tracking threads read from; they stay there between visits.
  function prefetchTracker() {
    if (prefetched || trackerPromise || typeof fetch !== 'function') return;
    prefetched = true;
    const models = TRACK_PIPELINE === 'split'
      ? ['hand_landmarker.task', 'pose_landmarker_lite.task', 'face_landmarker.task']
      : ['holistic_landmarker.task', 'hand_landmarker.task'];
    const big = ['vision_wasm_internal.wasm', ...models];
    const small = ['vision_wasm_internal.js', 'vision_bundle.mjs'];
    const gz = !!window.ECHO_STATIC;
    const go = () => {
      small.forEach((f) => {
        fetch(`${MP_BASE}/${f}?v=${MP_VER}`, { priority: 'low' }).then((r) => r.arrayBuffer()).catch(() => {});
      });
      loadAssetCache().then(() => {
        big.forEach((f) => self.EchoAssets.warm(`${MP_BASE}/${f}?v=${MP_VER}`, { gz, label: f }));
      }).catch(() => {});
    };
    if (window.requestIdleCallback) window.requestIdleCallback(go, { timeout: 1500 });
    else setTimeout(go, 500);
  }

  // forceCPU: some phones' graphics chips start the tracker and then fail on every frame; the
  // phone's main processor is slower but works.
  function loadTracker(forceCPU = false) {
    if (forceCPU && cpuTrackerPromise) return cpuTrackerPromise;
    if (!forceCPU && trackerPromise) return trackerPromise;
    const promise = (async () => {
      await loadTrackerBuilder();
      return self.EchoBuildTracker(trackerCfg(forceCPU));
    })();
    // A failed start may succeed later (e.g. after a reload of the models): don't keep the failure.
    promise.catch(() => {
      if (forceCPU) cpuTrackerPromise = null;
      else trackerPromise = null;
    });
    if (forceCPU) cpuTrackerPromise = promise;
    else trackerPromise = promise;
    return promise;
  }

  /** " (body 12 · face 8 · hands 60 ms)": where a tracked frame's time went, for tooltips. */
  function stagesText(stages) {
    if (!stages) return '';
    const names = { holistic: 'body, face and hands', pose: 'body', face: 'face', hands: 'hands' };
    const parts = Object.keys(names).filter((k) => typeof stages[k] === 'number').map((k) => `${names[k]} ${stages[k]}`);
    return parts.length ? ` (${parts.join(' · ')} ms)` : '';
  }

  /** Words for the tracking badge: which mode, and on phones which chip does the work. */
  function trackingLabel(mode, delegate) {
    const text = {
      loading: 'Loading hand tracking…',
      device: delegate ? `On-device tracking · ${delegate}` : 'On-device tracking',
      server: 'Server tracking',
      failed: 'Hand tracking unavailable',
    }[mode] || '';
    const title = mode === 'device'
      ? 'Your video stays on this device. Only hand positions are sent.'
      : mode === 'server'
        ? 'This browser can’t track hands itself, so camera frames are sent to the Echo server.'
        : mode === 'failed' ? 'This device couldn’t run hand tracking. Try an up-to-date Chrome, Edge or Safari.' : '';
    return { text, title };
  }

  let serverTrackingKnown = null;
  /** Does this server track hands from camera images? (Public servers don't: video stays on the device.) */
  async function serverTrackingAvailable() {
    if (serverTrackingKnown === null) {
      try {
        const cfg = await (await fetch('/api/config')).json();
        serverTrackingKnown = cfg.server_tracking !== false;
      } catch (_) {
        serverTrackingKnown = true;
      }
    }
    return serverTrackingKnown;
  }

  // -----------------------------------------------------------------------
  // SignStream: camera → (tracking) → /ws/translate → predictions
  // -----------------------------------------------------------------------
  /**
   * @param {object} o
   *   video, canvas            elements
   *   settingsMessage()        → { sign_language, target_languages, confidence_threshold }
   *   onPrediction(payload)    every reply from the server
   *   onConnection(state)      'connecting' | 'connected' | 'disconnected'
   *   onMode(mode)             'loading' | 'device' | 'server'
   *   showLandmarks()          → bool
   */
  function createSignStream(o) {
    prefetchTracker();
    const video = o.video;
    const capture = document.createElement('canvas');
    const captureCtx = capture.getContext('2d');
    let ws = null;
    let reconnectTimer = null;
    let reconnectDelay = 1000;
    let holdOff = 0;
    let active = false;
    let mode = 'none';
    let tracker = null;
    let inFlight = 0;
    let lastDetect = 0;
    let lowAvg = 0;
    let lowWarn = false;
    let lastSend = 0;
    let lastHands = false;
    let trackErrors = 0;
    let seq = 0;
    let watchdog = null;
    let loopToken = 0;
    let sentAspect = 0;

    // Camera height / width: the server needs it to see true hand proportions.
    function aspectField(msg) {
      if (video.videoWidth && video.videoHeight) {
        const a = Math.round((video.videoHeight / video.videoWidth) * 1000) / 1000;
        if (a !== sentAspect) {
          msg.video_aspect = a;
          sentAspect = a;
        }
      }
      return msg;
    }

    const setMode = (m) => {
      mode = m;
      // "GPU · hands CPU" when the hand tracker runs on another processor than the rest.
      const chip = tracker && tracker.handDelegate && tracker.handDelegate !== tracker.delegate
        ? `${tracker.delegate} · hands ${tracker.handDelegate}` : tracker ? tracker.delegate : '';
      if (o.onMode) o.onMode(m, chip);
    };

    // On-device tracking failed for good: use the server if it tracks hands, otherwise say so.
    let cpuTried = false;
    async function giveUpOnDevice(err) {
      console.warn('On-device tracking failed.', err);
      tracker = null;
      if (await serverTrackingAvailable()) {
        setMode('server');
        return;
      }
      setMode('failed');
      const why = err && err.message ? ` (${String(err.message).slice(0, 80)})` : '';
      showToast(`Hand tracking couldn’t run on this device${why}. Try the latest Chrome, or another phone or computer.`, 'error');
    }

    function open() {
      return ws && ws.readyState === WebSocket.OPEN;
    }

    function connect() {
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
      if (o.onConnection) o.onConnection('connecting');
      ws = new WebSocket(wsUrl('/ws/translate'));
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        if (o.onConnection) o.onConnection('connected');
        inFlight = 0;
        reconnectDelay = 1000;
        sentAspect = 0;
        sendSettings();
        sendPersonal();
      };
      ws.onmessage = (evt) => {
        let payload = null;
        try {
          payload = JSON.parse(evt.data);
        } catch (_) {}
        if (!payload || payload.status === 'settings_updated') return;
        if (payload.type === 'sentence_final') {
          // Unsolicited: a finished sentence, translated (and maybe AI-rewritten).
          if (o.onSentenceFinal) o.onSentenceFinal(payload);
          return;
        }
        if (payload.type === 'teach' || payload.type === 'personal') {
          if (payload.type === 'teach' && teachWaiter) {
            const w = teachWaiter;
            teachWaiter = null;
            clearTimeout(w.timer);
            w.resolve(payload);
          }
          return;
        }
        if (payload.teaching) {
          // A frame recorded for Teach Echo: nothing to show but whether hands were seen.
          inFlight = Math.max(0, inFlight - 1);
          if (teachFrameCb) teachFrameCb(payload);
          return;
        }
        inFlight = Math.max(0, inFlight - 1);
        if (payload.error) {
          if (payload.error === 'server_busy') reconnectDelay = Math.max(reconnectDelay, 5000);
          if (HOLD_OFF[payload.error]) holdOff = HOLD_OFF[payload.error];
          const msg = SERVER_ERRORS[payload.error];
          if (msg && payload.error !== 'invalid_landmarks') showToast(msg, 'error');
          return;
        }
        if (mode === 'server' || payload.simulated) {
          drawIfEnabled(payload.simulated && window.EchoHand
            ? window.EchoHand.landmarksFor(window.EchoHand.POSES[payload.sign] ? payload.sign : 'hello')
            : payload.landmarks || []);
        }
        if (o.onPrediction) o.onPrediction(payload);
      };
      ws.onclose = () => {
        inFlight = 0;
        if (teachWaiter) {
          clearTimeout(teachWaiter.timer);
          teachWaiter.reject(new Error('Lost the connection to Echo. Try again.'));
          teachWaiter = null;
        }
        if (o.onConnection) o.onConnection('disconnected');
        clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(connect, Math.max(reconnectDelay, holdOff));
        holdOff = 0;
        reconnectDelay = Math.min(reconnectDelay * 2, 30000);
      };
      ws.onerror = () => {};
    }

    function sendPersonal() {
      const items = loadPersonal();
      // One message per sign keeps each message small.
      if (open()) items.forEach((i) => ws.send(JSON.stringify({ personal: [i] })));
    }

    let teachWaiter = null;
    let teachFrameCb = null;
    function teachCommand(command, timeoutMs = 8000) {
      return new Promise((resolve, reject) => {
        if (!open()) {
          reject(new Error('Not connected to Echo yet. Try again in a moment.'));
          return;
        }
        if (teachWaiter) teachWaiter.reject(new Error('cancelled'));
        const timer = setTimeout(() => {
          teachWaiter = null;
          reject(new Error('Echo didn’t answer. Try again.'));
        }, timeoutMs);
        teachWaiter = { resolve, reject, timer };
        ws.send(JSON.stringify({ teach: command }));
      });
    }

    function sendSettings() {
      if (!open() || !o.settingsMessage) return;
      ws.send(JSON.stringify(aspectField(o.settingsMessage())));
    }

    function drawIfEnabled(points) {
      const show = o.showLandmarks ? o.showLandmarks() : true;
      drawLandmarks(o.canvas, video, show ? points : []);
    }

    function armWatchdog() {
      clearTimeout(watchdog);
      watchdog = setTimeout(() => {
        inFlight = 0;
      }, 3000);
    }

    let detecting = false;
    let lastTrackedAt = 0;
    function stepDevice() {
      const now = performance.now();
      if (now - lastDetect < 30) return; // ≤ ~30 tracked frames per second
      if (tracker.detectAsync) {
        // Background tracking: one frame at a time; the page stays free meanwhile.
        if (detecting) return;
        detecting = true;
        lastDetect = now;
        const t = tracker;
        t.detectAsync(video).then(
          (r) => {
            detecting = false;
            if (tracker !== t || !active) return;
            trackErrors = 0;
            handleTracked(r, performance.now());
          },
          (err) => {
            detecting = false;
            if (tracker === t) trackFailed(err);
          }
        );
        return;
      }
      lastDetect = now;
      let r;
      try {
        r = tracker.detect(video);
        trackErrors = 0;
      } catch (err) {
        trackFailed(err);
        return;
      }
      handleTracked(r, now);
    }

    function trackFailed(err) {
      trackErrors += 1;
      if (trackErrors <= 8) return;
      trackErrors = 0;
      const failed = tracker;
      tracker = null;
      if (failed && failed.terminate) failed.terminate();
      if (failed && failed.delegate === 'GPU' && !cpuTried) {
        // The graphics chip fails on this phone: start again on the main processor.
        cpuTried = true;
        console.warn('On-device tracking failed on the GPU; retrying on the CPU.', err);
        setMode('loading');
        loadBestTracker(true).then((t) => { tracker = t; setMode('device'); }).catch(giveUpOnDevice);
      } else if (failed && failed.inWorker) {
        // Background tracking broke: track on the page instead.
        console.warn('Background tracking failed; tracking on the page.', err);
        setMode('loading');
        loadTracker(cpuTried).then((t) => { tracker = t; setMode('device'); }).catch(giveUpOnDevice);
      } else {
        giveUpOnDevice(err);
      }
    }

    // Tracking speed (frames tracked a second, time per frame), averaged over about a second.
    const speed = { fps: 0, ms: 0, shown: 0 };
    function handleTracked(r, now) {
      if (lastTrackedAt && now > lastTrackedAt) speed.fps += (1000 / (now - lastTrackedAt) - speed.fps) * 0.15;
      if (typeof r.ms === 'number') speed.ms += (r.ms - speed.ms) * 0.15;
      if (o.onSpeed && now - speed.shown > 1000) {
        speed.shown = now;
        o.onSpeed({ fps: speed.fps, ms: speed.ms, stages: r.stages || null });
      }
      lastTrackedAt = now;
      drawIfEnabled(r.points);
      // Smoothed over about a second, so the warning doesn't flicker.
      lowAvg += ((r.low ? 1 : 0) - lowAvg) * 0.06;
      if (lowAvg > 0.5) lowWarn = true;
      else if (lowAvg < 0.2) lowWarn = false;
      if (o.onHands) o.onHands(r.hands, lowWarn);
      if (o.onTracked) o.onTracked(r);
      // With no hands in view, a few frames per second are enough to reset.
      const due = r.hands || lastHands || now - lastSend > 250;
      lastHands = r.hands;
      // Up to a second of frames on the way: the reader needs every frame, and a server across
      // the world answers 300+ ms later (4 in flight let only ~12 of 30 frames a second through).
      if (due && open() && inFlight < MAX_IN_FLIGHT) {
        const msg = { landmarks: r.vector, seq: (seq += 1) };
        if (r.face) msg.face = r.face;
        ws.send(JSON.stringify(aspectField(msg)));
        inFlight += 1;
        lastSend = now;
        armWatchdog();
      }
    }

    function stepServer() {
      if (!open() || inFlight > 0) return;
      const aspectMsg = aspectField({});
      if (aspectMsg.video_aspect) ws.send(JSON.stringify(aspectMsg));
      capture.width = 320;
      capture.height = 240;
      captureCtx.drawImage(video, 0, 0, 320, 240);
      inFlight = 1;
      armWatchdog();
      capture.toBlob((blob) => {
        if (!blob || !open()) {
          inFlight = 0;
          return;
        }
        ws.send(blob);
      }, 'image/jpeg', 0.7);
    }

    function loop() {
      const token = (loopToken += 1);
      const next = () => {
        if (!active || token !== loopToken) return;
        if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick);
        else requestAnimationFrame(tick);
      };
      const tick = () => {
        if (!active || token !== loopToken) return;
        if (video.videoWidth && video.readyState >= 2) {
          if (mode === 'device' && tracker) stepDevice();
          else if (mode === 'server') stepServer();
        }
        next();
      };
      next();
    }

    async function ensureTracker() {
      if (tracker || mode === 'server' || mode === 'failed') return;
      setMode('loading');
      try {
        tracker = await loadBestTracker(FORCE_CPU);
        console.info(`Echo tracking: ${tracker.inWorker ? 'background' : 'page'}, ${tracker.delegate}, hand tracker ${tracker.handTracker ? `on (${tracker.handDelegate || '?'})` : 'off'}`);
        setMode('device');
      } catch (err) {
        await giveUpOnDevice(err);
      }
    }

    return {
      connect,
      sendSettings,
      teachStart(label, onFrame) {
        teachFrameCb = onFrame || null;
        return teachCommand({ action: 'start', label });
      },
      teachStop() {
        teachFrameCb = null;
        return teachCommand({ action: 'stop' }, 15000);
      },
      /** "That last sign was <label>" (it was read as <wrong>, or missed). */
      correct(label, wrong) {
        return teachCommand({ action: 'correct', label, wrong: wrong || '' });
      },
      teachCancel() {
        teachFrameCb = null;
        return open() ? teachCommand({ action: 'cancel' }).catch(() => {}) : Promise.resolve();
      },
      forget(label, language) {
        forgetTaught(label, language);
        if (open()) teachCommand({ action: 'forget', label }).catch(() => {});
      },
      get mode() { return mode; },
      /** When the last camera frame was tracked (performance.now()), 0 if none yet. */
      get lastTracked() { return lastTrackedAt; },
      get tracker() { return tracker; },
      async start() {
        active = true;
        connect();
        loop();
        await ensureTracker();
      },
      stop() {
        active = false;
        loopToken += 1;
        clearTimeout(watchdog);
        inFlight = 0;
        drawLandmarks(o.canvas, video, []);
      },
      simulate() {
        connect();
        const send = () => {
          if (open()) ws.send(JSON.stringify({ simulate: true }));
          else setTimeout(send, 200);
        };
        send();
      },
      reset() {
        if (open()) ws.send(JSON.stringify({ reset: true }));
      },
    };
  }

  // -----------------------------------------------------------------------
  // Speech out (queued) and speech in
  // -----------------------------------------------------------------------
  let voices = [];
  function refreshVoices() {
    try {
      voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
    } catch (_) {
      voices = [];
    }
  }
  if ('speechSynthesis' in window) {
    refreshVoices();
    window.speechSynthesis.addEventListener('voiceschanged', refreshVoices);
  }

  function voiceFor(lang) {
    if (!voices.length) refreshVoices();
    const want = String(lang || 'en').toLowerCase();
    const base = want.split('-')[0];
    return (
      voices.find((v) => v.lang.toLowerCase() === want) ||
      voices.find((v) => v.lang.toLowerCase().replace('_', '-').startsWith(`${base}-`)) ||
      voices.find((v) => v.lang.toLowerCase() === base) ||
      null
    );
  }

  let speaking = 0;
  const speechListeners = new Set();
  const notifySpeaking = () => speechListeners.forEach((fn) => fn(speaking > 0));
  let currentAudio = null;

  /**
   * Say *text* in *lang*.  Uses a local voice when one exists for the
   * language, otherwise the server's TTS.  Returns when finished.
   * options.interrupt: stop anything already playing.
   */
  function speak(text, lang = 'en', options = {}) {
    text = String(text || '').trim();
    if (!text) return Promise.resolve();
    const voice = 'speechSynthesis' in window ? voiceFor(lang) : null;
    speaking += 1;
    notifySpeaking();
    const finish = () => {
      speaking = Math.max(0, speaking - 1);
      notifySpeaking();
    };

    if (voice) {
      return new Promise((resolve) => {
        if (options.interrupt) window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.voice = voice;
        u.lang = voice.lang;
        u.rate = 1.0;
        const done = () => {
          finish();
          resolve();
        };
        u.onend = done;
        u.onerror = done;
        window.speechSynthesis.speak(u);
      });
    }

    return (async () => {
      try {
        const res = await fetch('/api/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: text.slice(0, 500), lang: String(lang).split('-')[0] === 'zh' ? 'zh-CN' : String(lang).split('-')[0] }),
        });
        if (res.ok && (res.headers.get('content-type') || '').includes('audio')) {
          const url = URL.createObjectURL(await res.blob());
          if (options.interrupt && currentAudio) currentAudio.pause();
          await new Promise((resolve) => {
            const audio = new Audio(url);
            currentAudio = audio;
            audio.onended = resolve;
            audio.onerror = resolve;
            audio.onpause = resolve;
            audio.play().catch(resolve);
          });
          URL.revokeObjectURL(url);
        } else {
          showToast('Speech isn’t available for that language here.', 'error');
        }
      } catch (_) {
        showToast('Speech isn’t available right now.', 'error');
      } finally {
        finish();
      }
    })();
  }

  /** Continuous speech recognition (Chrome, Edge, Safari). */
  function createListener(o) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return null;
    let rec = null;
    let wanted = false;
    let paused = false;
    let lang = o.lang || 'en-US';
    let restartTimer = null;

    function begin() {
      if (rec) return;
      rec = new SR();
      rec.lang = lang;
      rec.continuous = true;
      rec.interimResults = true;
      rec.maxAlternatives = 1;
      rec.onstart = () => o.onState && o.onState('listening');
      rec.onresult = (e) => {
        if (paused) return;
        let interim = '';
        for (let i = e.resultIndex; i < e.results.length; i += 1) {
          const r = e.results[i];
          const t = r[0].transcript;
          if (r.isFinal) {
            if (t.trim() && o.onFinal) o.onFinal(t.trim());
          } else {
            interim += t;
          }
        }
        if (o.onInterim) o.onInterim(interim.trim());
      };
      rec.onerror = (e) => {
        if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
          wanted = false;
          if (o.onState) o.onState('denied');
        } else if (e.error === 'network') {
          if (o.onState) o.onState('network');
        }
      };
      rec.onend = () => {
        rec = null;
        if (o.onInterim) o.onInterim('');
        if (wanted && !paused) {
          clearTimeout(restartTimer);
          restartTimer = setTimeout(begin, 250); // Chrome stops after silence
        } else if (!wanted && o.onState) {
          o.onState('off');
        }
      };
      try {
        rec.start();
      } catch (_) {
        rec = null;
      }
    }

    return {
      start() {
        wanted = true;
        paused = false;
        begin();
      },
      stop() {
        wanted = false;
        clearTimeout(restartTimer);
        if (rec) rec.stop();
        else if (o.onState) o.onState('off');
      },
      /** Ignore the microphone while Echo itself is talking. */
      pause() {
        if (paused) return;
        paused = true;
        if (rec) rec.abort();
      },
      resume() {
        if (!paused) return;
        paused = false;
        if (wanted) begin();
      },
      setLang(next) {
        lang = next;
        if (rec) {
          rec.onend = null;
          rec.abort();
          rec = null;
          if (wanted && !paused) begin();
        }
      },
      get active() { return wanted; },
    };
  }

  window.Echo = {
    LANG_NAMES,
    SERVER_ERRORS,
    showToast,
    loadSettings,
    saveSettings,
    formatSign,
    wsUrl,
    el,
    getJSON,
    healthPromise,
    fetchVocabulary,
    segmented,
    keepAwake: wake,
    hasSeveralCameras,
    drawLandmarks,
    mountPlaceholderHand,
    loadTracker,
    prefetchTracker,
    trackingLabel,
    stagesText,
    loadPersonal,
    rememberTaught,
    isPersonal,
    sentenceWords,
    spellSwitch,
    spacedLetters,
    createSignStream,
    speech: {
      speak,
      createListener,
      onSpeakingChange(fn) {
        speechListeners.add(fn);
        return () => speechListeners.delete(fn);
      },
      get supportedListening() {
        return !!(window.SpeechRecognition || window.webkitSpeechRecognition);
      },
    },
  };
})();
