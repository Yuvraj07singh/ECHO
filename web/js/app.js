/**
 * Echo — Translate, Contribute and Status pages.
 * Shared plumbing (tracking, sockets, speech) lives in core.js.
 */
(() => {
  'use strict';

  const E = window.Echo;
  const { el, formatSign, showToast, getJSON } = E;
  const PAGE = document.body.dataset.page || '';

  function setConn(dot, text, state) {
    dot.className = `dot ${state}`;
    text.textContent = state === 'connected' ? 'Connected' : state === 'connecting' ? 'Connecting' : 'Offline';
  }

  function setTrackingChip(node, mode, delegate) {
    if (!node) return;
    const { text, title } = E.trackingLabel(mode, delegate);
    node.textContent = text;
    node.title = title;
    node.classList.toggle('hidden', !text);
    node.classList.toggle('warn', mode === 'failed');
    node.classList.toggle('loading', mode === 'loading'); // phones show only these two states
  }

  // =======================================================================
  // TRANSLATE
  // =======================================================================
  function initTranslator() {
    const settings = E.loadSettings();
    const $ = (id) => document.getElementById(id);
    const video = $('webcam-video');
    const canvas = $('landmark-canvas');

    const wsDot = $('ws-status-dot');
    const wsText = $('ws-status-text');
    const modeBadge = $('mode-badge');
    const trackBadge = $('tracking-badge');
    const fpsBadge = $('fps-badge');
    const camStatus = $('cam-status-badge');
    const placeholder = $('camera-placeholder');
    const toggleCamBtn = $('toggle-camera-btn');
    const camBtnLabel = $('camera-btn-label');
    const demoSimBtn = $('demo-simulate-btn');
    const liveCaption = $('live-caption');
    const liveCaptionSign = $('live-caption-sign');
    const liveCaptionTrans = $('live-caption-trans');
    const targetLangSelect = $('target-lang-select');
    const autoSpeakToggle = $('auto-speak-toggle');
    const predEl = $('prediction-sign');
    const confPctEl = $('confidence-pct');
    const confBarEl = $('confidence-bar');
    const confMeter = $('confidence-meter');
    const landmarkBadge = $('landmark-badge');
    const topkChips = $('topk-chips');
    const primaryTransEl = $('primary-translation');
    const primaryLangName = $('primary-lang-name');
    const allTransEl = $('all-translations');
    const sentenceEl = $('sentence-text');
    const historyList = $('history-list');
    const langTag = $('lang-tag');
    const vocabChips = $('vocab-chips');

    let stream = null;
    // Camera check: framing, light and speed, the first time the camera starts.
    const coachBtn = $('coach-btn');
    const coach = window.EchoCoach.create({ stage: document.querySelector('.stage'), video });
    let sentenceWords = [];
    let historyItems = [];
    let lastTranslations = {};
    let lastSign = '';
    let idleTimer = null;
    let latestTracked = null;
    let handsLow = false;
    let deviceSpeed = false; // the fps badge shows on-device tracking speed

    // Languages the server should translate into: primary first, then extras.
    function requestedTargets() {
      const list = [];
      if (settings.targetLang !== 'en') list.push(settings.targetLang);
      for (const l of settings.targetLangs) if (!list.includes(l) && l !== 'en') list.push(l);
      return list.length ? list : ['hi'];
    }

    const signStream = E.createSignStream({
      video,
      canvas,
      settingsMessage: () => ({
        sign_language: settings.signLanguage,
        target_languages: requestedTargets(),
        confidence_threshold: settings.confidenceThreshold,
        fluent: settings.fluent === true,
        spell: spell ? spell.on : false,
      }),
      showLandmarks: () => settings.showLandmarks,
      onConnection: (state) => setConn(wsDot, wsText, state),
      onMode: (mode, delegate) => setTrackingChip(trackBadge, mode, delegate),
      onTracked: (r) => {
        latestTracked = r;
        if (coach) coach.feed(r);
      },
      // What the tracker sees right now (server replies arrive later and only for some frames).
      onHands: (has, low) => {
        handsLow = low;
        landmarkBadge.textContent = low ? 'Hands too low: move back a little' : has ? 'Hands tracked' : 'No hands';
        landmarkBadge.className = low ? 'chip warn' : has ? 'chip ok' : 'chip';
      },
      onPrediction: handlePrediction,
      // Tracked on this device: show how fast (the server's count only sees frames it was sent).
      onSpeed: (sp) => {
        deviceSpeed = true;
        fpsBadge.textContent = `${Math.round(sp.fps)} fps · ${Math.round(sp.ms)} ms`;
        fpsBadge.title = `Tracked ${Math.round(sp.fps)} times a second, ${Math.round(sp.ms)} ms each${E.stagesText(sp.stages)}`;
      },
    });

    E.segmented($('sign-lang'), settings.signLanguage, (v) => {
      settings.signLanguage = v;
      E.saveSettings(settings);
      langTag.textContent = v.toUpperCase();
      signStream.sendSettings();
      renderVocab();
      updateModeBadge();
      resetPrediction();
      showToast(v === 'isl' ? 'Listening for Indian Sign Language' : 'Listening for American Sign Language', 'info');
    });
    langTag.textContent = settings.signLanguage.toUpperCase();
    targetLangSelect.value = settings.targetLang;
    autoSpeakToggle.checked = !!settings.autoSpeak;
    E.mountPlaceholderHand('placeholder-hand', 'hello');

    let health = null;
    function updateModeBadge() {
      if (!health) return;
      const n = (health.sign_models || {})[settings.signLanguage];
      modeBadge.textContent = n
        ? `${n.toLocaleString('en')} ${settings.signLanguage.toUpperCase()} signs`
        : health.demo_mode === false ? 'Trained model' : 'Handshapes';
    }

    async function renderVocab() {
      const signs = await E.fetchVocabulary(settings.signLanguage);
      vocabChips.replaceChildren(...signs.slice(0, 16).map((s) => el('span', '', formatSign(s))));
    }
    renderVocab();

    E.healthPromise.then((h) => {
      if (h.simulation_enabled) {
        demoSimBtn.classList.remove('hidden');
        // #demo plays a short simulated session (servers with simulation enabled only).
        if (location.hash === '#demo') {
          let n = 0;
          const tick = () => {
            demoSimBtn.click();
            if ((n += 1) < 6) setTimeout(tick, 350);
          };
          tick();
        }
      }
      if (h.collector_enabled === false) $('share-signs-link').classList.add('hidden');
      health = h;
      updateModeBadge();
    });

    function resetPrediction() {
      predEl.textContent = '—';
      predEl.classList.add('idle');
      confPctEl.textContent = '0%';
      confBarEl.style.width = '0%';
      confMeter.setAttribute('aria-valuenow', '0');
      topkChips.replaceChildren();
      liveCaption.classList.add('empty');
    }

    function primaryText() {
      const code = settings.targetLang;
      if (code === 'en') return lastSign;
      return lastTranslations[code] || lastSign;
    }

    // The server sends "" for a language it couldn't translate (yet): then the English is
    // shown, marked as untranslated, and spoken with an English voice.
    function untranslated() {
      return settings.targetLang !== 'en' && !!lastSign && !lastTranslations[settings.targetLang];
    }

    // Spell mode: letters appear as they are spelled; the word joins the sentence at the end.
    const spell = E.spellSwitch($('spell-btn'), () => signStream.sendSettings());
    function showSpelling(sp) {
      if (sp.final && !sp.text) {
        liveCaptionSign.textContent = 'Didn’t catch that. Spell again';
        liveCaptionTrans.textContent = '';
        liveCaption.classList.remove('empty');
        return;
      }
      if (sp.final) return; // the committed word follows in the same reply
      const letters = E.spacedLetters(sp.text);
      liveCaptionSign.textContent = letters ? `${letters} _` : '_';
      liveCaptionTrans.textContent = '';
      liveCaption.classList.remove('empty');
      predEl.textContent = letters || '…';
      predEl.classList.remove('idle');
      confPctEl.textContent = 'A–Z';
      confBarEl.style.width = '0%';
    }

    function handlePrediction(data) {
      if (data.spelling) showSpelling(data.spelling);
      if (!deviceSpeed && typeof data.fps === 'number' && data.fps >= 1) {
        const lat = typeof data.latency_ms === 'number' ? ` · ${Math.max(1, Math.round(data.latency_ms))} ms` : '';
        fpsBadge.textContent = `${data.fps.toFixed(0)} fps${lat}`;
      }

      if (data.simulated && !stream) {
        placeholder.classList.add('hidden');
        camStatus.innerHTML = '<span class="dot warn"></span>Simulated';
      }
      if (!handsLow && signStream.mode !== 'device') {
        landmarkBadge.textContent = data.landmarks_found ? 'Hands tracked' : 'No hands';
        landmarkBadge.className = data.landmarks_found ? 'chip ok' : 'chip';
      }

      // A hand shape that turned out to be the start of a moving sign.
      if (data.retract && sentenceWords.length && sentenceWords[sentenceWords.length - 1] === formatSign(data.retract)) {
        sentenceWords.pop();
        renderSentence();
      }

      if (!data.sign && Array.isArray(data.clip_top_k) && data.clip_top_k.length && Date.now() - lastOfferAt > 5000) {
        // A sign Echo wasn't sure enough to say: offer its guesses.
        fixBar.offer('', data.clip_top_k.map((i) => i.label));
      }

      if (!data.sign) {
        if (!data.landmarks_found) {
          if (!idleTimer) idleTimer = setTimeout(() => { resetPrediction(); idleTimer = null; }, 1200);
        }
        return;
      }
      if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
      }

      const sign = formatSign(data.sign);
      const conf = Math.round((data.confidence || 0) * 100);
      predEl.textContent = sign;
      predEl.classList.remove('idle');
      confPctEl.textContent = `${conf}%`;
      confBarEl.style.width = `${conf}%`;
      confMeter.setAttribute('aria-valuenow', String(conf));

      if (Array.isArray(data.top_k)) {
        topkChips.replaceChildren(
          ...data.top_k.slice(1, 4).map((item) => {
            const chip = el('span');
            chip.append(el('b', '', formatSign(item.label)), ` ${Math.round((item.confidence || 0) * 100)}%`);
            return chip;
          })
        );
      }

      lastSign = sign;
      lastTranslations = data.translation || {};
      renderTranslations();

      let trans = settings.targetLang === 'en' ? '' : lastTranslations[settings.targetLang] || '';
      if (trans.toLowerCase() === sign.toLowerCase()) trans = '';
      liveCaptionSign.textContent = sign;
      liveCaptionTrans.textContent = trans;
      liveCaption.classList.remove('empty');

      // Only signs the server committed (held steadily, once per hold) join
      // the sentence and are spoken.
      if (data.commit === true) {
        if (Array.isArray(data.top_k)) {
          fixBar.offer(data.sign, data.top_k.map((i) => i.label));
          lastOfferAt = Date.now();
        }
        sentenceWords.push(sign);
        if (sentenceWords.length > 60) sentenceWords.shift();
        renderSentence();
        historyItems.unshift({ sign, translation: trans, confidence: conf, time: new Date() });
        if (historyItems.length > 40) historyItems.pop();
        renderHistory();
        if (autoSpeakToggle.checked) {
          E.speech.speak(primaryText(), untranslated() ? 'en' : settings.targetLang, { interrupt: true });
        }
      }
    }

    function renderTranslations() {
      const pending = untranslated();
      primaryLangName.textContent = (E.LANG_NAMES[settings.targetLang] || settings.targetLang)
        + (pending ? ' · not translated yet' : '');
      primaryTransEl.textContent = primaryText() || '—';
      primaryTransEl.classList.toggle('untranslated', pending);
      const rows = Object.entries(lastTranslations).filter(([code, text]) => code !== settings.targetLang && text);
      allTransEl.replaceChildren(
        ...rows.map(([code, text]) => {
          const row = el('div', 'row');
          row.append(el('span', 'k', E.LANG_NAMES[code] || code), el('span', 'v', text));
          if (code === 'ar') row.lastChild.dir = 'rtl';
          return row;
        })
      );
    }

    function renderSentence() {
      if (!sentenceWords.length) {
        sentenceEl.textContent = 'Signs you make will appear here.';
        sentenceEl.classList.add('placeholder-text');
        return;
      }
      const words = E.sentenceWords(sentenceWords);
      sentenceEl.textContent = words.join(' ');
      sentenceEl.classList.remove('placeholder-text');
      sentenceEl.append(el('span', 'caret'));
      sentenceEl.scrollLeft = sentenceEl.scrollWidth;
    }

    function renderHistory() {
      if (!historyItems.length) {
        historyList.replaceChildren(el('div', 'muted', 'Nothing yet.'));
        return;
      }
      historyList.replaceChildren(
        ...historyItems.map((item) => {
          const row = el('div', 'history-item');
          const left = el('div');
          left.append(el('span', 's', item.sign));
          if (item.translation) left.append(el('span', 't', item.translation));
          const time = item.time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
          row.append(left, el('span', 'meta mono', `${item.confidence}% · ${time}`));
          return row;
        })
      );
    }

    async function startCamera() {
      try {
        const [w, h] = settings.resolution.split('x').map(Number);
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: w || 640 }, height: { ideal: h || 480 }, facingMode: 'user' },
          audio: false,
        });
        video.srcObject = stream;
        await video.play();
        placeholder.classList.add('hidden');
        toggleCamBtn.classList.remove('hidden');
        camStatus.innerHTML = '<span class="dot live"></span>Live';
        camBtnLabel.textContent = 'Stop camera';
        $('camera-btn-short').textContent = 'Stop';
        toggleCamBtn.className = 'btn btn-quiet';
        signStream.start();
        coachBtn.classList.remove('hidden');
        coach.start();
        E.keepAwake(true);
      } catch (err) {
        const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
        showToast(
          denied ? 'Camera access was blocked. Allow it in your browser’s site settings.' : 'No camera found.',
          'error'
        );
      }
    }

    function stopCamera() {
      signStream.stop();
      coach.stop();
      E.keepAwake(false);
      coachBtn.classList.add('hidden');
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
      latestTracked = null;
      handsLow = false;
      video.srcObject = null;
      placeholder.classList.remove('hidden');
      toggleCamBtn.classList.add('hidden');
      camStatus.innerHTML = '<span class="dot"></span>Camera off';
      camBtnLabel.textContent = 'Start camera';
      $('camera-btn-short').textContent = 'Start';
      toggleCamBtn.className = 'btn btn-snow';
      fpsBadge.textContent = '— fps';
      landmarkBadge.textContent = 'No hands';
      landmarkBadge.className = 'chip';
      resetPrediction();
    }

    toggleCamBtn.addEventListener('click', () => (stream ? stopCamera() : startCamera()));
    coachBtn.addEventListener('click', () => coach.start(true));
    $('placeholder-start-btn').addEventListener('click', startCamera);
    demoSimBtn.addEventListener('click', () => signStream.simulate());

    // Teach Echo: the visitor's own signs (fingerprints kept in this browser only).
    const renderMySigns = window.EchoTeach.mountList($('my-signs'), () => signStream);
    const teachOptions = {
      getStream: () => signStream,
      video,
      ensureCamera: async () => {
        if (!stream) await startCamera();
        return !!stream;
      },
      onChange: renderMySigns,
    };
    // "Not right? It was…": a tap fixes the transcript and teaches Echo this person's version.
    let lastOfferAt = 0;
    const fixBar = window.EchoTeach.mountFixBar($('fix-bar'), Object.assign({}, teachOptions, {
      onFixed(label, wrong) {
        const right = formatSign(label);
        const last = sentenceWords.length - 1;
        if (wrong && last >= 0 && sentenceWords[last] === formatSign(wrong)) sentenceWords[last] = right;
        else if (!wrong) sentenceWords.push(right);
        renderSentence();
        if (wrong && historyItems[0] && historyItems[0].sign === formatSign(wrong)) {
          historyItems[0].sign = right;
          renderHistory();
        }
        predEl.textContent = right;
        lastSign = right;
        if (autoSpeakToggle.checked) E.speech.speak(right, 'en', { interrupt: true });
      },
    }));
    $('teach-open-btn').addEventListener('click', () => window.EchoTeach.open(teachOptions));

    targetLangSelect.addEventListener('change', () => {
      settings.targetLang = targetLangSelect.value;
      E.saveSettings(settings);
      signStream.sendSettings();
      renderTranslations();
    });

    autoSpeakToggle.addEventListener('change', () => {
      settings.autoSpeak = autoSpeakToggle.checked;
      E.saveSettings(settings);
    });

    $('speak-sign-btn').addEventListener('click', () => {
      if (!primaryText()) return showToast('Nothing to say yet.', 'info');
      E.speech.speak(primaryText(), settings.targetLang, { interrupt: true });
    });
    $('speak-sentence-btn').addEventListener('click', () => {
      if (!sentenceWords.length) return showToast('The transcript is empty.', 'info');
      E.speech.speak(sentenceWords.join(' '), 'en', { interrupt: true });
    });
    $('copy-sentence-btn').addEventListener('click', async () => {
      if (!sentenceWords.length) return;
      try {
        await navigator.clipboard.writeText(sentenceWords.join(' '));
        showToast('Copied', 'success');
      } catch (_) {
        showToast('Couldn’t copy.', 'error');
      }
    });
    $('clear-sentence-btn').addEventListener('click', () => {
      sentenceWords = [];
      renderSentence();
    });
    $('clear-history-btn').addEventListener('click', () => {
      historyItems = [];
      renderHistory();
    });

    // Settings modal
    const modal = $('settings-modal');
    const threshSlider = $('threshold-slider');
    const threshVal = $('threshold-value');
    const resSelect = $('resolution-select');
    const showLmToggle = $('show-landmarks-toggle');
    let lastFocus = null;

    const openModal = () => {
      lastFocus = document.activeElement;
      threshSlider.value = settings.confidenceThreshold;
      threshVal.textContent = Number(settings.confidenceThreshold).toFixed(2);
      resSelect.value = settings.resolution;
      showLmToggle.checked = settings.showLandmarks;
      $('fluent-toggle').checked = settings.fluent === true;
      modal.querySelectorAll('#target-langs-checkboxes input').forEach((cb) => {
        cb.checked = settings.targetLangs.includes(cb.value);
      });
      modal.classList.add('active');
      setTimeout(() => threshSlider.focus(), 50);
    };
    const closeModal = () => {
      modal.classList.remove('active');
      if (lastFocus) lastFocus.focus();
    };

    threshSlider.addEventListener('input', () => {
      threshVal.textContent = Number(threshSlider.value).toFixed(2);
    });
    $('settings-open-btn').addEventListener('click', openModal);
    $('settings-close-btn').addEventListener('click', closeModal);
    $('settings-cancel-btn').addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal.classList.contains('active')) closeModal();
    });
    $('settings-save-btn').addEventListener('click', () => {
      const resolutionChanged = settings.resolution !== resSelect.value;
      settings.confidenceThreshold = parseFloat(threshSlider.value);
      settings.resolution = resSelect.value;
      settings.showLandmarks = showLmToggle.checked;
      settings.fluent = $('fluent-toggle').checked;
      const checked = Array.from(modal.querySelectorAll('#target-langs-checkboxes input:checked')).map((cb) => cb.value);
      if (checked.length) settings.targetLangs = checked;
      E.saveSettings(settings);
      signStream.sendSettings();
      closeModal();
      if (resolutionChanged && stream) {
        stopCamera();
        startCamera();
      }
    });

    renderTranslations();
    signStream.connect();
  }

  // =======================================================================
  // CONTRIBUTE
  // =======================================================================
  function initCollector() {
    const settings = E.loadSettings();
    const $ = (id) => document.getElementById(id);
    const video = $('collect-video');
    const canvas = $('collect-canvas');
    const wsDot = $('collect-ws-dot');
    const wsText = $('collect-ws-text');
    const camBtn = $('collect-cam-btn');
    const recBtn = $('record-toggle-btn');
    const recIndicator = $('recording-indicator');
    const recTimerEl = $('rec-timer');
    const framesBadge = $('collect-frames-badge');
    const handsBadge = $('collect-hands-badge');
    const trackBadge = $('collect-tracking-badge');
    const countdownEl = $('countdown');
    const labelInput = $('sign-label-input');
    const creditInput = $('credit-input');
    const consentBox = $('consent-check');
    const consentNote = $('consent-note');
    const samplesList = $('samples-list');
    const samplesSummary = $('samples-summary');
    const placeholder = $('collect-placeholder');
    const RECORD_SECONDS = 3;
    const SENTENCE_SECONDS = 8;

    let stream = null;
    let ws = null;
    let recording = false;
    let counting = false;
    let tracker = null;
    let trackerFailed = false;
    let latest = null;
    let loopOn = false;
    let frameTimer = null;
    let timerInterval = null;
    let autoStop = null;
    let recStart = 0;
    let reviewRequired = false;

    const lang = E.segmented($('collect-lang'), settings.signLanguage, (v) => {
      settings.signLanguage = v;
      E.saveSettings(settings);
      loadCommunity();
      loadPrompts();
    });
    E.mountPlaceholderHand('teach-placeholder-hand', 'i_love_you');

    // Remember the credit name (never sent unless the box is ticked).
    try {
      creditInput.value = localStorage.getItem('echo_credit_name') || '';
    } catch (_) {}
    creditInput.addEventListener('change', () => {
      try {
        localStorage.setItem('echo_credit_name', creditInput.value.trim());
      } catch (_) {}
    });

    function updateConsentNote() {
      creditInput.disabled = !consentBox.checked;
      if (consentBox.checked) {
        consentNote.textContent = reviewRequired
          ? 'Thank you. Your recording goes live after a quick review.'
          : 'Thank you. It’s added to the open dataset and works in Translate right away.';
      } else {
        consentNote.textContent = reviewRequired
          ? 'This server only keeps recordings you agree to share.'
          : 'Not shared: the sign is saved on this computer only, for you.';
      }
    }
    consentBox.addEventListener('change', updateConsentNote);

    E.healthPromise.then((h) => {
      reviewRequired = !!h.review_required;
      if (reviewRequired) consentBox.checked = true;
      updateConsentNote();
    });
    updateConsentNote();

    function connect() {
      setConn(wsDot, wsText, 'connecting');
      ws = new WebSocket(E.wsUrl('/ws/collect'));
      ws.onopen = () => setConn(wsDot, wsText, 'connected');
      ws.onmessage = (evt) => {
        let msg = {};
        try {
          msg = JSON.parse(evt.data);
        } catch (_) {}
        if (msg.error) {
          if (recording) stopRecordingUi();
          showToast(E.SERVER_ERRORS[msg.error] || 'Recording error.', 'error');
          return;
        }
        if (msg.status === 'recording' && typeof msg.frames_captured === 'number') {
          framesBadge.textContent = `${msg.frames_captured} frames`;
        } else if (msg.status === 'stopped') {
          if (msg.saved && msg.pending_review) {
            showToast(`Thank you! “${formatSign(msg.label)}” will go live after review.`, 'success');
          } else if (msg.saved) {
            showToast(`Saved “${formatSign(msg.label)}”. It works in Translate now.`, 'success');
          } else {
            showToast('Your hands weren’t in view, so nothing was saved. Try again.', 'error');
          }
          showQuality(msg);
          loadSamples();
          loadCommunity();
        }
      };
      ws.onclose = () => {
        setConn(wsDot, wsText, 'disconnected');
        setTimeout(connect, 3000);
      };
    }

    // ---- tracking preview ----
    function trackLoop() {
      if (!loopOn) return;
      if (tracker && video.videoWidth && video.readyState >= 2) {
        try {
          latest = tracker.detect(video);
          // One dataset frame per tracked camera frame (no duplicates).
          if (recording && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ command: 'frame', landmarks: latest.vector }));
          }
          E.drawLandmarks(canvas, video, latest.points);
          handsBadge.textContent = latest.hands ? 'Hands in view' : 'Show your hands';
          handsBadge.className = latest.hands ? 'chip ok' : 'chip';
        } catch (_) {
          latest = null;
        }
      }
      if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(trackLoop);
      else requestAnimationFrame(trackLoop);
    }

    async function startTracking() {
      if (tracker || trackerFailed) return;
      setTrackingChip(trackBadge, 'loading');
      try {
        tracker = await E.loadTracker();
        setTrackingChip(trackBadge, 'device');
      } catch (_) {
        trackerFailed = true;
        setTrackingChip(trackBadge, 'server');
      }
    }

    // ---- samples & community ----
    async function loadSamples() {
      try {
        const { ok, data } = await getJSON('/api/collector/samples');
        if (!ok) return;
        const counts = data.label_counts || {};
        samplesSummary.replaceChildren(
          ...Object.entries(counts).map(([lbl, cnt]) => el('span', 'tag', `${formatSign(lbl)} · ${cnt}`))
        );
        const samples = data.samples || [];
        if (!samples.length) {
          samplesList.replaceChildren(el('div', 'muted', 'No signs yet. Be the first.'));
          return;
        }
        samplesList.replaceChildren(
          ...samples.map((s) => {
            const row = el('div', 'sample');
            const left = el('div');
            left.append(el('div', 'n', formatSign(s.label)));
            const when = s.timestamp ? new Date(s.timestamp).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';
            const who = s.shared ? (s.contributor ? `by ${s.contributor}` : 'shared') : 'private';
            left.append(el('div', 'meta', `${who} · ${s.num_frames} frames${when ? ` · ${when}` : ''}`));
            row.append(left, el('span', 'tag', String(s.language || 'asl').toUpperCase()));
            return row;
          })
        );
      } catch (_) {}
    }

    async function loadCommunity() {
      try {
        const { ok, data } = await getJSON('/api/community/stats');
        if (!ok) return;
        const l = (code) => (data.languages && data.languages[code]) || { recordings: 0, sign_count: 0, signs: [] };
        const isl = l('isl');
        const asl = l('asl');
        $('cm-isl-recordings').textContent = String(isl.recordings);
        $('cm-isl-signs').textContent = `${isl.sign_count} sign${isl.sign_count === 1 ? '' : 's'}`;
        $('cm-asl-recordings').textContent = String(asl.recordings);
        $('cm-asl-signs').textContent = `${asl.sign_count} sign${asl.sign_count === 1 ? '' : 's'}`;
        const people = data.contributors || [];
        $('cm-contributors').textContent = people.length
          ? `Thanks to ${people.slice(0, 6).join(', ')}${people.length > 6 ? ` and ${people.length - 6} more` : ''}.`
          : 'Be the first named contributor.';
        $('cm-pending').textContent = data.pending ? `${data.pending} waiting for review` : '';
        const current = l(lang.value);
        communityCounts = new Map(current.signs.map((s) => [signKey(s.label), s.recordings]));
        $('cm-signs').replaceChildren(
          ...current.signs.slice(0, 24).map((s) => el('span', '', `${formatSign(s.label)} · ${s.recordings}`))
        );
        $('cm-download').href = `/api/community/dataset?lang=${lang.value}`;
        $('cm-download').textContent = `Download ${lang.value.toUpperCase()} dataset`;
      } catch (_) {}
    }

    // ---- recording ----
    function stopRecordingUi() {
      recording = false;
      counting = false;
      clearInterval(frameTimer);
      clearInterval(timerInterval);
      clearTimeout(autoStop);
      countdownEl.classList.add('hidden');
      recIndicator.classList.add('hidden');
      recBtn.textContent = 'Record';
      recBtn.classList.remove('recording');
    }

    // Server-tracking fallback only; on-device frames are sent by trackLoop.
    function sendFrame() {
      if (!recording || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (video.videoWidth) {
        const c = document.createElement('canvas');
        c.width = 320;
        c.height = 240;
        c.getContext('2d').drawImage(video, 0, 0, 320, 240);
        ws.send(JSON.stringify({ command: 'frame', frame: c.toDataURL('image/jpeg', 0.8).split(',')[1] }));
      }
    }

    function finishRecording() {
      if (!recording) return;
      stopRecordingUi();
      ws.send(JSON.stringify({ command: 'stop' }));
    }

    function beginRecording(label) {
      counting = false;
      recording = true;
      recStart = Date.now();
      framesBadge.textContent = '0 frames';
      countdownEl.classList.add('hidden');
      recIndicator.classList.remove('hidden');
      recBtn.textContent = 'Stop';
      recBtn.classList.add('recording');
      ws.send(JSON.stringify({
        command: 'start',
        label,
        language: lang.value,
        consent: consentBox.checked,
        contributor: consentBox.checked ? creditInput.value.trim() : '',
        kind: mode === 'sentence' ? 'sentence' : 'sign',
        video_aspect: video.videoWidth ? video.videoHeight / video.videoWidth : null,
      }));
      timerInterval = setInterval(() => {
        recTimerEl.textContent = `${((Date.now() - recStart) / 1000).toFixed(1)}s`;
      }, 100);
      if (!tracker) frameTimer = setInterval(sendFrame, 66);
      autoStop = setTimeout(finishRecording, (mode === 'sentence' ? SENTENCE_SECONDS : RECORD_SECONDS) * 1000);
    }

    recBtn.addEventListener('click', () => {
      if (recording || counting) {
        if (counting) stopRecordingUi();
        else finishRecording();
        return;
      }
      if (!ws || ws.readyState !== WebSocket.OPEN) return showToast('Not connected to Echo yet.', 'error');
      const label = mode === 'copy' && prompt
        ? prompt.sign
        : mode === 'sentence'
          ? labelInput.value.trim().replace(/\s+/g, ' ')
          : labelInput.value.trim().replace(/\s+/g, '_');
      if (!label) {
        labelInput.focus();
        return showToast('Name the sign first.', 'info');
      }
      if (!stream) return showToast('Start the camera first.', 'info');
      if (reviewRequired && !consentBox.checked) return showToast(E.SERVER_ERRORS.consent_required, 'info');

      // 3-2-1, then record a few seconds automatically.
      counting = true;
      recBtn.textContent = 'Cancel';
      let n = 3;
      countdownEl.textContent = String(n);
      countdownEl.classList.remove('hidden');
      const step = () => {
        if (!counting) return;
        n -= 1;
        if (n === 0) return beginRecording(label);
        countdownEl.textContent = String(n);
        setTimeout(step, 800);
      };
      setTimeout(step, 800);
    });

    camBtn.addEventListener('click', async () => {
      if (stream) {
        if (recording || counting) stopRecordingUi();
        loopOn = false;
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
        latest = null;
        video.srcObject = null;
        E.drawLandmarks(canvas, video, []);
        placeholder.classList.remove('hidden');
        camBtn.textContent = 'Start camera';
        handsBadge.className = 'chip hidden';
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
        video.srcObject = stream;
        await video.play();
        placeholder.classList.add('hidden');
        camBtn.textContent = 'Stop camera';
        handsBadge.className = 'chip';
        handsBadge.textContent = 'Show your hands';
        await startTracking();
        loopOn = true;
        trackLoop();
      } catch (err) {
        showToast('Camera access was blocked or no camera was found.', 'error');
      }
    });

    // ---- copy a sign (prompted recording) ----
    // Like ASL Citizen: show a real signer, the contributor copies it, and
    // the label is filled in for them, so every take is labelled correctly
    // and lands on a word Echo already knows.  Signs with the fewest
    // recordings come up first.
    const qualityBox = $('take-quality');
    const copyBox = $('copy-box');
    const ownSteps = $('own-steps');
    const copySign = $('copy-sign');
    const copySub = $('copy-sub');
    const copyPlayer = window.EchoPlayer ? window.EchoPlayer.create($('copy-canvas')) : null;
    const GOOD_TAKES = 3;
    let mode = 'copy';
    let prompts = [];
    let prompt = null;
    let goodTakes = 0;
    let communityCounts = new Map();
    let promptReq = 0;

    function signKey(label) {
      return String(label || '').toLowerCase().replace(/[_\s-]+/g, '');
    }

    function setMode(next) {
      mode = next;
      document.querySelectorAll('#teach-mode button').forEach((b) => {
        b.setAttribute('aria-checked', String(b.dataset.mode === mode));
      });
      copyBox.classList.toggle('hidden', mode !== 'copy');
      ownSteps.classList.toggle('hidden', mode !== 'own');
      $('sentence-steps').classList.toggle('hidden', mode !== 'sentence');
      labelInput.readOnly = mode === 'copy';
      labelInput.placeholder = mode === 'sentence' ? 'e.g. my name Y-U-V-R-A-J' : 'Sign name';
      if (mode === 'copy') {
        if (prompt) labelInput.value = formatSign(prompt.sign);
        else nextPrompt();
      } else if (prompt && labelInput.value === formatSign(prompt.sign)) {
        labelInput.value = '';
        labelInput.focus();
      }
    }

    function updateTakes() {
      if (!prompt) return;
      copySub.textContent = goodTakes >= GOOD_TAKES
        ? `${goodTakes} good takes. Thank you! Press Next sign for another.`
        : goodTakes
          ? `Good take ${goodTakes} of ${GOOD_TAKES}. Record it again the same way.`
          : 'Watch it, then press Record and do the same.';
      $('copy-next').classList.toggle('btn-snow', goodTakes >= GOOD_TAKES);
    }

    async function showPrompt(entry) {
      prompt = entry;
      goodTakes = 0;
      copySign.textContent = formatSign(entry.sign);
      if (mode === 'copy') labelInput.value = formatSign(entry.sign);
      updateTakes();
      if (!copyPlayer) return;
      copyPlayer.setDemo([]);
      const req = ++promptReq;
      try {
        const res = await fetch(`/api/dictionary/demo?lang=${lang.value}&sign=${encodeURIComponent(entry.sign)}`);
        if (res.ok && req === promptReq) copyPlayer.setDemo((await res.json()).frames);
      } catch (_) {}
    }

    function nextPrompt() {
      if (!prompts.length) return;
      // Fewest community recordings first; random among equals.
      const count = (e) => communityCounts.get(signKey(e.sign)) || 0;
      const pool = prompts.filter((e) => !prompt || e.sign !== prompt.sign);
      const least = Math.min(...pool.map(count));
      const choices = pool.filter((e) => count(e) <= least + 1);
      showPrompt(choices[Math.floor(Math.random() * choices.length)]);
    }

    async function loadPrompts() {
      prompts = [];
      prompt = null;
      copySign.textContent = '—';
      try {
        const res = await fetch(`/api/dictionary?lang=${lang.value}`);
        const data = await res.json();
        prompts = (data.signs || []).filter((e) => e.kind === 'moving' && e.demo);
      } catch (_) {}
      if (!prompts.length) {
        copySub.textContent = 'No example signs for this language yet.';
        if (mode === 'copy') setMode('own');
        return;
      }
      if (mode === 'copy') nextPrompt();
    }

    function showQuality(msg) {
      const q = msg.quality;
      if (!q) {
        qualityBox.classList.add('hidden');
        return;
      }
      const tone = q.ok ? (q.issues.length ? 'fair' : 'good') : 'poor';
      const verdict = q.ok
        ? (q.issues.length ? 'Good enough to use. It can be better:' : 'Great take.')
        : 'Not clear enough to learn from. Try again:';
      const head = el('div', 'tq-head');
      head.append(el('span', 'tq-score', String(q.score)), el('span', 'tq-verdict', verdict));
      const list = el('ul');
      (q.issues || []).forEach((i) => {
        const li = el('li');
        li.append(el('b', '', i.message), document.createTextNode(i.fix));
        list.append(li);
      });
      qualityBox.className = `take-quality ${tone}`;
      qualityBox.replaceChildren(head, ...(q.issues && q.issues.length ? [list] : []));
      if (mode === 'copy' && prompt && msg.saved && q.ok && signKey(msg.label) === signKey(prompt.sign)) {
        goodTakes += 1;
        updateTakes();
      }
    }

    document.querySelectorAll('#teach-mode button').forEach((b) => {
      b.addEventListener('click', () => setMode(b.dataset.mode));
    });
    $('copy-next').addEventListener('click', nextPrompt);
    $('copy-speed').addEventListener('click', (e) => {
      if (!copyPlayer) return;
      copyPlayer.setSpeed(copyPlayer.speed === 1 ? 0.5 : 1);
      e.currentTarget.setAttribute('aria-pressed', String(copyPlayer.speed !== 1));
    });

    labelInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') recBtn.click();
    });
    $('refresh-samples-btn').addEventListener('click', loadSamples);

    // ---- learn my signing (personal adaptation of the fluent reader) ----
    const adaptBtn = $('adapt-btn');
    const adaptStatus = $('adapt-status');
    let adaptTimer = null;
    function describeAdapt(s) {
      const r = s.report;
      if (s.running) return `Learning… ${s.seconds || 0}s · ${s.progress || 'starting'}`;
      if (s.code === 0 && r) {
        const mine = r.held_back_takes_caught_after;
        const before = r.held_back_takes_caught_before;
        const words = r.new_words && r.new_words.length ? ` New words: ${r.new_words.map(formatSign).join(', ')}.` : '';
        const check = mine == null ? '' : ` Your held-back takes: ${Math.round(before * 100)}% → ${Math.round(mine * 100)}% caught.`;
        return `Done — fluent signing now follows you.${check}${words}`;
      }
      if (s.code === 1) return 'Record some signs or sentences first (My own sign / My sentence).';
      if (s.code === 2) return 'Not applied: it made Echo worse for other people. Try more takes.';
      if (s.code != null) return 'Learning stopped with an error (see logs/adapt_*.log).';
      return '';
    }
    async function pollAdapt() {
      try {
        const { ok, data } = await getJSON('/api/personal/adapt');
        if (!ok) return;
        adaptStatus.textContent = describeAdapt(data);
        adaptBtn.disabled = !!data.running;
        $('adapt-tag').textContent = data.running ? 'learning' : '';
        clearTimeout(adaptTimer);
        if (data.running) adaptTimer = setTimeout(pollAdapt, 3000);
      } catch (_) {}
    }
    adaptBtn.addEventListener('click', async () => {
      adaptBtn.disabled = true;
      try {
        const res = await fetch('/api/personal/adapt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ language: lang.value }),
        });
        if (!res.ok) {
          adaptBtn.disabled = false;
          return showToast(res.status === 409 ? 'Already learning.' : 'Could not start learning.', 'error');
        }
      } catch (_) {
        adaptBtn.disabled = false;
        return;
      }
      pollAdapt();
    });
    pollAdapt();
    connect();
    loadSamples();
    loadCommunity().then(loadPrompts);
    labelInput.readOnly = true;
  }

  // =======================================================================
  // STATUS
  // =======================================================================
  function initDashboard() {
    const $ = (id) => document.getElementById(id);
    const compact = new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 });

    // The static build has no server: recognition runs in each visitor's browser, so this page shows
    // this browser's figures and drops the server-only ones (sessions, connections, uptime).
    const onDevice = !!window.ECHO_STATIC;
    if (onDevice) {
      const hero = document.querySelector('.status-hero p');
      if (hero) hero.textContent = 'Echo runs on your device: tracking and recognition happen in this browser, and video never leaves it. These figures are from this browser.';
      ['stat-sessions', 'stat-connections', 'stat-uptime'].forEach((id) => { const k = $(id)?.closest('.kpi'); if (k) k.hidden = true; });
      const label = (id, text) => { const l = $(id)?.closest('.kpi')?.querySelector('.kpi-label'); if (l) l.textContent = text; };
      label('stat-fps', 'Frames per second, last session');
      label('stat-latency', 'Processing time per frame, this device');
      label('stat-predictions', 'Signs recognised in this browser');
      const rejected = $('sys-rejected')?.closest('.row');
      if (rejected) rejected.hidden = true;
    }

    function setValue(id, main, unit) {
      const node = $(id);
      node.replaceChildren(document.createTextNode(main));
      if (unit) node.append(el('small', '', unit));
    }

    function formatUptime(sec) {
      sec = Math.max(0, Math.round(sec || 0));
      const d = Math.floor(sec / 86400);
      const h = Math.floor((sec % 86400) / 3600);
      const m = Math.floor((sec % 3600) / 60);
      if (d) return [`${d}`, `d ${h}h`];
      if (h) return [`${h}`, `h ${m}m`];
      if (m) return [`${m}`, 'min'];
      return [`${sec}`, 's'];
    }

    let lastHistory = null;

    let drawnVocab = '';
    async function load() {
      try {
        const [stats, ready, asl, isl, community] = await Promise.all([
          getJSON('/api/stats'),
          getJSON('/api/ready'),
          E.fetchVocabulary('asl'),
          E.fetchVocabulary('isl'),
          getJSON('/api/community/stats'),
        ]);
        const s = stats.data;
        const r = ready.data;

        const pill = $('overall-status');
        let state = ['live', onDevice ? 'Running on this device' : 'All systems normal'];
        if (!ready.ok) state = ['', 'Unavailable'];
        else if (r.at_capacity) state = ['warn', 'At capacity'];
        pill.replaceChildren(el('span', `dot ${state[0]}`), el('span', '', state[1]));
        if (!ready.ok) pill.firstChild.style.background = 'var(--danger)';

        const active = s.active_connections ?? 0;
        const max = s.max_sessions || r.checks?.max_sessions || 0;
        setValue('stat-sessions', String(active), max ? ` / ${max}` : '');
        $('sessions-meter').firstElementChild.style.width = max ? `${Math.min(100, (active / max) * 100)}%` : '0%';
        $('sessions-meter').setAttribute('aria-valuenow', String(active));
        setValue('stat-fps', (s.fps ?? 0).toFixed(1));
        setValue('stat-latency', (s.avg_latency_ms ?? 0).toFixed(1), ' ms');
        setValue('stat-predictions', compact.format(s.total_predictions ?? 0));
        setValue('stat-connections', compact.format(s.total_connections ?? 0));
        const [u, unit] = formatUptime(s.uptime_seconds);
        setValue('stat-uptime', u, unit);

        const hs = s.handshape_model;
        $('sys-model-mode').textContent = s.demo_mode === false
          ? 'Trained sequence model'
          : hs
            ? `Hand-shape model · ${(hs.test_accuracy * 100).toFixed(1)}% on ${compact.format(hs.test_hands)} hands of unseen people`
            : 'No hand-shape model loaded';
        const seqText = Object.entries(s.sequence_models || {}).map(([code, m]) => {
          const live = m.live_right_when_spoke ? `, ${(m.live_right_when_spoke * 100).toFixed(0)}% right when it speaks` : '';
          return `${code.toUpperCase()} moving signs · ${Number(m.signs).toLocaleString("en")} words, ${(m.test_top1 * 100).toFixed(1)}% on ${m.unseen_signers ? 'unseen signers' : 'held-out clips'}${live}`;
        });
        Object.entries(s.spelling_models || {}).forEach(([code, m]) => {
          seqText.push(`${code.toUpperCase()} fingerspelling · ${(m.char_accuracy * 100).toFixed(1)}% of letters right for unseen signers`);
        });
        if (seqText.length) $('sys-model-mode').textContent += ` · ${seqText.join(' · ')}`;
        const fallback = r.checks?.landmark_extractor && r.checks.landmark_extractor !== 'none'
          ? `server fallback ${s.server_tracking_sessions ?? 0}/${s.max_server_tracking ?? '—'} in use`
          : 'no server fallback';
        $('sys-extractor').textContent = onDevice ? 'In this browser (MediaPipe)' : `In each browser · ${fallback}`;
        $('sys-device').textContent = s.device || '—';
        $('sys-rejected').textContent = String(s.rejected_connections ?? 0);

        // ~3,200 words: draw the lists once, not on every refresh (that froze phones while scrolling).
        const vocabKey = `${asl.length}/${isl.length}`;
        if (vocabKey !== drawnVocab) {
          drawnVocab = vocabKey;
          $('vocab-asl').replaceChildren(...asl.map((w) => el('span', '', formatSign(w))));
          $('vocab-isl').replaceChildren(...isl.map((w) => el('span', '', formatSign(w))));
        }
        $('sys-vocab').textContent = `${new Set([...asl, ...isl]).size} signs`;

        if (community.ok) {
          const c = community.data;
          $('sys-community').textContent = `${c.total_recordings} shared recording${c.total_recordings === 1 ? '' : 's'}${c.pending ? ` · ${c.pending} in review` : ''}`;
        }

        if (s.training_history && s.training_history.epochs?.length &&
            JSON.stringify(s.training_history) !== JSON.stringify(lastHistory)) {
          renderTraining(s.training_history);
        }
      } catch (err) {
        showToast('Couldn’t load status.', 'error');
      }
    }

    // Accessible two-series line chart (validated palette, legend, direct labels,
    // crosshair tooltip, table view).
    function renderTraining(hist) {
      lastHistory = hist;
      const area = $('train-chart-area');
      $('train-legend').hidden = false;
      const n = hist.epochs.length;
      const series = [
        { name: 'Training', key: 'train_acc', color: 'var(--series-1)' },
        { name: 'Validation', key: 'val_acc', color: 'var(--series-2)' },
      ].filter((ser) => Array.isArray(hist[ser.key]) && hist[ser.key].length === n);

      area.replaceChildren();
      const wrap = el('div', 'chart-wrap');
      area.append(wrap);
      const W = Math.max(320, wrap.clientWidth);
      const H = 280;
      const m = { t: 14, r: 92, b: 30, l: 44 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const x = (i) => m.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
      const y = (v) => m.t + (1 - Math.max(0, Math.min(1, v))) * ih;
      const NS = 'http://www.w3.org/2000/svg';
      const svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', 'Training and validation accuracy by epoch');
      const add = (tag, attrs, parent = svg) => {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        parent.appendChild(node);
        return node;
      };

      for (const g of [0, 0.25, 0.5, 0.75, 1]) {
        add('line', { x1: m.l, x2: W - m.r, y1: y(g), y2: y(g), stroke: 'rgba(255,255,255,0.07)' });
        const t = add('text', { x: m.l - 10, y: y(g) + 4, 'text-anchor': 'end', fill: '#8e8e93', 'font-size': 12 });
        t.textContent = `${g * 100}%`;
      }
      const step = Math.max(1, Math.ceil(n / 8));
      hist.epochs.forEach((lbl, i) => {
        if (i % step && i !== n - 1) return;
        const t = add('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', fill: '#8e8e93', 'font-size': 12 });
        t.textContent = lbl;
      });

      const endLabels = [];
      for (const ser of series) {
        const vals = hist[ser.key];
        add('path', {
          d: vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(''),
          fill: 'none', stroke: ser.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        });
        const last = vals[n - 1];
        add('circle', { cx: x(n - 1), cy: y(last), r: 4, fill: ser.color, stroke: '#141416', 'stroke-width': 2 });
        endLabels.push({ y: y(last), text: `${ser.name} ${(last * 100).toFixed(0)}%` });
      }
      endLabels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < endLabels.length; i += 1) {
        endLabels[i].y = Math.max(endLabels[i].y, endLabels[i - 1].y + 16);
      }
      for (const lab of endLabels) {
        const t = add('text', { x: x(n - 1) + 10, y: lab.y + 4, fill: '#c7c7cc', 'font-size': 12 });
        t.textContent = lab.text;
      }

      const cross = add('line', { y1: m.t, y2: m.t + ih, stroke: 'rgba(255,255,255,0.25)', opacity: 0 });
      const dots = series.map((ser) => add('circle', { r: 4.5, fill: ser.color, stroke: '#141416', 'stroke-width': 2, opacity: 0 }));
      const hit = add('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' });
      const tip = el('div', 'chart-tip');
      wrap.append(svg, tip);

      const show = (clientX) => {
        const box = svg.getBoundingClientRect();
        const px = ((clientX - box.left) / box.width) * W;
        const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / iw) * (n - 1))));
        cross.setAttribute('x1', x(i));
        cross.setAttribute('x2', x(i));
        cross.setAttribute('opacity', 1);
        tip.replaceChildren(el('div', '', hist.epochs[i]));
        series.forEach((ser, k) => {
          dots[k].setAttribute('cx', x(i));
          dots[k].setAttribute('cy', y(hist[ser.key][i]));
          dots[k].setAttribute('opacity', 1);
          const row = el('div', 'r');
          const sw = el('span', 'sw');
          sw.style.background = ser.color;
          row.append(sw, `${ser.name}: ${(hist[ser.key][i] * 100).toFixed(1)}%`);
          tip.append(row);
        });
        tip.style.left = `${(x(i) / W) * box.width}px`;
        tip.style.top = `${(Math.min(...series.map((ser) => y(hist[ser.key][i]))) / H) * box.height}px`;
        tip.style.opacity = 1;
      };
      const hide = () => {
        cross.setAttribute('opacity', 0);
        dots.forEach((d) => d.setAttribute('opacity', 0));
        tip.style.opacity = 0;
      };
      hit.addEventListener('pointermove', (e) => show(e.clientX));
      hit.addEventListener('pointerleave', hide);

      const details = el('details', 'table-view');
      details.append(el('summary', '', 'Show as table'));
      const table = el('table');
      const head = el('tr');
      head.append(el('th', '', 'Epoch'), ...series.map((ser) => el('th', '', ser.name)));
      table.append(head);
      hist.epochs.forEach((lbl, i) => {
        const tr = el('tr');
        tr.append(el('td', '', lbl), ...series.map((ser) => el('td', '', `${(hist[ser.key][i] * 100).toFixed(1)}%`)));
        table.append(tr);
      });
      details.append(table);
      area.append(details);
    }

    // Redraw the chart only when the width changes: on phones, scrolling shows and hides the
    // address bar, which fires "resize" with a new height every time.
    let resizeTimer = null;
    let chartWidth = window.innerWidth;
    window.addEventListener('resize', () => {
      if (window.innerWidth === chartWidth) return;
      chartWidth = window.innerWidth;
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => lastHistory && renderTraining(lastHistory), 150);
    });

    $('refresh-dashboard-btn').addEventListener('click', load);
    load();
    setInterval(() => {
      if (!document.hidden) load();
    }, 5000);
  }

  if (PAGE === 'translator') initTranslator();
  else if (PAGE === 'collector') initCollector();
  else if (PAGE === 'dashboard') initDashboard();
})();
