/**
 * Echo — sign dictionary.
 * Lists every sign the server recognises, replays a real signer making it
 * (points from the training datasets, drawn as a skeleton), and lets you try
 * the sign on camera with instant feedback.
 */
(() => {
  'use strict';

  const E = window.Echo;
  const { el, formatSign, showToast } = E;
  const $ = (id) => document.getElementById(id);

  const settings = E.loadSettings();
  const params = new URLSearchParams(location.search);
  let lang = ['asl', 'isl'].includes(params.get('lang')) ? params.get('lang') : settings.signLanguage;
  let wanted = params.get('sign');
  let entries = [];
  let kind = 'all';
  let current = null;
  let credit = '';

  // ---------------------------------------------------------------------
  // Skeleton player (web/js/player.js)
  // ---------------------------------------------------------------------
  const player = window.EchoPlayer.create($('player-canvas'));
  const setDemo = (raw) => player.setDemo(raw);

  // ---------------------------------------------------------------------
  // List
  // ---------------------------------------------------------------------
  const grid = $('signs-grid');
  const q = $('signs-q');

  function describe(entry) {
    if (entry.kind === 'shape') return 'Hand shape · hold it still';
    const a = entry.accuracy;
    if (a == null) return 'Moving sign';
    if (a >= 0.9) return 'Moving sign · recognised reliably';
    if (a >= 0.6) return 'Moving sign · usually recognised';
    return 'Moving sign · harder to recognise';
  }

  function render() {
    const needle = q.value.trim().toLowerCase().replace(/\s+/g, '_');
    const shown = entries.filter((e) => (kind === 'all' || e.kind === kind)
      && (!needle || e.sign.toLowerCase().includes(needle)));
    grid.replaceChildren(...shown.map((e) => {
      const b = el('button', 'sign-chip', formatSign(e.sign));
      b.dataset.sign = e.sign;
      if (e.kind === 'moving') b.append(el('i', 'sign-dot', ''));
      b.setAttribute('aria-pressed', String(current && current.sign === e.sign));
      b.addEventListener('click', () => select(e));
      return b;
    }));
    if (!shown.length) grid.append(el('div', 'empty-state', entries.length ? 'No signs match.' : 'Loading…'));
  }

  async function select(entry) {
    current = entry;
    stopTrying();
    $('player-sign').textContent = formatSign(entry.sign);
    $('player-kind').textContent = describe(entry);
    $('player-credit').textContent = entry.kind === 'moving' && credit
      ? `Signer from ${credit.split(' — ')[0].split(',')[0]} · CC BY 4.0`
      : entry.kind === 'shape' ? 'Real hand from HaGRID (CC BY-SA 4.0)' : '';
    grid.querySelectorAll('.sign-chip').forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.sign === entry.sign)));
    const url = new URL(location.href);
    url.searchParams.set('lang', lang);
    url.searchParams.set('sign', entry.sign);
    history.replaceState(null, '', url);
    setDemo([]);
    if (!entry.demo) return;
    try {
      const res = await fetch(`/api/dictionary/demo?lang=${lang}&sign=${encodeURIComponent(entry.sign)}`);
      if (!res.ok || current !== entry) return;
      setDemo((await res.json()).frames);
    } catch (_) {}
  }

  async function load() {
    entries = [];
    render();
    try {
      const res = await fetch(`/api/dictionary?lang=${lang}`);
      const data = await res.json();
      entries = data.signs || [];
      credit = data.credit || '';
    } catch (_) {
      showToast('Couldn’t load the sign list.', 'error');
    }
    const moving = entries.filter((e) => e.kind === 'moving').length;
    $('signs-sub').textContent = `${entries.length} ${lang.toUpperCase()} signs`
      + (moving ? ` · ${moving} shown by real Deaf signers` : '')
      + '. Pick one, watch it, then try it yourself.';
    render();
    const first = entries.find((e) => e.sign === wanted) || entries.find((e) => e.demo && e.kind === 'moving') || entries[0];
    wanted = null;
    if (first) select(first);
  }

  q.addEventListener('input', render);
  document.querySelectorAll('.signs-filter button').forEach((b) => b.addEventListener('click', () => {
    kind = b.dataset.kind;
    document.querySelectorAll('.signs-filter button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
    render();
  }));
  E.segmented($('signs-lang'), lang, (v) => {
    lang = v;
    settings.signLanguage = v;
    E.saveSettings(settings);
    stopTrying();
    load();
  });

  $('player-speed').addEventListener('click', (e) => {
    player.setSpeed(player.speed === 1 ? 0.5 : 1);
    e.currentTarget.setAttribute('aria-pressed', String(player.speed !== 1));
  });
  $('player-say').addEventListener('click', () => {
    if (current) E.speech.speak(formatSign(current.sign), 'en', { interrupt: true });
  });

  // ---------------------------------------------------------------------
  // Try it yourself
  // ---------------------------------------------------------------------
  const video = $('try-video');
  const verdict = $('player-verdict');
  const tryBtn = $('player-try');
  let camStream = null;
  let verdictTimer = null;

  function say(text, tone) {
    verdict.textContent = text;
    verdict.className = `player-verdict ${tone || ''}`;
    clearTimeout(verdictTimer);
    if (tone === 'win' || tone === 'near' || tone === 'miss') {
      verdictTimer = setTimeout(() => say(`Sign “${formatSign(current.sign)}”. Echo is watching.`, 'watch'), 3200);
    }
  }

  const signStream = E.createSignStream({
    video,
    canvas: $('try-canvas'),
    settingsMessage: () => ({ sign_language: lang, target_languages: [], confidence_threshold: settings.confidenceThreshold, fluent: false }),
    showLandmarks: () => true,
    onPrediction: (data) => {
      if (!current || !camStream) return;
      const target = current.sign;
      if (data.commit === true && data.sign === target) {
        say(`That’s “${formatSign(target)}”. Nailed it.`, 'win');
        return;
      }
      const top = data.clip_top_k || [];
      if (current.kind === 'moving' && top.length) {
        const rank = top.findIndex((c) => c.label === target);
        if (rank === 0) say(`That’s “${formatSign(target)}”. Nailed it.`, 'win');
        else if (rank > 0 && rank < 3) say(`Close. Echo’s second guess was “${formatSign(target)}”. Watch once more and try again.`, 'near');
        else say(`Echo read “${formatSign(top[0].label)}”. Watch the replay and try again.`, 'miss');
      } else if (data.commit === true && data.sign) {
        say(`Echo read “${formatSign(data.sign)}”. Try again.`, 'miss');
      }
    },
  });

  async function startTrying() {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false,
      });
    } catch (err) {
      const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
      showToast(denied ? 'Camera access was blocked. Allow it in your browser’s site settings.' : 'No camera found.', 'error');
      return;
    }
    video.srcObject = camStream;
    await video.play();
    $('player-cam').classList.remove('hidden');
    tryBtn.textContent = 'Stop';
    say(current.kind === 'moving'
      ? `Sign “${formatSign(current.sign)}”, then lower your hands. Echo is watching.`
      : `Make the “${formatSign(current.sign)}” shape and hold it still.`, 'watch');
    signStream.start();
  }

  function stopTrying() {
    if (!camStream) return;
    signStream.stop();
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
    video.srcObject = null;
    $('player-cam').classList.add('hidden');
    verdict.className = 'player-verdict hidden';
    tryBtn.textContent = 'Try it yourself';
  }

  tryBtn.addEventListener('click', () => (camStream ? stopTrying() : current && startTrying()));
  window.addEventListener('pagehide', stopTrying);

  load();
})();
