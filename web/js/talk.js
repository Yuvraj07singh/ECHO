/**
 * Echo — Talk: a two-way conversation.
 *
 *   Signer  → camera → recognised signs → spoken aloud (hearing person's language)
 *   Hearing → microphone → live captions for the signer (or typed replies)
 *
 * Nothing is stored: the conversation lives only in this page.
 */
(() => {
  'use strict';

  const E = window.Echo;
  const { el, formatSign, showToast } = E;
  const $ = (id) => document.getElementById(id);

  const settings = E.loadSettings();
  const video = $('talk-video');
  const canvas = $('talk-canvas');
  const thread = $('thread');
  const threadEmpty = $('thread-empty');
  const interimEl = $('interim');
  const micBtn = $('mic-btn');
  const micLabel = $('mic-label');
  const micNote = $('mic-note');
  const hearingSelect = $('hearing-lang');
  const speakToggle = $('speak-signs-toggle');
  const nowBox = $('talk-now');
  const nowSign = $('talk-now-sign');
  const camChip = $('talk-cam-chip');
  const handsChip = $('talk-hands-chip');
  const trackChip = $('talk-tracking-chip');
  const placeholder = $('talk-placeholder');
  const camBtn = $('talk-cam-btn');

  const GROUP_WINDOW_MS = 6000; // signs this close together form one message

  let stream = null;
  // Camera check: framing, light and speed, the first time the camera starts.
  const coachBtn = $('talk-coach-btn');
  const coach = window.EchoCoach.create({ stage: document.querySelector('.talk-stage'), video });
  let lastMsg = null;           // { role, node, words[], spoken[], at }
  let nowTimer = null;

  // ---------------------------------------------------------------------
  // Languages
  // ---------------------------------------------------------------------
  const options = Array.from(hearingSelect.options).map((o) => o.value);
  function defaultHearingLang() {
    const nav = (navigator.language || '').toLowerCase();
    const exact = options.find((v) => v.toLowerCase() === nav);
    if (exact) return exact;
    if (settings.signLanguage === 'isl') return nav.startsWith('hi') ? 'hi-IN' : 'en-IN';
    const base = options.find((v) => v.toLowerCase().startsWith(`${nav.split('-')[0]}-`));
    return base || 'en-US';
  }
  if (!options.includes(settings.hearingLang)) settings.hearingLang = defaultHearingLang();
  hearingSelect.value = settings.hearingLang;

  /** Translation code the server understands for the hearing language. */
  function translationCode() {
    const v = settings.hearingLang;
    if (v.startsWith('zh')) return 'zh-CN';
    return v.split('-')[0];
  }

  // ---------------------------------------------------------------------
  // Sign → speech
  // ---------------------------------------------------------------------
  const signStream = E.createSignStream({
    video,
    canvas,
    settingsMessage: () => {
      const code = translationCode();
      return {
        sign_language: settings.signLanguage,
        // English needs no translation: ask for none.
        target_languages: code === 'en' ? [] : [code],
        confidence_threshold: settings.confidenceThreshold,
        fluent: settings.fluent === true,
        spell: spell ? spell.on : false,
      };
    },
    showLandmarks: () => settings.showLandmarks,
    onTracked: (r) => coach.feed(r),
    onConnection: (state) => {
      $('talk-ws-dot').className = `dot ${state}`;
      $('talk-ws-text').textContent = state === 'connected' ? 'Connected' : state === 'connecting' ? 'Connecting' : 'Offline';
    },
    onMode: (mode, delegate) => {
      const { text, title } = E.trackingLabel(mode, delegate);
      trackChip.textContent = text;
      trackChip.classList.toggle('hidden', !text);
      trackChip.classList.toggle('warn', mode === 'failed');
      trackChip.classList.toggle('loading', mode === 'loading'); // phones show only these two states
      trackChip.title = title;
    },
    onHands: (has, low) => {
      handsChip.textContent = low ? 'Hands too low: move back a little' : has ? 'Hands tracked' : 'No hands';
      handsChip.className = low ? 'chip warn' : has ? 'chip ok' : 'chip';
    },
    onPrediction: handlePrediction,
    onSentenceFinal: handleSentenceFinal,
  });

  E.segmented($('talk-sign-lang'), settings.signLanguage, (v) => {
    settings.signLanguage = v;
    E.saveSettings(settings);
    signStream.sendSettings();
    showToast(v === 'isl' ? 'Watching for Indian Sign Language' : 'Watching for American Sign Language', 'info');
  });

  const speakMode = $('speak-mode');
  if (!['sentence', 'word'].includes(settings.speakMode)) settings.speakMode = 'sentence';
  speakMode.value = settings.speakMode;
  speakMode.addEventListener('change', () => {
    settings.speakMode = speakMode.value;
    E.saveSettings(settings);
  });

  const fluentToggle = $('fluent-toggle');
  fluentToggle.checked = settings.fluent === true;
  fluentToggle.addEventListener('change', () => {
    settings.fluent = fluentToggle.checked;
    E.saveSettings(settings);
    signStream.sendSettings();
  });

  speakToggle.checked = settings.speakSigns !== false;
  speakToggle.addEventListener('change', () => {
    settings.speakSigns = speakToggle.checked;
    E.saveSettings(settings);
  });

  function showNow(word) {
    nowSign.textContent = word;
    nowBox.classList.remove('empty');
    clearTimeout(nowTimer);
    nowTimer = setTimeout(() => nowBox.classList.add('empty'), 1600);
  }

  // The server decides when a sign counts: held steadily, said once per
  // hold, and again only after the hand drops or relaxes.  Only those
  // committed signs are spoken; everything else is just shown.
  // Spell mode: the letters show over the camera as they are spelled.
  const spell = E.spellSwitch($('talk-spell-btn'), () => signStream.sendSettings());

  function handlePrediction(data) {
    if (data.spelling && !data.spelling.final) {
      const letters = E.spacedLetters(data.spelling.text);
      if (letters) showNow(`${letters} _`);
    } else if (data.spelling && !data.spelling.text) {
      showNow('Didn’t catch that. Spell again');
    }
    if (data.sentence) finishSentence(data.sentence);
    if (data.retract) retractWord(formatSign(data.retract));
    if (!data.sign && Array.isArray(data.clip_top_k) && data.clip_top_k.length && Date.now() - lastOfferAt > 5000) {
      fixBar.offer('', data.clip_top_k.map((i) => i.label));
    }
    if (!data.sign) return;
    const word = formatSign(data.sign);
    showNow(word);
    if (data.commit !== true) return;
    if (Array.isArray(data.top_k)) {
      fixBar.offer(data.sign, data.top_k.map((i) => i.label));
      lastOfferAt = Date.now();
    }

    const code = translationCode();
    let spoken = word;
    if (code !== 'en' && data.translation && data.translation[code]) spoken = data.translation[code];
    addSignWord(word, spoken);
    // Not translated (yet): say the English word with an English voice.
    const voice = code !== 'en' && spoken === word ? 'en' : settings.hearingLang;
    if (speakToggle.checked && settings.speakMode === 'word') E.speech.speak(spoken, voice);
  }

  // ---------------------------------------------------------------------
  // Sentences: when the signer pauses, the words become one sentence.
  // The face adds the grammar: raised brows = a question, plus feelings.
  // ---------------------------------------------------------------------
  const MOODS = { happy: 'Happy', sad: 'Sad', surprised: 'Surprised', angry: 'Upset' };
  const waiting = new Map(); // sentence id -> { msg, timer, spoken }

  function sayOnce(entry, text, voice) {
    if (!entry || entry.spoken) return;
    entry.spoken = true;
    clearTimeout(entry.timer);
    if (speakToggle.checked && settings.speakMode !== 'word' && text) {
      E.speech.speak(text, voice || settings.hearingLang);
    }
  }

  function setSub(msg, text, note) {
    let sub = msg.node.querySelector('.msg-sub');
    if (!text) {
      if (sub) sub.remove();
      return;
    }
    if (!sub) {
      sub = el('p', 'msg-sub');
      msg.node.append(sub);
    }
    sub.textContent = text;
    sub.classList.toggle('note', !!note);
  }

  function finishSentence(s) {
    const msg = lastMsg && lastMsg.role === 'signer' && !lastMsg.done ? lastMsg : null;
    if (!msg || !s.text) return;
    msg.done = true;
    msg.node.querySelector('.msg-text').textContent = s.text;
    const meta = msg.node.querySelector('.msg-meta');
    if (s.question) meta.append(el('span', 'tag-face', s.question === 'wh' ? 'Asking' : 'Question'));
    if (s.mood && MOODS[s.mood]) meta.append(el('span', `tag-face mood-${s.mood}`, MOODS[s.mood]));
    msg.node.dataset.sentence = String(s.id);
    scrollToEnd();

    const code = translationCode();
    const entry = { msg, spoken: false, timer: null };
    if (!s.ai && code === 'en') {
      sayOnce(entry, s.text);
      return;
    }
    // Wait briefly for the whole-sentence translation / AI wording.
    const fallback = code === 'en' ? s.text : msg.spoken.join(' ');
    entry.timer = setTimeout(() => {
      waiting.delete(s.id);
      sayOnce(entry, fallback);
    }, 4000);
    waiting.set(s.id, entry);
  }

  function handleSentenceFinal(p) {
    const entry = waiting.get(p.id);
    const node = thread.querySelector(`[data-sentence="${Number(p.id)}"]`);
    if (!node) return;
    const msg = entry ? entry.msg : { node, spoken: [] };
    if (p.source === 'ai' && p.text) {
      node.querySelector('.msg-text').textContent = p.text;
      node.classList.add('ai-worded');
    }
    const code = translationCode();
    const translated = code !== 'en' && p.translation ? p.translation[code] : '';
    if (code !== 'en') {
      if (translated) setSub(msg, translated);
      else setSub(msg, `Not translated into ${E.LANG_NAMES[code] || code}: the translation service didn't answer.`, true);
    }
    if (entry) {
      waiting.delete(p.id);
      if (code === 'en') sayOnce(entry, p.text);
      else if (translated) sayOnce(entry, translated);
      else sayOnce(entry, p.text, 'en'); // the English, in an English voice, rather than mispronounced
    }
  }

  // ---------------------------------------------------------------------
  // Thread
  // ---------------------------------------------------------------------
  function timeLabel(d) {
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function newMessage(role, metaText) {
    threadEmpty.classList.add('hidden');
    const li = el('li', `msg ${role === 'signer' ? 'from-signer' : 'from-speaker'}`);
    const meta = el('div', 'msg-meta');
    meta.append(el('span', 'who', metaText || (role === 'signer' ? 'Signed' : '')), el('span', '', ` · ${timeLabel(new Date())}`));
    const text = el('p', 'msg-text');
    li.append(meta, text);
    thread.append(li);
    return li;
  }

  let following = true;
  document.addEventListener('touchend', () => {
    const check = () => {
      const below = document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
      following = window.scrollY < 24 || below < 120;
    };
    check();
    setTimeout(check, 700); // and once the scroll has glided to a stop
  }, { passive: true });

  function scrollToEnd() {
    const wrap = thread.parentElement;
    if (getComputedStyle(wrap).overflowY === 'visible') {
      // On a phone the whole page scrolls. Follow new messages, unless the reader has gone back up.
      if (following) window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'smooth' });
      return;
    }
    wrap.scrollTo({ top: wrap.scrollHeight, behavior: 'smooth' });
  }

  function addSignWord(word, spoken) {
    const now = Date.now();
    if (!lastMsg || lastMsg.role !== 'signer' || lastMsg.done || now - lastMsg.at > GROUP_WINDOW_MS) {
      const node = newMessage('signer');
      node.querySelector('.who').after(el('span', 'tag-lang', settings.signLanguage.toUpperCase()));
      lastMsg = { role: 'signer', node, words: [], spoken: [], at: now };
    }
    lastMsg.words.push(word);
    lastMsg.spoken.push(spoken);
    lastMsg.at = now;
    const words = E.sentenceWords(lastMsg.words);
    lastMsg.node.querySelector('.msg-text').textContent = words.join(' ');
    // Show what was said aloud when it differs (another language).
    const said = lastMsg.spoken.join(' ');
    let sub = lastMsg.node.querySelector('.msg-sub');
    if (said.toLowerCase() !== words.join(' ').toLowerCase()) {
      if (!sub) {
        sub = el('p', 'msg-sub');
        lastMsg.node.append(sub);
      }
      sub.textContent = said;
    }
    scrollToEnd();
  }

  // A hand shape that turned out to be the start of a moving sign.
  function retractWord(word) {
    if (!lastMsg || lastMsg.role !== 'signer' || lastMsg.done) return false;
    if (lastMsg.words[lastMsg.words.length - 1] !== word) return false;
    lastMsg.words.pop();
    lastMsg.spoken.pop();
    lastMsg.node.querySelector('.msg-text').textContent = lastMsg.words.join(' ');
    return true;
  }

  function addSpeech(text, how) {
    const node = newMessage('speaker', how);
    node.querySelector('.msg-text').textContent = text;
    lastMsg = { role: 'speaker', node, at: Date.now() };
    scrollToEnd();
  }

  // Quick phrases: one tap says a common line in the hearing person's language.
  const phrasesBtn = $('talk-phrases-btn');
  const phrasesBar = $('talk-phrases');
  window.EchoPhrases.mount(phrasesBar, {
    lang: translationCode,
    onSay(text, spoken, how) {
      const node = newMessage('signer', how);
      node.querySelector('.msg-text').textContent = text;
      if (spoken !== text) {
        const sub = el('p', 'msg-sub', spoken);
        sub.dir = 'auto';
        node.append(sub);
      }
      lastMsg = { role: 'signer', node, words: [], spoken: [], at: Date.now(), done: true };
      E.speech.speak(spoken, settings.hearingLang);
      scrollToEnd();
    },
  });
  phrasesBtn.addEventListener('click', () => {
    const open = phrasesBar.classList.toggle('hidden') === false;
    phrasesBtn.setAttribute('aria-expanded', String(open));
    phrasesBtn.classList.toggle('on', open);
  });

  // Save a copy: plain text, made in this browser. Nothing goes to a server.
  function conversationText() {
    const lines = [`Echo conversation, ${new Date().toLocaleString()}`, ''];
    for (const li of thread.querySelectorAll('.msg')) {
      const meta = li.querySelector('.msg-meta');
      const who = (meta.querySelector('.who') || {}).textContent || '';
      const lang = (meta.querySelector('.tag-lang') || {}).textContent;
      const time = meta.textContent.split('·').pop().trim();
      lines.push(`[${time}] ${who}${lang ? ` (${lang})` : ''}: ${li.querySelector('.msg-text').textContent}`);
      const sub = li.querySelector('.msg-sub');
      if (sub && sub.textContent) lines.push(`        said aloud: ${sub.textContent}`);
    }
    return lines.join('\n') + '\n';
  }

  $('save-convo-btn').addEventListener('click', async () => {
    if (!thread.querySelector('.msg')) {
      showToast('Nothing to save yet.');
      return;
    }
    const text = conversationText();
    const d = new Date();
    const pad = (v) => String(v).padStart(2, '0');
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
    const name = `echo-conversation-${stamp}.txt`;
    const file = typeof File === 'function' ? new File([text], name, { type: 'text/plain' }) : null;
    if (file && navigator.canShare && navigator.canShare({ files: [file] }) && matchMedia('(pointer: coarse)').matches) {
      try {
        await navigator.share({ files: [file], title: 'Echo conversation' });
        return;
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      }
    }
    const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
    const a = el('a');
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast('Saved a copy to your downloads.');
  });

  $('clear-convo-btn').addEventListener('click', () => {
    thread.replaceChildren();
    lastMsg = null;
    threadEmpty.classList.remove('hidden');
  });

  const sizes = ['size-0', 'size-1', 'size-2'];
  const applySize = () => {
    sizes.forEach((c) => thread.classList.remove(c));
    thread.classList.add(sizes[settings.captionSize] || 'size-1');
    interimEl.dataset.size = String(settings.captionSize);
  };
  if (![0, 1, 2].includes(settings.captionSize)) settings.captionSize = 1;
  applySize();
  $('text-size-btn').addEventListener('click', () => {
    settings.captionSize = (settings.captionSize + 1) % 3;
    E.saveSettings(settings);
    applySize();
  });

  // ---------------------------------------------------------------------
  // Speech → captions
  // ---------------------------------------------------------------------
  const speechLabel = () => {
    const opt = hearingSelect.options[hearingSelect.selectedIndex];
    return `Said · ${(opt ? opt.textContent.split('·').pop() : '').trim()}`;
  };

  const listener = E.speech.createListener({
    lang: settings.hearingLang,
    onInterim: (t) => {
      interimEl.textContent = t;
      interimEl.classList.toggle('on', !!t);
    },
    onFinal: (t) => {
      interimEl.textContent = '';
      interimEl.classList.remove('on');
      addSpeech(t.charAt(0).toUpperCase() + t.slice(1), speechLabel());
    },
    onState: (state) => {
      if (state === 'denied') {
        setMic('off');
        showToast('Microphone access was blocked. Allow it in your browser’s site settings, or type instead.', 'error');
      } else if (state === 'network') {
        showToast('Live captions need an internet connection in this browser.', 'error');
      } else if (state === 'off') {
        setMic('off');
      }
    },
  });

  function setMic(state) {
    micBtn.dataset.state = state;
    micBtn.setAttribute('aria-pressed', String(state !== 'off'));
    micLabel.textContent = state === 'listening' ? 'Listening' : state === 'paused' ? 'Echo is speaking' : 'Tap to talk';
  }
  setMic('off');

  if (!listener) {
    micBtn.disabled = true;
    micLabel.textContent = 'Type below';
    micNote.textContent = 'This browser can’t turn speech into captions. Use Chrome, Edge or Safari, or type replies.';
    micNote.classList.add('warn');
  }

  micBtn.addEventListener('click', () => {
    if (!listener) return;
    if (listener.active) {
      listener.stop();
      setMic('off');
    } else {
      listener.start();
      setMic('listening');
    }
  });

  // Don't caption Echo's own voice.
  let resumeTimer = null;
  E.speech.onSpeakingChange((isSpeaking) => {
    if (!listener || !listener.active) return;
    clearTimeout(resumeTimer);
    if (isSpeaking) {
      listener.pause();
      setMic('paused');
    } else {
      resumeTimer = setTimeout(() => {
        listener.resume();
        if (listener.active) setMic('listening');
      }, 350);
    }
  });

  hearingSelect.addEventListener('change', () => {
    settings.hearingLang = hearingSelect.value;
    E.saveSettings(settings);
    signStream.sendSettings();
    if (listener) listener.setLang(settings.hearingLang);
  });

  $('reply-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('reply-input');
    const text = input.value.trim();
    if (!text) return;
    addSpeech(text, 'Typed');
    input.value = '';
  });

  // ---------------------------------------------------------------------
  // Camera
  // ---------------------------------------------------------------------
  // Front camera when the signer holds the phone; the back camera when the
  // hearing person holds it and points it at the signer.
  let facing = 'user';
  const flipBtn = $('talk-flip-btn');

  const openCamera = (mode) => navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: mode },
    audio: false,
  });

  async function showStream(next, wanted) {
    stream = next;
    // Mirror only the front camera (devices that don't say which camera it is: as asked).
    const track = stream.getVideoTracks()[0];
    const actual = (track && track.getSettings && track.getSettings().facingMode) || wanted;
    video.dataset.facing = actual === 'environment' ? 'environment' : 'user';
    video.srcObject = stream;
    await video.play();
  }

  async function startCamera() {
    try {
      await showStream(await openCamera(facing), facing);
      placeholder.classList.add('hidden');
      camBtn.classList.remove('hidden');
      handsChip.classList.remove('hidden');
      camChip.innerHTML = '<span class="dot live"></span>Live';
      signStream.start();
      coachBtn.classList.remove('hidden');
      coach.start();
      E.keepAwake(true);
      E.hasSeveralCameras().then((several) => flipBtn.classList.toggle('hidden', !several || !stream));
    } catch (err) {
      const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
      showToast(denied ? 'Camera access was blocked. Allow it in your browser’s site settings.' : 'No camera found.', 'error');
    }
  }

  async function flipCamera() {
    if (!stream) return;
    const next = facing === 'user' ? 'environment' : 'user';
    flipBtn.disabled = true;
    // Most phones open one camera at a time: close this one first.
    signStream.stop();
    stream.getTracks().forEach((t) => t.stop());
    try {
      await showStream(await openCamera({ exact: next }), next);
      facing = next;
      showToast(next === 'environment' ? 'Back camera: point it at the person signing.' : 'Front camera.', 'info');
    } catch (_) {
      try {
        await showStream(await openCamera(facing), facing);
        showToast('This device has no other camera to switch to.', 'error');
      } catch (__) {
        flipBtn.disabled = false;
        stopCamera();
        return;
      }
    }
    flipBtn.disabled = false;
    signStream.start();
  }

  function stopCamera() {
    signStream.stop();
    coach.stop();
    coachBtn.classList.add('hidden');
    flipBtn.classList.add('hidden');
    E.keepAwake(false);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    placeholder.classList.remove('hidden');
    camBtn.classList.add('hidden');
    handsChip.classList.add('hidden');
    camChip.innerHTML = '<span class="dot"></span>Camera off';
    nowBox.classList.add('empty');
  }

  $('talk-start-btn').addEventListener('click', startCamera);
  coachBtn.addEventListener('click', () => coach.start(true));
  const teachOptions = {
    getStream: () => signStream,
    video,
    ensureCamera: async () => {
      if (!stream) await startCamera();
      return !!stream;
    },
  };
  $('talk-teach-btn').addEventListener('click', () => window.EchoTeach.open(teachOptions));
  // "Not right? It was…": fixes the conversation and teaches Echo this person's version.
  let lastOfferAt = 0;
  const fixBar = window.EchoTeach.mountFixBar($('talk-fix-bar'), Object.assign({}, teachOptions, {
    onFixed(label, wrong) {
      const right = formatSign(label);
      // Fix the word in the message being written; a finished sentence stays as it was said.
      if (!wrong || retractWord(formatSign(wrong))) addSignWord(right, right);
      showNow(right);
      if (speakToggle.checked) E.speech.speak(right, settings.hearingLang);
    },
  }));
  camBtn.addEventListener('click', stopCamera);
  flipBtn.addEventListener('click', flipCamera);
  E.mountPlaceholderHand('talk-placeholder-hand', 'hello');

  // Simulated signs for demos on servers with simulation enabled (#demo).
  E.healthPromise.then((h) => {
    if (h.simulation_enabled && location.hash === '#demo') {
      let n = 0;
      const tick = () => {
        signStream.simulate();
        if ((n += 1) < 4) setTimeout(tick, 1500);
      };
      tick();
    }
  });

  signStream.connect();
})();
