/* Teach Echo: show Echo a sign of your own (your name, a place, a word it doesn't know) a few
   times and it recognises that sign from then on.  Only the sign model's "fingerprint" of each
   take is kept, in this browser.  Used by the Translator and Talk pages. */
(() => {
  'use strict';

  const E = window.Echo;
  const { el, formatSign, showToast } = E;
  const TAKES = 3;
  const MAX_MS = 6000; // longest take
  const MIN_MS = 1200; // shortest take
  const HANDS_DOWN_MS = 700; // hands gone this long after signing = the sign is over
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  let sheet = null;

  function cleanWord(value) {
    return String(value || '').trim().replace(/\s+/g, ' ').slice(0, 30);
  }

  // Wait until hand tracking in the browser is running and frames are coming through
  // (the first frames after the camera starts can take a few seconds on a phone).
  async function waitForDevice(stream, ms = 20000) {
    const end = Date.now() + ms;
    while (Date.now() < end) {
      if (stream.mode === 'failed' || stream.mode === 'server') return false;
      if (stream.mode === 'device' && stream.lastTracked && performance.now() - stream.lastTracked < 700) return true;
      await sleep(150);
    }
    return false;
  }

  /** List of taught signs with a remove button each.  Returns a render() function. */
  function mountList(container, getStream, onChange) {
    function render() {
      container.replaceChildren();
      const items = E.loadPersonal();
      if (!items.length) {
        container.append(el('div', 'muted my-signs-empty', 'No signs of your own yet.'));
        return;
      }
      items.forEach((item) => {
        const row = el('div', 'my-sign');
        const name = el('span', 'my-sign-name', formatSign(item.label));
        const n = item.embeddings.length;
        const meta = el('span', 'my-sign-meta mono', `${item.language.toUpperCase()} · ${n} take${n === 1 ? '' : 's'}`);
        if (n < 2) meta.textContent += ' · needs 1 more';
        const remove = el('button', 'my-sign-x', '✕');
        remove.type = 'button';
        remove.title = `Forget “${formatSign(item.label)}”`;
        remove.setAttribute('aria-label', remove.title);
        remove.addEventListener('click', () => {
          getStream().forget(item.label, item.language);
          render();
          if (onChange) onChange();
        });
        row.append(name, meta, remove);
        container.append(row);
      });
    }
    render();
    return render;
  }

  function build() {
    const overlay = el('div', 'modal-overlay teach-overlay');
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-labelledby', 'teach-title');
    const modal = el('div', 'modal teach-modal');

    const head = el('div', 'card-head');
    const title = el('h3', '', 'Teach Echo a sign');
    title.id = 'teach-title';
    const close = el('button', 'btn btn-quiet btn-sm', 'Close');
    close.type = 'button';
    head.append(title, close);

    const intro = el('p', 'muted teach-intro',
      'Your name, a place, a word Echo doesn’t know yet. Type it, then sign it three times. ' +
      'Echo keeps only a fingerprint of each take, in this browser.');

    const word = el('input', 'field teach-word');
    word.type = 'text';
    word.maxLength = 30;
    word.placeholder = 'Word or name, e.g. Yuvraj';
    word.autocomplete = 'off';
    word.setAttribute('aria-label', 'Word to teach');

    const dots = el('div', 'teach-dots');
    dots.setAttribute('aria-hidden', 'true');
    const dotEls = Array.from({ length: TAKES }, () => dots.appendChild(el('span', 'teach-dot')));

    const preview = el('div', 'teach-preview');
    const pv = preview.appendChild(el('video'));
    pv.muted = true;
    pv.playsInline = true;
    pv.setAttribute('playsinline', '');
    pv.setAttribute('aria-hidden', 'true');

    const stage = el('div', 'teach-stage');
    const big = el('div', 'teach-big', 'Ready');
    const msg = el('div', 'teach-msg', 'Press Record, wait for the count, then sign once and lower your hands.');
    msg.setAttribute('aria-live', 'polite');
    const bar = el('div', 'teach-bar');
    const fill = bar.appendChild(el('span'));
    const hands = el('span', 'chip teach-hands', 'No hands');
    preview.append(hands);
    stage.append(preview, big, msg, bar);

    const actions = el('div', 'modal-actions');
    const done = el('button', 'btn btn-quiet', 'Done');
    done.type = 'button';
    const record = el('button', 'btn btn-signal', 'Record take 1');
    record.type = 'button';
    actions.append(done, record);

    const listHead = el('div', 'card-title teach-list-title', 'Your signs');
    const list = el('div', 'my-signs');

    modal.append(head, intro, word, dots, stage, actions, listHead, list);
    overlay.append(modal);
    document.body.append(overlay);

    const state = { opts: null, label: '', takes: 0, busy: false, cancelled: false, renderList: null };

    function setTakes(n) {
      state.takes = n;
      dotEls.forEach((d, i) => d.classList.toggle('on', i < n));
      record.textContent = n >= TAKES ? 'Record another take' : `Record take ${n + 1}`;
    }

    function setStage(text, note, kind = '') {
      big.textContent = text;
      if (note !== undefined) msg.textContent = note;
      stage.className = `teach-stage ${kind}`.trim();
    }

    function setHands(seen) {
      hands.textContent = seen ? 'Hands found' : 'No hands';
      hands.className = seen ? 'chip ok teach-hands' : 'chip teach-hands';
    }

    // The sheet covers the page's camera, so show the same camera inside it.
    function showPreview() {
      const src = state.opts && state.opts.video && state.opts.video.srcObject;
      if (src && pv.srcObject !== src) {
        pv.srcObject = src;
        pv.play().catch(() => {});
      }
      preview.classList.toggle('on', !!src);
    }

    function changed() {
      state.renderList();
      if (state.opts && state.opts.onChange) state.opts.onChange();
    }

    word.addEventListener('input', () => {
      const w = cleanWord(word.value);
      if (w.toLowerCase() !== state.label.toLowerCase()) {
        state.label = w;
        setTakes(0);
        setStage('Ready', 'Press Record, wait for the count, then sign once and lower your hands.');
      }
    });
    word.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') record.click();
    });

    async function take() {
      const opts = state.opts;
      const stream = opts.getStream();
      const label = cleanWord(word.value);
      if (!label) {
        word.focus();
        setStage('Name it first', 'Type the word or name you’re about to sign.', 'warn');
        return;
      }
      state.busy = true;
      state.cancelled = false;
      record.disabled = true;
      word.disabled = true;
      fill.style.width = '0%';
      try {
        setStage('…', 'Starting the camera…');
        const wasOn = !!(opts.video && opts.video.srcObject);
        if (!(await opts.ensureCamera())) throw new Error('Echo needs the camera to learn a sign.');
        showPreview();
        setStage('…', 'Getting hand tracking ready…');
        if (!(await waitForDevice(stream))) {
          throw new Error('Teaching needs hand tracking in the browser, which isn’t running here. Try the latest Chrome.');
        }
        if (!wasOn) await sleep(800); // let the first tracked frames settle
        for (const n of ['3', '2', '1']) {
          if (state.cancelled) return;
          setStage(n, `Get ready to sign “${formatSign(label)}”.`, 'count');
          await sleep(650);
        }
        if (state.cancelled) return;
        // The take ends when the hands come down after signing (or after MAX_MS).
        let seen = 0;
        let lastSeen = 0;
        const started = await stream.teachStart(label, (p) => {
          if (p.landmarks_found) {
            seen += 1;
            lastSeen = performance.now();
          }
          setHands(p.landmarks_found);
        });
        if (started.status !== 'recording') throw new Error(started.detail || 'Echo couldn’t start recording.');
        setStage('Sign now', `Sign “${formatSign(label)}” once, then lower your hands.`, 'rec');
        const t0 = performance.now();
        for (;;) {
          if (state.cancelled) return;
          const now = performance.now();
          const t = now - t0;
          if (t >= MAX_MS || (seen >= 2 && t >= MIN_MS && now - lastSeen >= HANDS_DOWN_MS)) break;
          fill.style.width = `${Math.min(100, (t / MAX_MS) * 100)}%`;
          await sleep(50);
        }
        fill.style.width = '100%';
        setStage('…', 'Learning…');
        const reply = await stream.teachStop();
        setHands(false);
        if (reply.status === 'done') {
          const item = E.rememberTaught(reply);
          state.label = reply.label;
          setTakes(Math.min(TAKES, state.takes + 1));
          const n = item.embeddings.length;
          if (n >= TAKES) {
            setStage('Learned', `Echo knows “${formatSign(reply.label)}” now. Close this and sign it.`, 'ok');
          } else if (n >= 2) {
            setStage(`Take ${n} saved`, `Echo can recognise “${formatSign(reply.label)}” now. One more take makes it surer.`, 'ok');
          } else {
            setStage('Take 1 saved', 'Good. Now do it again, the same way.', 'ok');
          }
          changed();
        } else if (reply.status === 'no_sign') {
          setStage('Try again', seen < 2
            ? 'Echo couldn’t see your hands. Step back so both hands are in the picture.'
            : 'Echo didn’t catch a clear sign. Start with your hands down, sign once, then lower them.', 'warn');
        } else if (reply.status === 'unavailable') {
          setStage('Not available', 'This sign language’s model can’t learn new signs yet.', 'warn');
        } else {
          setStage('Try again', reply.detail || 'Something went wrong. Try again.', 'warn');
        }
      } catch (err) {
        if (state.cancelled) return;
        setStage('Can’t record', (err && err.message) || 'Something went wrong. Try again.', 'warn');
      } finally {
        state.busy = false;
        record.disabled = false;
        word.disabled = false;
        fill.style.width = '0%';
      }
    }

    record.addEventListener('click', () => {
      if (!state.busy) take();
    });

    function hide() {
      if (state.busy) {
        state.cancelled = true;
        state.opts.getStream().teachCancel();
      }
      overlay.classList.remove('active');
      pv.srcObject = null;
      preview.classList.remove('on');
      document.removeEventListener('keydown', onKey);
      if (state.takes > 0 && state.label) showToast(`Try signing “${formatSign(state.label)}” now.`, 'success');
    }
    function onKey(e) {
      if (e.key === 'Escape') hide();
    }
    close.addEventListener('click', hide);
    done.addEventListener('click', hide);
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) hide();
    });

    return {
      show(opts) {
        state.opts = opts;
        state.renderList = mountList(list, opts.getStream, opts.onChange);
        state.label = cleanWord(word.value);
        setTakes(0);
        setHands(false);
        setStage('Ready', 'Press Record, wait for the count, then sign once and lower your hands.');
        showPreview();
        overlay.classList.add('active');
        document.addEventListener('keydown', onKey);
        setTimeout(() => word.focus(), 50);
      },
    };
  }

  /**
   * The "Not right? It was…" bar under the camera.  offer(wrong, labels) shows the guesses for
   * the last sign (wrong = what Echo said, or '' when it missed one); a tap teaches Echo this
   * person's version of that sign.  opts as for open(), plus onFixed(label, wrong).
   */
  function mountFixBar(container, opts) {
    let timer = null;
    function clear() {
      clearTimeout(timer);
      container.classList.add('hidden');
      container.replaceChildren();
    }
    async function fix(label, wrong, buttons) {
      buttons.forEach((b) => (b.disabled = true));
      try {
        const reply = await opts.getStream().correct(label, wrong);
        if (reply.status === 'done') {
          E.rememberTaught(reply);
          clear();
          showToast(`Thanks. Echo will read your sign as “${formatSign(reply.label)}” from now on.`, 'success');
          if (opts.onFixed) opts.onFixed(reply.label, wrong);
          if (opts.onChange) opts.onChange();
        } else if (reply.status === 'no_sign') {
          clear();
          showToast('Sign it once more, then tap the right word.', 'info');
        } else {
          throw new Error(reply.detail || 'Couldn’t save that.');
        }
      } catch (err) {
        buttons.forEach((b) => (b.disabled = false));
        showToast((err && err.message) || 'Couldn’t save that.', 'error');
      }
    }
    function offer(wrong, labels) {
      const options = [...new Set(labels)].filter((l) => l && l !== wrong && !/^__/.test(l)).slice(0, 3);
      if (!options.length) return clear();
      container.replaceChildren();
      container.append(el('span', 'fix-q', wrong ? `Not “${formatSign(wrong)}”? It was:` : 'Missed a sign? Was it:'));
      const buttons = [];
      options.forEach((label) => {
        const b = el('button', 'fix-chip', formatSign(label));
        b.type = 'button';
        b.addEventListener('click', () => fix(label, wrong, buttons));
        buttons.push(b);
      });
      const other = el('button', 'fix-chip fix-other', 'Something else…');
      other.type = 'button';
      other.addEventListener('click', () => {
        clear();
        open(opts);
      });
      buttons.push(other);
      container.append(...buttons);
      container.classList.remove('hidden');
      clearTimeout(timer);
      timer = setTimeout(clear, 15000);
    }
    return { offer, clear };
  }

  /**
   * open({ getStream, ensureCamera, onChange })
   *   getStream()     the page's sign stream (from Echo.createSignStream)
   *   ensureCamera()  starts the camera if it is off; resolves true when it is on
   *   onChange()      called when the visitor's signs change
   */
  function open(opts) {
    if (!sheet) sheet = build();
    sheet.show(opts);
  }

  window.EchoTeach = { open, mountList, mountFixBar };
})();
