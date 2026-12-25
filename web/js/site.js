/**
 * Echo — marketing page interactions
 */
(() => {
  'use strict';

  const SETTINGS_KEY = 'echo_settings_v1';
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function readSettings() {
    try {
      return JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {};
    } catch (_) {
      return {};
    }
  }

  function writeSettings(patch) {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(Object.assign(readSettings(), patch)));
    } catch (_) {}
  }

  // Same formatting as the app: "thank_you" → "Thank you", "ok" → "OK".
  const pretty = (s) => {
    const text = String(s).replace(/_/g, ' ').trim();
    if (text.length <= 1 || /^ok$/i.test(text)) return text.toUpperCase();
    const lower = text.toLowerCase().replace(/\bi\b/g, 'I');
    return lower.charAt(0).toUpperCase() + lower.slice(1);
  };

  // ---------------------------------------------------------------------
  // Scroll reveal
  // ---------------------------------------------------------------------
  const revealEls = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window && !reduceMotion) {
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add('in');
            io.unobserve(e.target);
          }
        }
      },
      { rootMargin: '0px 0px -8% 0px', threshold: 0.12 }
    );
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('in'));
  }

  // ---------------------------------------------------------------------
  // Hero showcase: hand signs, caption translates
  // ---------------------------------------------------------------------
  const SCRIPT = [
    { pose: 'hello', sign: 'Hello', text: 'Hola', lang: 'Spanish', sl: 'ASL' },
    { pose: 'i_love_you', sign: 'I love you', text: "Je t'aime", lang: 'French', sl: 'ASL' },
    { pose: 'peace', sign: 'Peace', text: '平和', lang: 'Japanese', sl: 'ASL' },
    { pose: 'call_me', sign: 'Call me', text: 'मुझे कॉल करें', lang: 'Hindi', sl: 'ISL' },
    { pose: 'hello', sign: 'Hello', text: 'مرحبا', lang: 'Arabic', sl: 'ISL' },
  ];

  const handSvg = document.getElementById('showcase-hand');
  if (handSvg && window.EchoHand) {
    const hand = window.EchoHand.createHand(handSvg, {
      cx: 800, cy: 700, scale: 980, stroke: 6, r: 8, brackets: true,
    });
    const signEl = document.getElementById('showcase-sign');
    const transEl = document.getElementById('showcase-trans');
    const langEl = document.getElementById('showcase-lang');
    let i = 0;

    const swapText = (node, html) => {
      node.classList.add('out');
      setTimeout(() => {
        node.innerHTML = html;
        node.classList.remove('out');
      }, 320);
    };

    const step = () => {
      const s = SCRIPT[i % SCRIPT.length];
      hand.setPose(s.pose, 750);
      // caption follows the hand, like the real product's temporal smoothing
      setTimeout(() => {
        swapText(signEl, s.sign);
        swapText(transEl, `<b></b> · ${s.lang}`);
        setTimeout(() => {
          transEl.querySelector('b').textContent = s.text;
        }, 330);
        langEl.textContent = s.sl;
      }, 520);
      i += 1;
    };
    hand.setPose('rest', 1);
    step();
    if (!reduceMotion) setInterval(step, 3200);
  }

  // Step 1 visual: a smaller tracked hand
  const stepSvg = document.getElementById('step-hand');
  if (stepSvg && window.EchoHand) {
    const h = window.EchoHand.createHand(stepSvg, {
      cx: 200, cy: 200, scale: 300, stroke: 3, r: 4, glow: false, sway: 0.6,
    });
    const seq = ['hello', 'one', 'peace', 'hello'];
    let k = 0;
    h.setPose('hello', 1);
    if (!reduceMotion) setInterval(() => h.setPose(seq[(k += 1) % seq.length], 650), 2400);
  }

  // Step 2 visual: 30 frames filling
  const frames = document.getElementById('frames');
  if (frames) {
    for (let f = 0; f < 30; f += 1) {
      const cell = document.createElement('i');
      cell.style.animationDelay = `${f * 0.06}s`;
      frames.appendChild(cell);
    }
  }

  // Step 3 visual: voice bars
  const wave = document.getElementById('wave');
  if (wave) {
    for (let w = 0; w < 28; w += 1) {
      const bar = document.createElement('i');
      bar.style.animationDelay = `${(Math.sin(w * 0.9) + 1) * 0.35}s`;
      bar.style.animationDuration = `${0.9 + ((w * 37) % 9) / 10}s`;
      wave.appendChild(bar);
    }
  }

  // Teach mock hand
  const teachSvg = document.getElementById('teach-hand');
  if (teachSvg && window.EchoHand) {
    const h = window.EchoHand.createHand(teachSvg, {
      cx: 400, cy: 560, scale: 640, stroke: 5, r: 6.5, brackets: true,
    });
    h.setPose('i_love_you', 1);
  }

  // ---------------------------------------------------------------------
  // Hello cloud
  // ---------------------------------------------------------------------
  const cloud = document.getElementById('hello-cloud');
  const legend = document.getElementById('hello-legend');
  if (cloud) {
    const NAMES = {
      en: 'English', hi: 'Hindi', es: 'Spanish', fr: 'French',
      ja: 'Japanese', de: 'German', ar: 'Arabic', 'zh-CN': 'Chinese',
    };
    const words = Array.from(cloud.children);
    let idx = 0;
    const tick = () => {
      words.forEach((w, n) => {
        w.classList.toggle('on', n === idx);
        w.classList.toggle('accent', n === idx);
      });
      if (legend) legend.textContent = NAMES[words[idx].lang] || '';
      idx = (idx + 1) % words.length;
    };
    tick();
    if (!reduceMotion) setInterval(tick, 1400);
  }

  // ---------------------------------------------------------------------
  // Sign-language picker
  // ---------------------------------------------------------------------
  const cards = Array.from(document.querySelectorAll('.lang-card'));
  const go = document.getElementById('picker-go');

  function choose(lang, persist) {
    cards.forEach((c) => c.setAttribute('aria-checked', String(c.dataset.lang === lang)));
    if (go) go.textContent = `Continue in ${lang.toUpperCase()}`;
    if (persist) writeSettings({ signLanguage: lang });
  }

  cards.forEach((card) => {
    card.addEventListener('click', () => choose(card.dataset.lang, true));
    card.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const next = cards[(cards.indexOf(card) + 1) % cards.length];
        next.focus();
        choose(next.dataset.lang, true);
      }
    });
  });

  choose(readSettings().signLanguage === 'isl' ? 'isl' : 'asl', false);

  // Features the server has switched off (e.g. contributions on the public demo).
  // shell.js has usually asked already.
  const health = (window.EchoShell && window.EchoShell.health)
    || fetch('/api/health', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null));
  health
    .then((h) => {
      if (h && h.collector_enabled === false) {
        document.querySelectorAll('[data-requires="collector"]').forEach((n) => n.classList.add('hidden'));
      }
    })
    .catch(() => {});

  // Live size of the community dataset
  const countEl = document.getElementById('community-count');
  if (countEl) {
    fetch('/api/community/stats')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data || !data.total_recordings) return;
        const isl = (data.languages && data.languages.isl) || { recordings: 0, sign_count: 0 };
        const people = (data.contributors || []).length;
        countEl.innerHTML = '';
        const b = document.createElement('b');
        b.textContent = `${data.total_recordings.toLocaleString()} recordings so far`;
        countEl.append(b, ` · ${isl.recordings.toLocaleString()} in ISL across ${isl.sign_count} signs`);
        if (people) countEl.append(` · ${people} named contributor${people === 1 ? '' : 's'}`);
        countEl.hidden = false;
      })
      .catch(() => {});
  }

  // Real vocabulary from the server
  document.querySelectorAll('[data-vocab]').forEach(async (box) => {
    const lang = box.dataset.vocab;
    try {
      const res = await fetch(`/api/signs?lang=${encodeURIComponent(lang)}`);
      if (!res.ok) return;
      const data = await res.json();
      const signs = (data.signs || []).slice(0, 14);
      box.replaceChildren(
        ...signs.map((s) => {
          const chip = document.createElement('span');
          chip.textContent = pretty(s);
          return chip;
        })
      );
      if ((data.signs || []).length > signs.length) {
        const more = document.createElement('span');
        more.textContent = `+${data.signs.length - signs.length} more`;
        box.appendChild(more);
      }
    } catch (_) {}
  });
})();
