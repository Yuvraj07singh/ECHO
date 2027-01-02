/**
 * Echo — the app shell on phones.
 *
 * On a phone the app pages get what a native app has: a bottom navigation bar
 * with icons, a "More" sheet for the pages used less often, the page title in a
 * single-row top bar, and bottom sheets instead of centred dialogs. Larger
 * screens keep the top navigation; nothing here changes them.
 *
 * Runs first among the page's scripts (no dependencies), so the phone layout is
 * in place before the page's own code measures anything.
 *
 * Public API (window.EchoShell):
 *   phone()            true while the phone layout is active
 *   openSheet(el)      slide a .sheet up from the bottom
 *   closeSheet()       close the open sheet
 */
(() => {
  'use strict';

  const PHONE = window.matchMedia('(max-width: 760px)');
  const root = document.documentElement;
  root.classList.add('shell');

  const page = document.body.dataset.page || '';
  const path = location.pathname.replace(/\/+$/, '') || '/';

  const svg = (body) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
  const ICON = {
    talk: svg('<path d="M5 4h14a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-7l-5 4v-4H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z"/><path d="M8 9h8M8 12.5h5"/>'),
    translate: svg('<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12M11 11V4.5a1.5 1.5 0 0 1 3 0V12M14 11.5V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-6 6h-.5a6 6 0 0 1-4.9-2.6L3.8 14.6a1.5 1.5 0 0 1 2.4-1.8L8 15"/>'),
    signs: svg('<path d="M5 18.5V5a2 2 0 0 1 2-2h12v14H7a2 2 0 0 0-2 2 2 2 0 0 0 2 2h12"/><path d="M9 7.5h6"/>'),
    more: svg('<circle cx="5.5" cy="12" r="1.3" fill="currentColor"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/><circle cx="18.5" cy="12" r="1.3" fill="currentColor"/>'),
    home: svg('<path d="M4 10.5 12 4l8 6.5V19a1.5 1.5 0 0 1-1.5 1.5H15v-6H9v6H5.5A1.5 1.5 0 0 1 4 19z"/>'),
    contribute: svg('<circle cx="12" cy="12" r="8.5"/><path d="M12 8v8M8 12h8"/>'),
    status: svg('<path d="M3 12h4l3-7 4 14 3-7h4"/>'),
    about: svg('<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5M12 8h.01"/>'),
    install: svg('<rect x="6.5" y="2.5" width="11" height="19" rx="2.5"/><path d="M12 7v7M9 11l3 3 3-3"/>'),
    code: svg('<path d="M9 8l-4 4 4 4M15 8l4 4-4 4"/>'),
    chevron: svg('<path d="M9 6l6 6-6 6"/>'),
    external: svg('<path d="M14 4h6v6M20 4l-9 9M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>'),
  };

  const TITLES = {
    talk: 'Talk',
    translator: 'Translate',
    signs: 'Signs',
    dashboard: 'Status',
    collector: 'Contribute',
    review: 'Review',
  };

  // ---------------------------------------------------------------------
  // Bottom sheets
  // ---------------------------------------------------------------------
  const scrim = document.createElement('div');
  scrim.className = 'sheet-scrim';
  scrim.setAttribute('aria-hidden', 'true');
  document.body.append(scrim);

  let current = null;
  let returnFocus = null;

  const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

  function visibleFocusables(sheet) {
    return Array.from(sheet.querySelectorAll(FOCUSABLE)).filter((n) => n.offsetParent !== null || n === document.activeElement);
  }

  function openSheet(sheet) {
    if (!sheet) return;
    if (current && current !== sheet) closeSheet(true);
    returnFocus = document.activeElement;
    current = sheet;
    sheet.style.transform = '';
    sheet.classList.add('open');
    sheet.removeAttribute('aria-hidden');
    scrim.classList.add('open');
    document.body.classList.add('sheet-open');
    document.querySelectorAll(`[data-sheet-open="${sheet.id}"]`).forEach((b) => b.setAttribute('aria-expanded', 'true'));
    // After the slide starts, so the browser doesn't scroll to the element mid-animation.
    requestAnimationFrame(() => {
      const first = sheet.querySelector('[autofocus]') || visibleFocusables(sheet)[0];
      if (first) first.focus({ preventScroll: true });
    });
    sheet.dispatchEvent(new CustomEvent('sheetopen'));
  }

  function closeSheet(quiet) {
    const sheet = current;
    if (!sheet) return;
    current = null;
    sheet.style.transform = '';
    sheet.classList.remove('open');
    if (isDialog(sheet)) sheet.setAttribute('aria-hidden', 'true');
    scrim.classList.remove('open');
    document.body.classList.remove('sheet-open');
    document.querySelectorAll(`[data-sheet-open="${sheet.id}"]`).forEach((b) => b.setAttribute('aria-expanded', 'false'));
    if (!quiet && returnFocus && document.contains(returnFocus)) returnFocus.focus({ preventScroll: true });
    returnFocus = null;
    sheet.dispatchEvent(new CustomEvent('sheetclose'));
  }

  scrim.addEventListener('click', () => closeSheet());

  document.addEventListener('keydown', (e) => {
    if (!current) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      closeSheet();
      return;
    }
    if (e.key !== 'Tab') return;
    // Keep focus inside the open sheet.
    const items = visibleFocusables(current);
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });

  // Drag a sheet down by its handle to close it.
  function draggable(sheet) {
    const grip = sheet.querySelector('.sheet-head') || sheet;
    let startY = 0;
    let dy = 0;
    let dragging = false;
    grip.addEventListener('pointerdown', (e) => {
      if (!sheet.classList.contains('open') || e.target.closest('button, a, input, select')) return;
      dragging = true;
      startY = e.clientY;
      dy = 0;
      sheet.classList.add('dragging');
      grip.setPointerCapture(e.pointerId);
    });
    grip.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      dy = Math.max(0, e.clientY - startY);
      sheet.style.transform = `translateY(${dy}px)`;
    });
    const end = () => {
      if (!dragging) return;
      dragging = false;
      sheet.classList.remove('dragging');
      if (dy > Math.min(120, sheet.offsetHeight * 0.25)) closeSheet();
      else sheet.style.transform = '';
    };
    grip.addEventListener('pointerup', end);
    grip.addEventListener('pointercancel', end);
  }

  // A sheet on a phone is a modal dialog; the same element on a larger screen
  // may be an ordinary part of the page (Talk's speech options), so the dialog
  // roles follow the layout.
  // Sheets that are part of the page on larger screens (data-sheet-inline,
  // like Talk's speech options) are dialogs only on a phone; the rest (the
  // menus) are always dialogs.
  const isDialog = (sheet) => sheet.dataset.sheetInline === undefined || PHONE.matches;

  function syncSheetRoles() {
    document.querySelectorAll('.sheet').forEach((sheet) => {
      if (isDialog(sheet)) {
        sheet.setAttribute('role', 'dialog');
        sheet.setAttribute('aria-modal', 'true');
        if (!sheet.classList.contains('open')) sheet.setAttribute('aria-hidden', 'true');
      } else {
        sheet.removeAttribute('role');
        sheet.removeAttribute('aria-modal');
        sheet.removeAttribute('aria-hidden');
      }
    });
    if (current && !isDialog(current)) closeSheet(true);
  }

  document.addEventListener('click', (e) => {
    const opener = e.target.closest('[data-sheet-open]');
    if (opener) {
      const sheet = document.getElementById(opener.dataset.sheetOpen);
      if (sheet && sheet === current) closeSheet();
      else openSheet(sheet);
      return;
    }
    if (e.target.closest('[data-sheet-close]')) closeSheet();
  });

  // ---------------------------------------------------------------------
  // Elements that sit somewhere else on a phone (data-phone-move="slot-id")
  // ---------------------------------------------------------------------
  const moves = Array.from(document.querySelectorAll('[data-phone-move]')).map((node) => {
    const marker = document.createComment('phone-move');
    node.before(marker);
    return { node, marker, slot: document.getElementById(node.dataset.phoneMove) };
  });

  function syncMoves() {
    for (const { node, marker, slot } of moves) {
      if (!slot) continue;
      if (PHONE.matches && node.parentNode !== slot) slot.append(node);
      else if (!PHONE.matches && node.previousSibling !== marker) marker.after(node);
    }
  }

  // ---------------------------------------------------------------------
  // Top bar title and bottom navigation (app pages only)
  // ---------------------------------------------------------------------
  const appbar = document.querySelector('.appbar');
  const topNav = document.querySelector('.appbar-left nav');

  if (appbar && document.body.classList.contains('app')) {
    const brand = appbar.querySelector('.brand');
    if (brand && TITLES[page]) {
      const title = document.createElement('span');
      title.className = 'appbar-title';
      title.textContent = TITLES[page];
      brand.after(title);
    }

    const tabs = [
      { href: '/talk', label: 'Talk', icon: ICON.talk },
      { href: '/translator', label: 'Translate', icon: ICON.translate },
      { href: '/signs', label: 'Signs', icon: ICON.signs },
    ];
    const bar = document.createElement('nav');
    bar.className = 'tabbar';
    bar.setAttribute('aria-label', 'App');
    let matched = false;
    for (const t of tabs) {
      const a = document.createElement('a');
      a.className = 'tab';
      a.href = t.href;
      a.innerHTML = `<span class="tab-ind">${t.icon}</span><span class="tab-label">${t.label}</span>`;
      if (path === t.href) {
        a.setAttribute('aria-current', 'page');
        matched = true;
      }
      bar.append(a);
    }
    const moreBtn = document.createElement('button');
    moreBtn.type = 'button';
    moreBtn.className = 'tab';
    moreBtn.dataset.sheetOpen = 'more-sheet';
    moreBtn.setAttribute('aria-haspopup', 'dialog');
    moreBtn.setAttribute('aria-expanded', 'false');
    moreBtn.innerHTML = `<span class="tab-ind">${ICON.more}</span><span class="tab-label">More</span>`;
    if (!matched) moreBtn.classList.add('is-active');
    bar.append(moreBtn);
    document.body.append(bar);

    // "More": the pages that don't earn a tab, and installing the app.
    const sheet = document.createElement('div');
    sheet.className = 'sheet more-sheet';
    sheet.id = 'more-sheet';
    sheet.setAttribute('aria-labelledby', 'more-sheet-title');
    sheet.innerHTML = `
      <div class="sheet-head">
        <span class="sheet-grab" aria-hidden="true"></span>
        <h2 id="more-sheet-title">More</h2>
      </div>
      <ul class="sheet-list"></ul>
      <p class="sheet-foot">Echo is a research prototype, not an interpreter.</p>`;
    const list = sheet.querySelector('.sheet-list');

    const item = (icon, label, sub, attrs) => {
      const li = document.createElement('li');
      const node = document.createElement(attrs.href ? 'a' : 'button');
      node.className = 'sheet-item';
      if (attrs.href) node.href = attrs.href;
      else node.type = 'button';
      if (attrs.external) {
        node.target = '_blank';
        node.rel = 'noopener';
      }
      if (attrs.current) node.setAttribute('aria-current', 'page');
      node.innerHTML = `<span class="sheet-icon">${icon}</span><span class="sheet-text"><b></b><span></span></span>${attrs.href ? `<span class="sheet-chev">${attrs.external ? ICON.external : ICON.chevron}</span>` : ''}`;
      node.querySelector('b').textContent = label;
      node.querySelector('.sheet-text span').textContent = sub;
      if (attrs.onClick) node.addEventListener('click', attrs.onClick);
      li.append(node);
      if (attrs.id) li.id = attrs.id;
      list.append(li);
      return li;
    };

    item(ICON.home, 'Home', 'What Echo is and how it works', { href: '/' });
    const contribute = item(ICON.contribute, 'Contribute', 'Record signs to help Echo learn', {
      href: '/contribute',
      current: path === '/contribute',
    });
    item(ICON.status, 'Status', 'Live server figures', { href: '/status', current: path === '/status' });
    item(ICON.about, 'About', 'Accuracy, privacy and credits', { href: '/about' });
    const install = item(ICON.install, 'Install Echo', 'Open it from your home screen, full screen', {
      id: 'install-item',
      onClick: installApp,
    });
    item(ICON.code, 'Source code', 'github.com/Yuvraj07singh/ECHO', {
      href: 'https://github.com/Yuvraj07singh/ECHO',
      external: true,
    });
    document.body.append(sheet);
    draggable(sheet);

    // Contributing is switched off on some servers (core.js hides its link).
    sheet.addEventListener('sheetopen', () => {
      const link = topNav && topNav.querySelector('a[href="/contribute"]');
      contribute.hidden = Boolean(link && link.classList.contains('hidden'));
      install.hidden = !canInstall();
    });
  }

  // ---------------------------------------------------------------------
  // Site pages (home, about): a menu button and a full-screen menu
  // ---------------------------------------------------------------------
  const siteNav = document.querySelector('.site-nav .wrap');
  let siteHealth = null;
  if (siteNav) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'site-menu-btn';
    btn.dataset.sheetOpen = 'site-menu';
    btn.setAttribute('aria-haspopup', 'dialog');
    btn.setAttribute('aria-expanded', 'false');
    btn.setAttribute('aria-label', 'Menu');
    btn.innerHTML = svg('<path d="M4 8h16M4 16h16"/>');
    siteNav.append(btn);

    const menu = document.createElement('div');
    menu.className = 'sheet site-menu';
    menu.id = 'site-menu';
    menu.setAttribute('aria-label', 'Menu');
    menu.innerHTML = `
      <div class="site-menu-head">
        <a href="/" class="brand" aria-label="Echo home">${document.querySelector('.site-nav .brand svg').outerHTML}Echo</a>
        <button type="button" class="site-menu-close" data-sheet-close aria-label="Close menu">${svg('<path d="M6 6l12 12M18 6L6 18"/>')}</button>
      </div>
      <nav class="site-menu-links" aria-label="Menu"></nav>
      <div class="site-menu-foot">
        <a href="/talk" class="btn btn-ink btn-lg">Start a conversation</a>
        <p>A research prototype. Not a substitute for an interpreter.</p>
      </div>`;
    const links = menu.querySelector('.site-menu-links');
    const pages = [
      ['/talk', 'Talk', 'Sign to speech, speech to captions'],
      ['/translator', 'Translate', 'Signs to text in 12 languages'],
      ['/signs', 'Sign dictionary', 'Watch a sign, then try it'],
      ['/contribute', 'Contribute', 'Help Echo learn more signs'],
      ['/about', 'About', 'Accuracy, privacy and credits'],
      ['/status', 'Status', 'Live server figures'],
    ];
    for (const [href, label, sub] of pages) {
      const a = document.createElement('a');
      a.href = href;
      if (href === '/contribute') a.dataset.requires = 'collector';
      if (path === href) a.setAttribute('aria-current', 'page');
      a.innerHTML = `<span><b></b><small></small></span>${ICON.chevron}`;
      a.querySelector('b').textContent = label;
      a.querySelector('small').textContent = sub;
      links.append(a);
    }
    document.body.append(menu);
    // Same-page links close the menu as they jump.
    menu.addEventListener('click', (e) => {
      if (e.target.closest('a[href^="#"]')) closeSheet(true);
    });
    // Contributing is switched off on some servers. site.js reuses this answer.
    siteHealth = fetch('/api/health', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null);
    siteHealth.then((h) => {
      if (h && h.collector_enabled === false) {
        document.querySelectorAll('[data-requires="collector"]').forEach((n) => n.classList.add('hidden'));
      }
    });
  }

  // ---------------------------------------------------------------------
  // Section bar (About on a phone): mark the section being read
  // ---------------------------------------------------------------------
  const chipRow = document.querySelector('.page-chips');
  if (chipRow && 'IntersectionObserver' in window) {
    const chips = Array.from(chipRow.querySelectorAll('a[href^="#"]'));
    const targets = chips.map((a) => document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
    const mark = (id) => {
      chips.forEach((a) => {
        const on = a.getAttribute('href') === `#${id}`;
        if (on) a.setAttribute('aria-current', 'true');
        else a.removeAttribute('aria-current');
        if (on) chipRow.scrollTo({ left: a.offsetLeft - 20, behavior: 'smooth' });
      });
    };
    const seen = new Map();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => seen.set(e.target.id, e.isIntersecting));
      const first = targets.find((t) => seen.get(t.id));
      if (first) mark(first.id);
    }, { rootMargin: '-120px 0px -55% 0px' });
    targets.forEach((t) => io.observe(t));
  }

  // ---------------------------------------------------------------------
  // Install
  // ---------------------------------------------------------------------
  const standalone = () =>
    window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
  const isIOS = () =>
    /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const canInstall = () => !standalone() && (Boolean(window.EchoInstallPrompt) || isIOS());

  async function installApp() {
    const prompt = window.EchoInstallPrompt;
    if (prompt) {
      closeSheet(true);
      prompt.prompt();
      try {
        await prompt.userChoice;
      } catch (_) {}
      window.EchoInstallPrompt = null;
      return;
    }
    const hint = document.createElement('p');
    hint.className = 'sheet-hint';
    hint.textContent = 'In Safari, tap the Share button, then “Add to Home Screen”.';
    const li = document.getElementById('install-item');
    if (li && !li.querySelector('.sheet-hint')) li.append(hint);
  }

  // Pages with their own sheets declared in the markup.
  // (The site menu fills the screen and scrolls: it closes with its button.)
  document.querySelectorAll('.sheet').forEach((s) => {
    if (s.id !== 'more-sheet' && s.id !== 'site-menu') draggable(s);
  });

  // ---------------------------------------------------------------------
  // Bars that make room: away while a finger scrolls down, back on the way up
  // ---------------------------------------------------------------------
  const TYPED = 'input:not([type]), input[type="text"], input[type="search"], input[type="email"], textarea';
  let lastY = window.scrollY;
  let touchedAt = 0;
  let queued = false;

  function showBars() {
    root.classList.remove('bars-away');
    lastY = window.scrollY;
  }

  function onScroll() {
    queued = false;
    const y = window.scrollY;
    const room = root.scrollHeight - window.innerHeight;
    if (y < 24 || y > room - 24) return showBars(); // either end of the page
    // Only for a finger's scroll (and its glide), not when the page moves itself to a new message.
    if (Math.abs(y - lastY) < 10 || performance.now() - touchedAt > 1500) return;
    root.classList.toggle('bars-away', y > lastY);
    lastY = y;
  }

  window.addEventListener('touchmove', () => { touchedAt = performance.now(); }, { passive: true });
  window.addEventListener('scroll', () => {
    if (!queued && PHONE.matches) {
      queued = true;
      requestAnimationFrame(onScroll);
    }
  }, { passive: true });

  // The on-screen keyboard: the navigation bar steps aside while a text field is in use.
  document.addEventListener('focusin', (e) => {
    if (e.target.matches(TYPED)) root.classList.add('typing');
  });
  document.addEventListener('focusout', () => {
    root.classList.remove('typing');
    showBars();
  });

  // Some browsers draw their bottom bar over the page instead of above it. Lift ours by that much.
  const view = window.visualViewport;
  function liftBars() {
    const hidden = view.scale > 1.01 ? 0 : Math.round(window.innerHeight - view.height - view.offsetTop);
    // More than a bar's height is the keyboard.
    root.style.setProperty('--hidden-b', `${hidden > 0 && hidden < 120 ? hidden : 0}px`);
  }
  if (view) {
    view.addEventListener('resize', liftBars);
    window.addEventListener('resize', liftBars);
    window.addEventListener('load', () => setTimeout(liftBars, 300));
  }

  // Going back to a page the browser kept in memory: without this it returns with its
  // menu still open, and an open menu stops the page from scrolling.
  window.addEventListener('pagehide', () => closeSheet(true));
  window.addEventListener('pageshow', (e) => {
    if (e.persisted) {
      closeSheet(true);
      root.classList.remove('typing');
      showBars();
    }
  });

  function sync() {
    syncMoves();
    syncSheetRoles();
    root.classList.toggle('phone', PHONE.matches);
  }
  sync();
  PHONE.addEventListener('change', sync);

  window.EchoShell = {
    phone: () => PHONE.matches,
    /** Site pages only: the server's /api/health answer (null if unavailable). */
    health: siteHealth,
    openSheet,
    closeSheet,
  };
})();
