/**
 * Echo — review queue for community contributions.
 * The reviewer key is kept in sessionStorage (this tab only).
 */
(() => {
  'use strict';

  const E = window.Echo;
  const { el, formatSign, showToast } = E;
  const $ = (id) => document.getElementById(id);
  const KEY = 'echo_review_token';

  const loginForm = $('review-login');
  const grid = $('review-grid');
  const countPill = $('review-count');
  const players = new Set();

  const token = () => sessionStorage.getItem(KEY) || '';

  async function api(path, method = 'GET') {
    const res = await fetch(path, { method, headers: { Authorization: `Bearer ${token()}` }, cache: 'no-store' });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  }

  function setCount(n) {
    countPill.replaceChildren(el('span', `dot ${n ? 'warn' : 'live'}`), el('span', '', n ? `${n} waiting` : 'All caught up'));
  }

  // Loop a recording's hand points on a canvas.
  function play(canvas, frames) {
    const ctx = canvas.getContext('2d');
    let i = 0;
    let alive = true;
    const W = canvas.width;
    const H = canvas.height;
    const C = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
      [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
    // Points are normalised to a 4:3 camera image; restore true proportions.
    frames = frames.map((f) => f.map(([x, y]) => [x, y * 0.75]));
    // Fit all points of the recording into view.
    const pts = frames.flat().filter(([x, y]) => x || y);
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    // Zoom to the hands, but never so far that small jitter looks huge.
    const span = (lo, hi) => {
      const c = (lo + hi) / 2;
      const half = Math.max((hi - lo) / 2, 0.12);
      return [c - half, c + half];
    };
    const [minX, maxX] = pts.length ? span(Math.min(...xs), Math.max(...xs)) : [0, 1];
    const [minY, maxY] = pts.length ? span(Math.min(...ys), Math.max(...ys)) : [0, 1];
    const s = 0.8 * Math.min(W / (maxX - minX), H / (maxY - minY));
    const ox = (W - s * (maxX - minX)) / 2;
    const oy = (H - s * (maxY - minY)) / 2;
    const X = (x) => W - (ox + (x - minX) * s); // mirrored, like a selfie
    const Y = (y) => oy + (y - minY) * s;

    const draw = () => {
      if (!alive) return;
      const f = frames[i % frames.length];
      ctx.clearRect(0, 0, W, H);
      for (const hand of [f.slice(0, 21), f.slice(21, 42)]) {
        if (!hand.some(([x, y]) => x || y)) continue;
        ctx.strokeStyle = '#ff5b14';
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        for (const [a, b] of C) {
          ctx.beginPath();
          ctx.moveTo(X(hand[a][0]), Y(hand[a][1]));
          ctx.lineTo(X(hand[b][0]), Y(hand[b][1]));
          ctx.stroke();
        }
        ctx.fillStyle = '#fff';
        for (const [x, y] of hand) {
          ctx.beginPath();
          ctx.arc(X(x), Y(y), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      i += 1;
      setTimeout(draw, 160);
    };
    draw();
    return () => {
      alive = false;
    };
  }

  function card(item) {
    const node = el('article', 'card review-card');
    const cv = el('canvas', 'review-canvas');
    cv.width = 320;
    cv.height = 240;
    const head = el('div', 'card-head');
    head.append(el('span', 'card-title review-label', formatSign(item.label)), el('span', 'tag', String(item.language || '').toUpperCase()));
    const when = item.timestamp ? new Date(item.timestamp).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';
    const meta = el('p', 'muted', `${item.contributor ? `by ${item.contributor}` : 'anonymous'} · ${item.num_frames} frames${when ? ` · ${when}` : ''}`);
    meta.style.margin = '8px 0 14px';
    meta.style.fontSize = '13px';
    const actions = el('div', 'review-actions');
    const reject = el('button', 'btn btn-quiet', 'Reject');
    const approve = el('button', 'btn btn-snow', 'Approve');
    actions.append(reject, approve);
    node.append(cv, head, meta);
    const q = item.quality;
    if (q && typeof q.score === 'number') {
      // Automatic checks made when it was recorded (echo/data/quality.py).
      const issues = (q.issues || []).map((i) => i.message).join(' ');
      const check = el('p', `review-check ${q.ok ? (issues ? 'fair' : 'good') : 'poor'}`,
        `Auto-check ${q.score}/100${issues ? ` · ${issues}` : ' · no problems found'}`);
      node.append(check);
    }
    node.append(actions);

    let stop = null;
    api(`/api/review/${encodeURIComponent(item.id)}/preview`).then(({ ok, data }) => {
      if (ok && data.frames && data.frames.length) {
        stop = play(cv, data.frames);
        players.add(stop);
      }
    });

    const decide = async (verb) => {
      approve.disabled = true;
      reject.disabled = true;
      const { ok } = await api(`/api/review/${encodeURIComponent(item.id)}/${verb}`, 'POST');
      if (!ok) {
        approve.disabled = false;
        reject.disabled = false;
        return showToast('That didn’t work. Refresh and try again.', 'error');
      }
      if (stop) stop();
      node.classList.add('gone');
      setTimeout(() => {
        node.remove();
        setCount(grid.children.length);
        if (!grid.children.length) grid.append(el('div', 'empty-state', 'Nothing waiting. New contributions will appear here.'));
      }, 300);
      showToast(verb === 'approve' ? `“${formatSign(item.label)}” is live.` : 'Rejected and deleted.', verb === 'approve' ? 'success' : 'info');
    };
    approve.addEventListener('click', () => decide('approve'));
    reject.addEventListener('click', () => decide('reject'));
    return node;
  }

  async function load() {
    players.forEach((stop) => stop());
    players.clear();
    const { ok, status, data } = await api('/api/review/pending');
    if (!ok) {
      sessionStorage.removeItem(KEY);
      loginForm.classList.remove('hidden');
      grid.classList.add('hidden');
      $('review-refresh').classList.add('hidden');
      $('review-signout').classList.add('hidden');
      if (status === 404) showToast('Review isn’t enabled on this server (no ECHO_ADMIN_TOKEN).', 'error');
      else if (status === 401 && token()) showToast('That key isn’t right.', 'error');
      return;
    }
    loginForm.classList.add('hidden');
    grid.classList.remove('hidden');
    $('review-refresh').classList.remove('hidden');
    $('review-signout').classList.remove('hidden');
    setCount(data.total || 0);
    const items = data.items || [];
    grid.replaceChildren(...(items.length ? items.map(card) : [el('div', 'empty-state', 'Nothing waiting. New contributions will appear here.')]));
  }

  loginForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const value = $('review-token').value.trim();
    if (!value) return;
    sessionStorage.setItem(KEY, value);
    $('review-token').value = '';
    load();
  });
  $('review-refresh').addEventListener('click', load);
  $('review-signout').addEventListener('click', () => {
    sessionStorage.removeItem(KEY);
    location.reload();
  });

  if (token()) load();
})();
