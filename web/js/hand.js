/**
 * Echo — procedural hand skeleton (MediaPipe 21-point topology)
 * Renders and animates handshapes as SVG for marketing and empty states.
 */
(() => {
  'use strict';

  const BONES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];
  const TIPS = new Set([4, 8, 12, 16, 20]);

  // Palm geometry (wrist at origin, +y is down, units ≈ hand heights)
  const MCP = { index: [-0.075, -0.3], middle: [-0.005, -0.322], ring: [0.06, -0.302], pinky: [0.113, -0.255] };
  const BASE_ANGLE = { index: -0.13, middle: -0.01, ring: 0.1, pinky: 0.23 };
  const LEN = {
    index: [0.13, 0.08, 0.068],
    middle: [0.145, 0.09, 0.072],
    ring: [0.134, 0.083, 0.066],
    pinky: [0.104, 0.066, 0.056],
  };
  const THUMB_CMC = [-0.085, -0.07];
  const FINGERS = ['index', 'middle', 'ring', 'pinky'];
  const START = { index: 5, middle: 9, ring: 13, pinky: 17 };

  // Pose = finger curls (0 open → 1 closed), thumb (0 tucked → 1 out), spread multiplier.
  const POSES = {
    hello: { index: 0, middle: 0, ring: 0, pinky: 0, thumb: 1, spread: 1.35 },
    i_love_you: { index: 0, middle: 1, ring: 1, pinky: 0, thumb: 1, spread: 1.5 },
    peace: { index: 0, middle: 0, ring: 1, pinky: 1, thumb: 0, spread: 2.1 },
    call_me: { index: 1, middle: 1, ring: 1, pinky: 0, thumb: 1, spread: 1.7 },
    one: { index: 0, middle: 1, ring: 1, pinky: 1, thumb: 0, spread: 1 },
    rest: { index: 0.25, middle: 0.2, ring: 0.25, pinky: 0.3, thumb: 0.5, spread: 1 },
  };

  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function fingerPoints(name, curl, spread) {
    const [mx, my] = MCP[name];
    const ang = BASE_ANGLE[name] * spread;
    const dx = Math.sin(ang);
    const dy = -Math.cos(ang);
    const [l1, l2, l3] = LEN[name];
    // extended: straight chain along the finger direction
    const ext = [l1, l1 + l2, l1 + l2 + l3].map((d) => [mx + dx * d, my + dy * d]);
    // curled (palm facing camera): joints fold toward the viewer and over the palm
    const cur = [0.06, 0.035, -0.03].map((d, i) => [mx + dx * d + (i === 2 ? -dx * 0.01 : 0), my + dy * d]);
    return ext.map((p, i) => [lerp(p[0], cur[i][0], curl), lerp(p[1], cur[i][1], curl)]);
  }

  function thumbPoints(out) {
    const [cx, cy] = THUMB_CMC;
    const a = -0.82;
    const dx = Math.sin(a);
    const dy = -Math.cos(a);
    const L = [0.095, 0.075, 0.06];
    const ext = [L[0], L[0] + L[1], L[0] + L[1] + L[2]].map((d) => [cx + dx * d, cy + dy * d]);
    const tucked = [
      [cx + 0.012, cy - 0.075],
      [cx + 0.06, cy - 0.13],
      [cx + 0.11, cy - 0.155],
    ];
    return ext.map((p, i) => [lerp(tucked[i][0], p[0], out), lerp(tucked[i][1], p[1], out)]);
  }

  function solve(pose) {
    const pts = new Array(21);
    pts[0] = [0, 0];
    pts[1] = THUMB_CMC.slice();
    const th = thumbPoints(pose.thumb);
    pts[2] = th[0];
    pts[3] = th[1];
    pts[4] = th[2];
    for (const f of FINGERS) {
      const s = START[f];
      pts[s] = MCP[f].slice();
      const chain = fingerPoints(f, pose[f], pose.spread);
      pts[s + 1] = chain[0];
      pts[s + 2] = chain[1];
      pts[s + 3] = chain[2];
    }
    return pts;
  }

  function mix(a, b, t) {
    const out = {};
    for (const k of Object.keys(a)) out[k] = lerp(a[k], b[k], t);
    return out;
  }

  const NS = 'http://www.w3.org/2000/svg';
  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }

  /**
   * createHand(svg, {cx, cy, scale, color, joint, stroke, brackets, sway})
   * Returns { setPose(name, ms), destroy() }
   */
  function createHand(svg, opts = {}) {
    const o = Object.assign(
      { cx: 500, cy: 800, scale: 900, color: '#ff5b14', joint: '#ffffff', stroke: 5, r: 7, brackets: false, sway: 1, glow: true },
      opts
    );
    // A blur filter redrawn every frame is costly on phones: no glow there.
    if (window.matchMedia('(pointer: coarse)').matches) o.glow = false;
    const uid = Math.random().toString(36).slice(2, 8);
    const defs = el('defs', {}, svg);
    if (o.glow) {
      const f = el('filter', { id: `glow-${uid}`, x: '-50%', y: '-50%', width: '200%', height: '200%' }, defs);
      el('feGaussianBlur', { stdDeviation: o.stroke * 2.2, result: 'b' }, f);
      const m = el('feMerge', {}, f);
      el('feMergeNode', { in: 'b' }, m);
      el('feMergeNode', { in: 'SourceGraphic' }, m);
    }
    const root = el('g', {}, svg);
    const bonesG = el('g', {
      stroke: o.color,
      'stroke-width': o.stroke,
      'stroke-linecap': 'round',
      fill: 'none',
      filter: o.glow ? `url(#glow-${uid})` : '',
      opacity: 0.95,
    }, root);
    const jointsG = el('g', {}, root);
    const bones = BONES.map(() => el('line', {}, bonesG));
    const joints = Array.from({ length: 21 }, (_, i) =>
      el('circle', {
        r: TIPS.has(i) ? o.r * 1.15 : o.r,
        fill: o.joint,
        stroke: TIPS.has(i) ? o.color : 'none',
        'stroke-width': TIPS.has(i) ? o.stroke * 0.6 : 0,
      }, jointsG)
    );
    let bracket = null;
    if (o.brackets) {
      bracket = el('path', { fill: 'none', stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 2, 'stroke-linecap': 'round' }, root);
    }

    let from = Object.assign({}, POSES.rest);
    let to = Object.assign({}, POSES.rest);
    let t0 = performance.now();
    let dur = 1;
    let raf = 0;
    let alive = true;
    const jitterSeed = Array.from({ length: 21 }, () => Math.random() * 1000);

    // Draw only while the hand is on screen (and the tab is open); on phones, at most 30 times a
    // second.  An off-screen hand used to keep redrawing every frame and made scrolling stutter.
    let onScreen = true;
    let lastDraw = 0;
    const minGap = window.matchMedia('(pointer: coarse)').matches ? 32 : 0;
    const wake = () => {
      if (alive && onScreen && !document.hidden && !raf) raf = requestAnimationFrame(frame);
    };
    let io = null;
    if ('IntersectionObserver' in window) {
      io = new IntersectionObserver((entries) => {
        onScreen = entries.some((e) => e.isIntersecting);
        wake();
      });
      io.observe(svg);
    }
    document.addEventListener('visibilitychange', wake);

    function frame() {
      raf = 0;
      if (!alive || !onScreen || document.hidden) return;
      // One clock for everything: rAF timestamps and performance.now() can differ.
      const now = performance.now();
      if (now - lastDraw < minGap) {
        raf = requestAnimationFrame(frame);
        return;
      }
      lastDraw = now;
      const k = Math.max(0, Math.min(1, (now - t0) / dur));
      const pose = mix(from, to, ease(k));
      const pts = solve(pose);
      const time = now / 1000;
      const sway = reduceMotion ? 0 : o.sway;
      const rot = Math.sin(time * 0.7) * 0.035 * sway;
      const ox = Math.sin(time * 0.45) * 8 * sway;
      const oy = Math.cos(time * 0.6) * 5 * sway;
      const cos = Math.cos(rot);
      const sin = Math.sin(rot);
      const P = pts.map(([x, y], i) => {
        const jx = reduceMotion ? 0 : Math.sin(time * 9 + jitterSeed[i]) * 0.9 * sway;
        const jy = reduceMotion ? 0 : Math.cos(time * 8 + jitterSeed[i]) * 0.9 * sway;
        const rx = x * cos - y * sin;
        const ry = x * sin + y * cos;
        return [o.cx + rx * o.scale + ox + jx, o.cy + ry * o.scale + oy + jy];
      });
      BONES.forEach(([a, b], i) => {
        bones[i].setAttribute('x1', P[a][0].toFixed(1));
        bones[i].setAttribute('y1', P[a][1].toFixed(1));
        bones[i].setAttribute('x2', P[b][0].toFixed(1));
        bones[i].setAttribute('y2', P[b][1].toFixed(1));
      });
      P.forEach(([x, y], i) => {
        joints[i].setAttribute('cx', x.toFixed(1));
        joints[i].setAttribute('cy', y.toFixed(1));
      });
      if (bracket) {
        const xs = P.map((p) => p[0]);
        const ys = P.map((p) => p[1]);
        const pad = o.scale * 0.07;
        const x1 = Math.min(...xs) - pad;
        const y1 = Math.min(...ys) - pad;
        const x2 = Math.max(...xs) + pad;
        const y2 = Math.max(...ys) + pad;
        const c = o.scale * 0.06;
        bracket.setAttribute(
          'd',
          `M${x1},${y1 + c}V${y1}H${x1 + c} M${x2 - c},${y1}H${x2}V${y1 + c} ` +
            `M${x2},${y2 - c}V${y2}H${x2 - c} M${x1 + c},${y2}H${x1}V${y2 - c}`
        );
      }
      raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);

    return {
      setPose(name, ms = 700) {
        const now = performance.now();
        const k = Math.max(0, Math.min(1, (now - t0) / dur));
        from = mix(from, to, ease(k));
        to = Object.assign({}, POSES[name] || POSES.rest);
        t0 = now;
        dur = reduceMotion ? 1 : ms;
        wake();
      },
      destroy() {
        alive = false;
        cancelAnimationFrame(raf);
        raf = 0;
        if (io) io.disconnect();
        document.removeEventListener('visibilitychange', wake);
      },
    };
  }

  /** Normalised 21-point landmarks ({x, y} in 0..1, camera space) for a pose. */
  function landmarksFor(name, cx = 0.5, cy = 0.7, scale = 0.6) {
    const pts = solve(POSES[name] || POSES.hello);
    // camera space is mirrored relative to the on-screen preview
    return pts.map(([x, y]) => ({ x: cx - x * scale, y: cy + y * scale }));
  }

  window.EchoHand = { POSES, createHand, landmarksFor };
})();
