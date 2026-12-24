/* Hand, body and face tracking (MediaPipe) turned into Echo's 189-number landmark vector.
   Shared by the page (fallback) and the tracking worker (track-worker.js), which keeps this work off
   the page's main thread so scrolling and taps stay smooth on phones. */
(function (root) {
  'use strict';

  /** cfg: { MP_BASE, MP_VER, forceCPU, POSE_IDX, FACE_IDX, FACE_CHANNELS } → { delegate, handTracker, detect(image, ts) } */
  root.EchoBuildTracker = async function buildTracker(cfg) {
    const { MP_BASE, MP_VER, forceCPU, POSE_IDX, FACE_IDX, FACE_CHANNELS } = cfg;
    if (typeof WebAssembly !== 'object') throw new Error('WebAssembly unavailable');
    const mp = await import(`${MP_BASE}/vision_bundle.mjs?v=${MP_VER}`);
    const fileset = {
      wasmLoaderPath: `${MP_BASE}/vision_wasm_internal.js?v=${MP_VER}`,
      wasmBinaryPath: `${MP_BASE}/vision_wasm_internal.wasm?v=${MP_VER}`,
    };
    const options = (delegate) => ({
      baseOptions: { modelAssetPath: `${MP_BASE}/holistic_landmarker.task?v=${MP_VER}`, delegate },
      runningMode: 'VIDEO',
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minHandLandmarksConfidence: 0.5,
      outputFaceBlendshapes: true,
    });
    let landmarker;
    let delegate = forceCPU ? 'CPU' : 'GPU';
    try {
      landmarker = await mp.HolisticLandmarker.createFromOptions(fileset, options(delegate));
    } catch (err) {
      if (delegate === 'CPU') throw err;
      delegate = 'CPU';
      landmarker = await mp.HolisticLandmarker.createFromOptions(fileset, options('CPU'));
    }
    // Holistic looks for hands only around the body it found, so it misses
    // hands when the shoulders are out of view, the person sits close, or a
    // hand moves fast.  A dedicated hand tracker (its own palm detector)
    // fills in whatever hand Holistic missed.
    let hands = null;
    const handOptions = (d) => ({
      baseOptions: { modelAssetPath: `${MP_BASE}/hand_landmarker.task?v=${MP_VER}`, delegate: d },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      hands = await mp.HandLandmarker.createFromOptions(fileset, handOptions(delegate));
    } catch (_) {
      try { hands = await mp.HandLandmarker.createFromOptions(fileset, handOptions('CPU')); } catch (__) { hands = null; }
    }
    const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
    // A wrist the body tracker places inside the picture: a hand may be there.
    const wristInView = (p) => !!p && p.x > 0.02 && p.x < 0.98 && p.y > 0.02 && p.y < 0.98;

    // --- Steadier points -------------------------------------------------
    // One Euro filter (Casiez et al., CHI 2012): smooths jitter strongly
    // while a point is still and hardly at all while it moves fast, so a
    // still hand stops shimmering without making signs lag.
    const MIN_CUTOFF = 1.2; // Hz — lower = steadier when still
    const BETA = 1.5;       // how quickly smoothing backs off with speed
    const D_CUTOFF = 1.0;
    const alpha = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
    const N = 63 * 3;
    const fx = new Float64Array(N);
    const fdx = new Float64Array(N);
    const live = new Uint8Array(63);   // point has a filter state
    let lastT = 0;
    const smooth = (vector, t) => {
      const dt = lastT ? Math.min(0.2, Math.max(1e-3, (t - lastT) / 1000)) : 1 / 30;
      lastT = t;
      const ad = alpha(D_CUTOFF, dt);
      for (let p = 0; p < 63; p += 1) {
        const o = p * 3;
        const present = vector[o] !== 0 || vector[o + 1] !== 0;
        if (!present) { live[p] = 0; continue; }
        if (!live[p]) {
          live[p] = 1;
          for (let c = 0; c < 3; c += 1) { fx[o + c] = vector[o + c]; fdx[o + c] = 0; }
          continue;
        }
        for (let c = 0; c < 3; c += 1) {
          const x = vector[o + c];
          const dx = (x - fx[o + c]) / dt;
          fdx[o + c] += ad * (dx - fdx[o + c]);
          const a = alpha(MIN_CUTOFF + BETA * Math.abs(fdx[o + c]), dt);
          fx[o + c] += a * (x - fx[o + c]);
          vector[o + c] = r5(fx[o + c]);
        }
      }
    };
    // A hand lost for a frame or two is kept where it was, instead of
    // blinking out and back in (the server also bridges short gaps).
    const HOLD_FRAMES = 2;
    const held = [null, null];
    const missed = [0, 0];
    const hold = (k, h) => {
      if (h) { held[k] = h; missed[k] = 0; return h; }
      if (held[k] && missed[k] < HOLD_FRAMES) { missed[k] += 1; return held[k]; }
      held[k] = null;
      return null;
    };
    /** Put hands from the hand tracker into the left/right slots Holistic left empty. */
    const fillHands = (lh, rh, pose, found) => {
      if (!found || !found.landmarks || !found.landmarks.length) return [lh, rh];
      for (let k = 0; k < found.landmarks.length; k += 1) {
        const h = found.landmarks[k];
        if (!h || h.length !== 21) continue;
        const w = h[0];
        // Already tracked by Holistic? (same wrist)
        if ((lh && dist2(lh[0], w) < 0.0025) || (rh && dist2(rh[0], w) < 0.0025)) continue;
        let slot;
        if (lh && !rh) slot = 'right';
        else if (rh && !lh) slot = 'left';
        else if (pose && pose[15] && pose[16]) {
          // Pose 15/16 = the person's left/right wrist.
          slot = dist2(pose[15], w) <= dist2(pose[16], w) ? 'left' : 'right';
        } else {
          // The hand model assumes a mirrored (selfie) image; ours is not
          // mirrored, so its "Left" is the person's right hand.
          const cat = found.handedness && found.handedness[k] && found.handedness[k][0];
          slot = cat && cat.categoryName === 'Left' ? 'right' : 'left';
        }
        if (slot === 'left' && !lh) lh = h;
        else if (slot === 'right' && !rh) rh = h;
      }
      return [lh, rh];
    };

    let lastTs = 0;
    let noBody = 0;
    const r5 = (v) => Math.round(v * 1e5) / 1e5;
    const push = (out, p) => {
      if (p) out.push(r5(p.x), r5(p.y), r5(p.z || 0));
      else out.push(0, 0, 0);
    };

    return {
      delegate,
      handTracker: !!hands,
      /** Track one frame (camera element or ImageBitmap) → { vector[189], points[42], hands } */
      detect(image, at) {
        let ts = at || performance.now();
        if (ts <= lastTs) ts = lastTs + 1;
        lastTs = ts;
        const res = landmarker.detectForVideo(image, ts);
        let lh = res.leftHandLandmarks && res.leftHandLandmarks[0];
        let rh = res.rightHandLandmarks && res.rightHandLandmarks[0];
        const pose = res.poseLandmarks && res.poseLandmarks[0];
        // Ask the hand tracker only when a wrist is in the picture but its
        // hand was missed (or there is no body to go by) — not every frame.
        const missing = (!lh && (!pose || wristInView(pose[15]))) || (!rh && (!pose || wristInView(pose[16])));
        // With no body in view at all, look for a hand only every 3rd frame.
        noBody = pose ? 0 : noBody + 1;
        if (hands && missing && (pose || noBody % 3 === 1)) {
          try {
            [lh, rh] = fillHands(lh, rh, pose, hands.detectForVideo(image, ts));
          } catch (_) { /* keep what Holistic found */ }
        }
        lh = hold(0, lh);
        rh = hold(1, rh);
        const face = res.faceLandmarks && res.faceLandmarks[0];
        const vector = [];
        for (let i = 0; i < 21; i += 1) push(vector, lh && lh[i]);
        for (let i = 0; i < 21; i += 1) push(vector, rh && rh[i]);
        for (const i of POSE_IDX) push(vector, pose && pose[i]);
        for (const i of FACE_IDX) push(vector, face && face[i]);
        smooth(vector, ts);
        const points = [];
        for (let i = 0; i < 42; i += 1) points.push({ x: vector[i * 3], y: vector[i * 3 + 1] });
        let expr = null;
        const shapes = res.faceBlendshapes && res.faceBlendshapes[0];
        if (face && shapes && shapes.categories) {
          const byName = {};
          for (const c of shapes.categories) byName[c.categoryName] = c.score;
          expr = FACE_CHANNELS.map((n) => Math.round((byName[n] || 0) * 1000) / 1000);
        }
        // Hands at (or below) the bottom edge: signs get cut off there.  A wrist
        // the body tracker places below the picture, or a hand touching the edge.
        const lowWrist = (p, h) => !h && !!p && p.y > 0.97 && (p.visibility === undefined || p.visibility > 0.3);
        const lowHand = (h) => !!h && h.some((q) => q.y > 0.97);
        const low = !!pose && (lowWrist(pose[15], lh) || lowWrist(pose[16], rh)) || lowHand(lh) || lowHand(rh);
        return { vector, points, hands: !!(lh || rh), low, face: expr, ts };
      },
    };
  };
})(self);
