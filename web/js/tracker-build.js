/* Hand, body and face tracking (MediaPipe) turned into Echo's 189-number landmark vector.
   Shared by the page (fallback) and the tracking worker (track-worker.js), which keeps this work off
   the page's main thread so scrolling and taps stay smooth on phones. */
(function (root) {
  'use strict';

  /** Which way to track on this device: 'holistic' (one model for body, face and hands, plus the
   *  hand tracker for hands it misses) or 'split' (separate body, face and hand trackers).
   *  cfg.pipeline overrides; otherwise phones and tablets split, computers use Holistic. */
  root.EchoTrackPipeline = function trackPipeline(want, ua) {
    if (want === 'holistic' || want === 'split') return want;
    return /Android|iPhone|iPad|iPod|Mobi/i.test(ua || '') ? 'split' : 'holistic';
  };

  /** cfg: { MP_BASE, MP_VER, forceCPU, handDelegate?, pipeline?, role?, POSE_IDX, FACE_IDX, FACE_CHANNELS }
   *  role: '' = the whole job; 'body' = body and face only (detect → { pose, face, shapes });
   *  'hands' = hands only, with the body and face from a 'body' tracker running alongside in
   *  another thread, passed to detect(image, ts, body).
   *  → { delegate, handTracker, handDelegate, pipeline, role, detect(image, ts, body?) } */
  root.EchoBuildTracker = async function buildTracker(cfg) {
    const { MP_BASE, MP_VER, forceCPU, POSE_IDX, FACE_IDX, FACE_CHANNELS } = cfg;
    if (typeof WebAssembly !== 'object') throw new Error('WebAssembly unavailable');
    const ua = (root.navigator && root.navigator.userAgent) || '';
    const role = cfg.role === 'body' || cfg.role === 'hands' ? cfg.role : '';
    // On a phone, Holistic was the slow part: it runs four models (body, face, two hands) plus the
    // expression model on every frame, and still misses hands there, so the hand tracker ran as
    // well.  Tracking took 100-200 ms a frame (5-10 frames a second): signs arrived as a few
    // jerky snapshots and the drawn hand trailed the real one.  Split, each tracker does only its
    // own part: the hand tracker finds the hands, the light body model (the one Holistic uses; the
    // points agree to 1-2% of shoulder width) the shoulders and arms, and the face model, run
    // every other frame (a face changes slowly), the face points and expression.  The page runs
    // the hands in one thread and the body and face in another, side by side (roles above).
    const pipeline = role ? 'split' : root.EchoTrackPipeline(cfg.pipeline, ua);
    const mp = await import(`${MP_BASE}/vision_bundle.mjs?v=${MP_VER}`);
    // The big files (the WebAssembly runtime, 15 MB, and the models, 4-14 MB each) come through
    // EchoAssets (asset-cache.js): kept on the device between visits, and fetched compressed where
    // the host has a .gz copy (cfg.gz, the static build).  Without it, by address as before.
    const A = root.EchoAssets;
    const at = (f) => new URL(`${MP_BASE}/${f}?v=${MP_VER}`, root.location.href).href;
    const want = role === 'hands' ? ['hand_landmarker.task']
      : role === 'body' ? ['pose_landmarker_lite.task', 'face_landmarker.task']
        : pipeline === 'split' ? ['pose_landmarker_lite.task', 'face_landmarker.task', 'hand_landmarker.task']
          : ['holistic_landmarker.task', 'hand_landmarker.task'];
    const assets = {};
    let wasmBinaryPath = at('vision_wasm_internal.wasm');
    let blobURL = '';
    if (A) {
      const got = await Promise.all([
        A.objectURL(wasmBinaryPath, { gz: !!cfg.gz, type: 'application/wasm', label: 'tracking' }),
        ...want.map((f) => A.bytes(at(f), { gz: !!cfg.gz, label: f })),
      ]);
      blobURL = wasmBinaryPath = got[0];
      want.forEach((f, i) => { assets[f] = got[i + 1]; });
    }
    const model = (f) => (assets[f] ? { modelAssetBuffer: assets[f] } : { modelAssetPath: at(f) });
    const fileset = {
      wasmLoaderPath: at('vision_wasm_internal.js'),
      wasmBinaryPath,
    };
    const options = (delegate) => ({
      baseOptions: { ...model('holistic_landmarker.task'), delegate },
      runningMode: 'VIDEO',
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minHandLandmarksConfidence: 0.5,
      outputFaceBlendshapes: true,
    });
    const poseOptions = (delegate) => ({
      baseOptions: { ...model('pose_landmarker_lite.task'), delegate },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    const faceOptions = (delegate) => ({
      baseOptions: { ...model('face_landmarker.task'), delegate },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      outputFaceBlendshapes: true,
    });
    let landmarker = null;  // Holistic
    let body = null;        // split: body tracker
    let faceTracker = null; // split: face tracker (optional: without it, no face points)
    let delegate = forceCPU ? 'CPU' : 'GPU';
    if (role !== 'hands') {
      const Main = pipeline === 'split' ? mp.PoseLandmarker : mp.HolisticLandmarker;
      const mainOptions = pipeline === 'split' ? poseOptions : options;
      let main;
      try {
        main = await Main.createFromOptions(fileset, mainOptions(delegate));
      } catch (err) {
        if (delegate === 'CPU') throw err;
        delegate = 'CPU';
        main = await Main.createFromOptions(fileset, mainOptions('CPU'));
      }
      if (pipeline === 'split') {
        body = main;
        try {
          faceTracker = await mp.FaceLandmarker.createFromOptions(fileset, faceOptions(delegate));
        } catch (_) {
          try { faceTracker = await mp.FaceLandmarker.createFromOptions(fileset, faceOptions('CPU')); } catch (__) { faceTracker = null; }
        }
      } else {
        landmarker = main;
      }
    }
    // Holistic looks for hands only around the body it found, so it misses
    // hands when the shoulders are out of view, the person sits close, or a
    // hand moves fast.  A dedicated hand tracker (its own palm detector)
    // fills in whatever hand Holistic missed.  Split, it finds every hand.
    let hands = null;
    const handOptions = (d) => ({
      baseOptions: { ...model('hand_landmarker.task'), delegate: d },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    // On Android phones MediaPipe's GPU mode starts without complaint and then misses hands the
    // CPU mode finds (reported by others; seen in a phone recording where hands in plain view went
    // untracked that the same frames on a computer track).  So there the hand tracker runs on the
    // CPU, and the body and face trackers stay on the GPU for speed.
    // cfg.handDelegate ('CPU' | 'GPU') overrides, for testing on a given phone.
    let handDelegate = cfg.handDelegate === 'CPU' || cfg.handDelegate === 'GPU' ? cfg.handDelegate
      : delegate === 'GPU' && /Android/i.test(ua) ? 'CPU' : delegate;
    if (forceCPU) handDelegate = 'CPU';
    if (role !== 'body') {
      try {
        hands = await mp.HandLandmarker.createFromOptions(fileset, handOptions(handDelegate));
      } catch (_) {
        handDelegate = 'CPU';
        try {
          hands = await mp.HandLandmarker.createFromOptions(fileset, handOptions('CPU'));
        } catch (err) {
          if (pipeline === 'split') throw err; // nothing else would find the hands
          hands = null;
        }
      }
    }
    if (role === 'hands') delegate = handDelegate;
    // Every tracker is built and holds its own copy now: let the downloaded bytes go.
    if (blobURL) URL.revokeObjectURL(blobURL);
    want.forEach((f) => { delete assets[f]; });
    const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
    // A body-tracker wrist worth going by: in the picture and confidently placed.
    const wristSeen = (p) => !!p && p.x > 0.02 && p.x < 0.98 && p.y > 0.02 && p.y < 0.98
      && (p.visibility === undefined || p.visibility > 0.5);
    // Two results for one physical hand: the trackers sometimes find the same hand twice (Holistic
    // in both its left and right slots, or the hand tracker again).  The 21 points of one hand
    // land almost on top of each other, point by point; two real hands, even touching, don't.
    const sameHand = (a, b) => {
      if (!a || !b) return false;
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0, sum = 0;
      for (let i = 0; i < 21; i += 1) {
        const p = a[i];
        x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y);
        sum += Math.sqrt(dist2(p, b[i]));
      }
      const size = Math.max(x1 - x0, y1 - y0, 0.02);
      return sum / 21 < 0.35 * size;
    };
    const box = (h) => {
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
      for (const p of h) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
      return { x0, y0, x1, y1, area: Math.max(x1 - x0, 1e-4) * Math.max(y1 - y0, 1e-4) };
    };
    // A small "hand" lying inside a bigger one: in a curled hand (a C or an O) the palm detector
    // can find a second hand in the fingers.  Two real hands are about the same size, so one
    // much smaller and mostly inside the other is part of it.
    const inside = (small, big) => {
      if (!small || !big) return false;
      const a = box(small), b = box(big);
      if (a.area > 0.4 * b.area) return false;
      const ix = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
      const iy = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
      return ix * iy >= 0.7 * a.area;
    };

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
    const hold = (k, h, other) => {
      if (h) { held[k] = h; missed[k] = 0; return h; }
      // The hand moved to the other slot: don't also keep its old copy here.
      if (held[k] && (sameHand(held[k], other) || inside(held[k], other))) held[k] = null;
      if (held[k] && missed[k] < HOLD_FRAMES) { missed[k] += 1; return held[k]; }
      held[k] = null;
      return null;
    };
    /** Which side a hand is, in order of trust: where it was a moment ago, a confidently placed
     *  body wrist, then the hand model's own guess (cat: its handedness, if any). */
    const sideOf = (h, pose, cat) => {
      if (held[0] && sameHand(held[0], h)) return 'left';
      if (held[1] && sameHand(held[1], h)) return 'right';
      // Pose 15/16 = the person's left/right wrist.
      const l = pose && wristSeen(pose[15]);
      const r = pose && wristSeen(pose[16]);
      if (l && r) return dist2(pose[15], h[0]) <= dist2(pose[16], h[0]) ? 'left' : 'right';
      if (l || r) {
        const w = l ? pose[15] : pose[16];
        const near = dist2(w, h[0]) < 0.04; // within a fifth of the picture
        return (l === near) ? 'left' : 'right';
      }
      // The hand model assumes a mirrored (selfie) image; ours is not mirrored, so its "Left" is
      // the person's right hand.
      if (cat) return cat.categoryName === 'Left' ? 'right' : 'left';
      return 'right';
    };

    /** Put hands from the hand tracker into the slots Holistic left empty; returns [lh, rh, added]. */
    const fillHands = (lh, rh, pose, found) => {
      let added = 0;
      if (!found || !found.landmarks || !found.landmarks.length) return [lh, rh, added];
      for (let k = 0; k < found.landmarks.length; k += 1) {
        const h = found.landmarks[k];
        if (!h || h.length !== 21) continue;
        if (sameHand(h, lh) || sameHand(h, rh)) continue; // a hand we already have
        if (inside(h, lh) || inside(h, rh)) continue;      // a phantom in the fingers of one
        // What we had was the phantom, inside the hand just found: keep the real one instead.
        if (inside(lh, h)) { lh = h; added += 1; continue; }
        if (inside(rh, h)) { rh = h; added += 1; continue; }
        let slot;
        if (lh && !rh) slot = 'right';
        else if (rh && !lh) slot = 'left';
        else slot = sideOf(h, pose, found.handedness && found.handedness[k] && found.handedness[k][0]);
        if (slot === 'left' && !lh) { lh = h; added += 1; }
        else if (slot === 'right' && !rh) { rh = h; added += 1; }
      }
      return [lh, rh, added];
    };

    let lastTs = 0;
    let frameNo = 0;
    let relied = false; // the hand tracker supplied a hand last frame
    let quiet = 0;      // frames in a row with no hand at all
    const r5 = (v) => Math.round(v * 1e5) / 1e5;
    const push = (out, p) => {
      if (p) out.push(r5(p.x), r5(p.y), r5(p.z || 0));
      else out.push(0, 0, 0);
    };

    // Split: the face tracker runs every FACE_EVERY-th frame; in between, its last answer stands.
    const FACE_EVERY = 2;
    let lastFace = null;
    let lastShapes = null;
    let bodyFrames = 0;
    const clock = () => (root.performance ? root.performance.now() : Date.now());
    /** Body and face on one frame (split) → { pose, face, shapes, ms: { pose, face } }. */
    const trackBody = (image, ts) => {
      const t0 = clock();
      const res = body.detectForVideo(image, ts);
      const pose = (res.landmarks && res.landmarks[0]) || null;
      const t1 = clock();
      if (faceTracker && bodyFrames % FACE_EVERY === 0) {
        const f = faceTracker.detectForVideo(image, ts);
        lastFace = (f.faceLandmarks && f.faceLandmarks[0]) || null;
        lastShapes = (f.faceBlendshapes && f.faceBlendshapes[0]) || null;
      }
      bodyFrames += 1;
      return { pose, face: lastFace, shapes: lastShapes, ms: { pose: Math.round(t1 - t0), face: Math.round(clock() - t1) } };
    };
    /** Only what the hands thread needs, to keep the message between threads small. */
    const bodyMessage = (b) => {
      const face = b.face ? {} : null;
      if (face) for (const i of FACE_IDX) if (b.face[i]) face[i] = { x: b.face[i].x, y: b.face[i].y, z: b.face[i].z };
      const shapes = b.shapes && b.shapes.categories
        ? { categories: b.shapes.categories.map((c) => ({ categoryName: c.categoryName, score: c.score })) } : null;
      const pose = b.pose ? b.pose.map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility })) : null;
      return { pose, face, shapes, ms: b.ms };
    };

    return {
      delegate,
      pipeline,
      role,
      handTracker: !!hands,
      handDelegate: hands ? handDelegate : '',
      /** Track one frame (camera element or ImageBitmap) → { vector[189], points[42], hands, ms, stages }.
       *  Role 'body' → { pose, face, shapes, ms }.  given: the body thread's latest answer (role 'hands'). */
      detect(image, at, given) {
        const t0 = clock();
        let ts = at || performance.now();
        if (ts <= lastTs) ts = lastTs + 1;
        lastTs = ts;
        if (role === 'body') {
          const b = bodyMessage(trackBody(image, ts));
          b.total = Math.round(clock() - t0);
          return b;
        }
        frameNo += 1;
        let lh = null;
        let rh = null;
        let pose = null;
        let face = null;
        let shapes = null;
        let ask = false;
        const stages = {};
        if (landmarker) {
          const res = landmarker.detectForVideo(image, ts);
          stages.holistic = Math.round(clock() - t0);
          lh = (res.leftHandLandmarks && res.leftHandLandmarks[0]) || null;
          rh = (res.rightHandLandmarks && res.rightHandLandmarks[0]) || null;
          pose = (res.poseLandmarks && res.poseLandmarks[0]) || null;
          face = (res.faceLandmarks && res.faceLandmarks[0]) || null;
          shapes = (res.faceBlendshapes && res.faceBlendshapes[0]) || null;
          // Holistic put one hand in both slots: keep the side it was on, or the likelier one.
          if (lh && rh && sameHand(lh, rh)) {
            if (sideOf(lh, pose, null) === 'left') rh = null;
            else lh = null;
          } else if (inside(lh, rh)) lh = null;
          else if (inside(rh, lh)) rh = null;
          // Holistic looks for hands only where the body tracker puts the wrists, and with the
          // arms out of view (sitting close, a phone held near) it puts them below the picture,
          // missing a hand in plain sight.  So the hand tracker, with its own palm detector, is
          // asked whenever a hand is missing: every frame while it supplies one or nothing is
          // found, and every 3rd frame for a possible second hand.  After half a second with no
          // hand, every 2nd frame.
          const count = (lh ? 1 : 0) + (rh ? 1 : 0);
          if (hands && count < 2) {
            if (relied) ask = true;
            else if (count === 0) ask = quiet < 15 || frameNo % 2 === 0;
            else ask = frameNo % 3 === 0;
          }
        } else {
          const b = body ? trackBody(image, ts) : given;
          if (b) {
            pose = b.pose || null;
            face = b.face || null;
            shapes = b.shapes || null;
            if (b.ms) Object.assign(stages, b.ms);
          }
          ask = true; // the hand tracker is the only one finding hands
        }
        relied = false;
        if (ask) {
          let found = null;
          const th = clock();
          try {
            found = hands.detectForVideo(image, ts);
            stages.hands = Math.round(clock() - th);
          } catch (err) {
            if (!landmarker) throw err; // split: a hand tracker that fails is a failed frame
            /* Holistic: keep what it found */
          }
          if (found) {
            let added;
            [lh, rh, added] = fillHands(lh, rh, pose, found);
            relied = added > 0;
          }
        }
        const nowL = lh;
        lh = hold(0, lh, rh);
        rh = hold(1, rh, nowL);
        quiet = lh || rh ? 0 : quiet + 1;
        const vector = [];
        for (let i = 0; i < 21; i += 1) push(vector, lh && lh[i]);
        for (let i = 0; i < 21; i += 1) push(vector, rh && rh[i]);
        for (const i of POSE_IDX) push(vector, pose && pose[i]);
        for (const i of FACE_IDX) push(vector, face && face[i]);
        smooth(vector, ts);
        const points = [];
        for (let i = 0; i < 42; i += 1) points.push({ x: vector[i * 3], y: vector[i * 3 + 1] });
        let expr = null;
        if (face && shapes && shapes.categories) {
          const byName = {};
          for (const c of shapes.categories) byName[c.categoryName] = c.score;
          expr = FACE_CHANNELS.map((n) => Math.round((byName[n] || 0) * 1000) / 1000);
        }
        // Hands at (or below) the bottom edge: signs get cut off there.  A hand touching the edge,
        // or, with no hand in view, a wrist the body tracker places below the picture.  With one
        // hand signing, the other resting below the picture is normal, not a reason to move back.
        const lowWrist = (p) => !!p && p.y > 0.97 && (p.visibility === undefined || p.visibility > 0.3);
        const lowHand = (h) => !!h && h.some((q) => q.y > 0.97);
        const low = lowHand(lh) || lowHand(rh) || (!lh && !rh && !!pose && (lowWrist(pose[15]) || lowWrist(pose[16])));
        return { vector, points, hands: !!(lh || rh), low, face: expr, ts, ms: Math.round(clock() - t0), stages };
      },
    };
  };
})(self);
