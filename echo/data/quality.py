"""
echo.data.quality — automatic checks on a recorded sign
=========================================================

Every recording (community contribution or a person teaching Echo their own
sign) is checked the moment it is saved, so problems can be fixed by simply
recording again — the approach crowdsourced datasets such as ASL Citizen use
to keep quality high without a person checking every clip.

``assess`` returns a 0-100 score, ``ok`` (good enough to train on), and
plain-language issues, each with a fix the signer can act on.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from echo.pipeline.sequence import active_span

__all__ = ["assess", "TRAINABLE_SCORE"]

TRAINABLE_SCORE = 60      # below this a recording is not used for training
_EDGE = 0.015             # a point this close to the picture edge = cut off
_FPS = 30.0


def _hand(frames: np.ndarray, side: int) -> np.ndarray:
    return frames[:, side * 63:(side + 1) * 63].reshape(len(frames), 21, 3)


def _present(h: np.ndarray) -> np.ndarray:
    return np.any(h[:, :, :2] != 0, axis=(1, 2))


def assess(frames: np.ndarray, aspect: float = 0.75, *, model: Any = None,
           label: Optional[str] = None, sentence: bool = False) -> dict[str, Any]:
    """Check one recording of (T, 189) landmark frames.

    ``model`` (a SequenceModel) and ``label`` are optional: when the sign is
    one the model knows, the check also says whether the recording looks like
    that sign (a hint only — regional variants are welcome).
    """
    frames = np.asarray(frames, dtype=np.float32)
    issues: list[dict[str, str]] = []
    stats: dict[str, Any] = {"frames": int(len(frames))}

    def issue(code: str, message: str, fix: str, penalty: int) -> None:
        issues.append({"code": code, "message": message, "fix": fix})
        nonlocal score
        score -= penalty

    score = 100
    if frames.ndim != 2 or frames.shape[1] != 189 or len(frames) == 0:
        return {"score": 0, "ok": False, "issues": [{"code": "empty", "message": "Nothing was recorded.",
                                                      "fix": "Start the camera and record again."}], "stats": stats}

    span = active_span(frames, pad=0)
    if span is None:
        return {"score": 0, "ok": False, "issues": [{"code": "no_hands", "message": "No hands were seen.",
                                                      "fix": "Keep your hands inside the picture while signing."}],
                "stats": stats}
    seg = frames[span[0]:span[1]]
    lh, rh = _hand(seg, 0), _hand(seg, 1)
    lp, rp = _present(lh), _present(rh)
    # Dominant hand: the one seen more.
    dom, dp = (rh, rp) if rp.sum() >= lp.sum() else (lh, lp)
    seconds = len(seg) / _FPS
    seen = float(dp.mean())
    stats.update(active_seconds=round(seconds, 2), hand_visible=round(seen, 2))

    # 1. Length of the sign
    if seconds < 0.3:
        issue("too_short", "The sign was very short.", "Sign at a normal, steady speed.", 30)
    elif seconds > (15.0 if sentence else 6.0):
        issue("too_long", "This is very long." if sentence else "This looks like more than one sign.",
              "Keep a sentence under 15 seconds." if sentence else "Record one sign per take.", 15)

    # 2. The hand stayed tracked
    if seen < 0.6:
        issue("hand_lost", "Echo lost your hand for much of the sign.",
              "Use more light from the front and keep your hand clearly in view.", 30)
    elif seen < 0.85:
        issue("hand_flicker", "Echo lost your hand now and then.",
              "More light from the front helps; avoid a bright window behind you.", 10)

    # 3. Cut off by the edge of the picture
    pts = np.concatenate([lh[lp], rh[rp]]) if (lp.any() or rp.any()) else np.zeros((0, 21, 3))
    if len(pts):
        xy = pts[:, :, :2]
        edge = np.any((xy < _EDGE) | (xy > 1 - _EDGE), axis=(1, 2)).mean()
        stats["at_edge"] = round(float(edge), 2)
        if edge > 0.2:
            issue("cut_off", "Your hand went out of the picture.",
                  "Move back a little so your whole signing space is visible.", 25)

    # 4. Body in view (where the sign is made matters)
    pose = seg[:, 126:159].reshape(len(seg), 11, 3)
    shoulders = np.all(np.any(pose[:, 5:7, :2] != 0, axis=2), axis=1).mean()
    stats["shoulders_visible"] = round(float(shoulders), 2)
    if shoulders < 0.5:
        issue("no_body", "Your shoulders weren't in view.",
              "Sit a little further back so your head and shoulders show.", 15)

    # 5. Movement (wrist speed in palm lengths per second)
    if dp.sum() >= 3:
        w = dom[dp][:, 0, :2] * np.array([1.0, aspect], dtype=np.float32)
        palm = float(np.median(np.linalg.norm(
            (dom[dp][:, 9, :2] - dom[dp][:, 0, :2]) * np.array([1.0, aspect], dtype=np.float32), axis=1))) + 1e-4
        speed = np.linalg.norm(np.diff(w, axis=0), axis=1) * _FPS / palm
        stats["peak_speed"] = round(float(np.percentile(speed, 90)), 2) if len(speed) else 0.0
        if len(speed) and np.percentile(speed, 90) > 40:
            issue("jumpy", "The tracking jumped around.", "Keep a plain background and steady light.", 10)
        stats["moving"] = bool(len(speed) and np.percentile(speed, 90) > 2.0)

    # 6. Does it look like the sign? (hint only)
    if model is not None and label and not sentence:
        from echo.pipeline.sequence import clip_features

        names = {w.lower().replace("_", "").replace(" ", ""): i for i, w in enumerate(model.labels)}
        key = label.lower().replace("_", "").replace(" ", "")
        f = clip_features(seg, aspect, use_face=model.use_face)
        if key in names and f is not None:
            p = model.predict_proba(f)
            rank = int((p > p[names[key]]).sum()) + 1
            stats.update(model_confidence=round(float(p[names[key]]), 3), model_rank=rank)
            if rank > 5:
                issue("unlike_reference", "This differs from how Echo's reference signers make it.",
                      "If that's how you sign it (regional variants are welcome), keep it — a reviewer will "
                      "check. Otherwise compare with the sign on the Signs page.", 10)

    score = int(max(0, min(100, score)))
    blocking = {"no_hands", "hand_lost", "too_short"}
    ok = score >= TRAINABLE_SCORE and not any(i["code"] in blocking for i in issues)
    return {"score": score, "ok": ok, "issues": issues, "stats": stats}
