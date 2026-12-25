"""
echo.pipeline.expression — what the face adds to a sign
=======================================================

In ASL and ISL the face is grammar, not decoration:

* raised eyebrows over a sign or phrase  -> a yes/no question
* furrowed eyebrows with a wh-sign        -> a what/where/who/why question
* the face also carries the signer's feeling: happy, sad, surprised, angry

The browser's face tracker reports *blendshape* scores (0..1 per facial
movement).  It sends the channels in :data:`FACE_CHANNELS` with each frame.
People's resting faces differ, so we learn each signer's own neutral face
while they aren't signing and read changes relative to it.

This is a rule-based reader: the cues are well documented in sign-language
linguistics and the blendshape channels measure them directly.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

__all__ = ["FACE_CHANNELS", "ExpressionReader", "WH_SIGNS", "parse_face_vector"]

# Order matters: the browser sends exactly these, in this order.
FACE_CHANNELS = [
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "jawOpen",
    "mouthPucker",
    "cheekPuff",
    "noseSneerLeft",
    "noseSneerRight",
]
_IX = {n: i for i, n in enumerate(FACE_CHANNELS)}

# Signs that make a question a wh-question when the brows are down.
WH_SIGNS = {"what", "where", "who", "why", "when", "how", "which", "how_many", "how_much"}

# How far above the signer's own resting face a cue must rise.
_BROWS_UP = 0.22
_BROWS_DOWN = 0.20
_SMILE = 0.28
_FROWN = 0.12
_EYES_WIDE = 0.20
_JAW = 0.25
_SNEER = 0.15


def parse_face_vector(value: Any) -> np.ndarray | None:
    """Validate the browser's blendshape list; None if absent or malformed."""
    if not isinstance(value, list) or len(value) != len(FACE_CHANNELS):
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return np.clip(arr, 0.0, 1.0)


def _pair(v: np.ndarray, a: str, b: str) -> float:
    return float((v[_IX[a]] + v[_IX[b]]) / 2)


class ExpressionReader:
    """Tracks one signer's face and names the expression over a sign."""

    BASELINE_RATE = 0.03  # how fast the resting face is learned (per idle frame)
    WINDOW = 90  # frames of face kept (~3 s)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._baseline: np.ndarray | None = None
        self._idle_frames = 0
        self._recent: deque[np.ndarray] = deque(maxlen=self.WINDOW)

    @property
    def calibrated(self) -> bool:
        return self._baseline is not None and self._idle_frames >= 10

    def feed(self, face: np.ndarray | None, signing: bool) -> None:
        """Add one frame's blendshapes (None = no face seen)."""
        if face is None:
            return
        if not signing:
            # Learn the resting face (slowly, so a passing smile doesn't stick).
            if self._baseline is None:
                self._baseline = face.copy()
            else:
                self._baseline += self.BASELINE_RATE * (face - self._baseline)
            self._idle_frames += 1
        self._recent.append(face)

    def read(self, frames: int, sign: str = "") -> dict[str, Any] | None:
        """Expression over the last ``frames`` frames (the sign just made).

        Returns ``{"mood": ..., "question": ..., "cues": {...}}`` or None when
        the face wasn't visible.  ``mood`` is one of happy / sad / surprised /
        angry / None; ``question`` is "yesno", "wh" or None.
        """
        if not self._recent:
            return None
        n = max(3, min(frames, len(self._recent)))
        win = np.stack(list(self._recent)[-n:])
        base = self._baseline if self._baseline is not None else np.full(len(FACE_CHANNELS), 0.05, np.float32)
        # A facial cue is held over (part of) the sign: use its strong moments.
        k = max(2, n // 3)
        peak = np.sort(win - base, axis=0)[-k:].mean(axis=0)

        brows_up = max(float(peak[_IX["browInnerUp"]]), _pair(peak, "browOuterUpLeft", "browOuterUpRight"))
        brows_down = _pair(peak, "browDownLeft", "browDownRight")
        smile = _pair(peak, "mouthSmileLeft", "mouthSmileRight")
        frown = _pair(peak, "mouthFrownLeft", "mouthFrownRight")
        eyes_wide = _pair(peak, "eyeWideLeft", "eyeWideRight")
        jaw = float(peak[_IX["jawOpen"]])
        sneer = _pair(peak, "noseSneerLeft", "noseSneerRight")
        squint = _pair(peak, "eyeSquintLeft", "eyeSquintRight")

        mood = None
        if smile >= _SMILE:
            mood = "happy"
        elif brows_up >= _BROWS_UP and eyes_wide >= _EYES_WIDE and jaw >= _JAW:
            mood = "surprised"
        elif frown >= _FROWN and brows_up >= _BROWS_UP * 0.6:
            mood = "sad"  # corners down, inner brows raised
        elif brows_down >= _BROWS_DOWN and (sneer >= _SNEER or squint >= _SNEER) and sign not in WH_SIGNS:
            mood = "angry"

        question = None
        if sign in WH_SIGNS and (brows_down >= _BROWS_DOWN * 0.7 or brows_up >= _BROWS_UP):
            question = "wh"
        elif brows_up >= _BROWS_UP and mood not in ("surprised",):
            question = "yesno"

        cues = {
            "brows_up": round(brows_up, 3),
            "brows_down": round(brows_down, 3),
            "smile": round(smile, 3),
            "frown": round(frown, 3),
            "eyes_wide": round(eyes_wide, 3),
            "mouth_open": round(jaw, 3),
        }
        return {"mood": mood, "question": question, "cues": cues, "calibrated": self.calibrated}
