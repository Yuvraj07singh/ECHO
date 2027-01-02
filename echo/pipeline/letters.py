"""
echo.pipeline.letters — fingerspelled letters (A-Z) held still, read from the hands
==================================================================================

Indian Sign Language spells with mostly *still*, mostly *two-handed* letters:
one hand's fingers touch or point at the other hand.  So a letter is read
from one moment: both hands' shapes plus where each hand sits relative to
the other.  Trained on three open ISL alphabet sets
(``scripts/train_isl_letters.py``), and tested on a set from other people.

ASL spells with one hand, and fluent spelling flows (``echo.pipeline.spelling`` reads that), but
people who are learning hold each letter.  The same reader, trained on ASL's letters
(``models/asl_letters.npz``), reads those: see ``held``.

Left/right doesn't matter (left-handed signers mirror everything): hands are
ordered left-to-right in the picture, and every reading is averaged with its
mirror image.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from echo.pipeline.handshape import _scale, hand_features

__all__ = ["two_hand_features", "mirror", "hands_from_frame", "LettersModel", "LETTER_FEATURE_DIM"]

LETTER_FEATURE_DIM = 2 * 252 + 2 + 2 * 42 + 2


def mirror(points: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip left/right: x -> -x, then hands re-ordered left-to-right."""
    p = np.array(points, dtype=np.float32, copy=True)
    pr = np.array(present, dtype=bool, copy=True)
    p[..., 0] *= -1
    both = pr[:, 0] & pr[:, 1]
    swap = both & (p[:, 1, :, 0].mean(-1) < p[:, 0, :, 0].mean(-1))
    p[swap] = p[swap][:, ::-1]
    return p, pr


def two_hand_features(points: np.ndarray, present: np.ndarray) -> np.ndarray:
    """(N, 2, 21, 2) isotropic points + (N, 2) present -> (N, LETTER_FEATURE_DIM)."""
    p = np.asarray(points, dtype=np.float32)
    pr = np.asarray(present, dtype=bool)
    n = len(p)
    out = [hand_features(p[:, k]) * pr[:, k : k + 1] for k in (0, 1)]
    both = (pr[:, 0] & pr[:, 1])[:, None]
    s0 = _scale(p[:, 0])[:, None] + 1e-6
    s1 = _scale(p[:, 1])[:, None] + 1e-6
    w0, w1 = p[:, 0, 0], p[:, 1, 0]
    rel = (w1 - w0) / (0.5 * (s0 + s1))
    b_in_a = ((p[:, 1] - w0[:, None]) / s0[:, :, None]).reshape(n, -1)
    a_in_b = ((p[:, 0] - w1[:, None]) / s1[:, :, None]).reshape(n, -1)
    out += [
        np.clip(rel, -8, 8) * both,
        np.clip(b_in_a, -8, 8) * both,
        np.clip(a_in_b, -8, 8) * both,
        pr.astype(np.float32),
    ]
    return np.nan_to_num(np.concatenate(out, axis=1)).astype(np.float32)


def hands_from_frame(frame: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Echo's 189-number frame -> ((2, 21, 2) left-to-right isotropic points, (2,) present)."""
    hands = []
    for a, b in ((0, 63), (63, 126)):
        h = np.asarray(frame[a:b], dtype=np.float32).reshape(21, 3)[:, :2]
        if np.any(h != 0):
            hands.append(np.stack([h[:, 0], h[:, 1] * aspect], 1))
    hands.sort(key=lambda h: float(h[:, 0].mean()))
    pts = np.zeros((2, 21, 2), np.float32)
    pr = np.zeros(2, bool)
    for k, h in enumerate(hands[:2]):
        pts[k], pr[k] = h, True
    return pts, pr


class LettersModel:
    """NumPy inference for ``models/<language>_letters.npz``."""

    def __init__(self, path: str | Path) -> None:
        data = np.load(Path(path), allow_pickle=False)
        self.mean = data["mean"].astype(np.float32)
        self.std = data["std"].astype(np.float32)
        self.layers = []
        i = 0
        while f"W{i}" in data:
            self.layers.append((data[f"W{i}"].astype(np.float32), data[f"b{i}"].astype(np.float32)))
            i += 1
        self.labels: list[str] = [str(x) for x in data["labels"]]
        meta_path = Path(path).with_suffix(".json")
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def _forward(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.std
        for k, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, points: np.ndarray, present: np.ndarray) -> np.ndarray:
        """(N, 2, 21, 2), (N, 2) -> (N, letters), averaged with the mirror image."""
        mp, mpr = mirror(points, present)
        return 0.5 * (self._forward(two_hand_features(points, present)) + self._forward(two_hand_features(mp, mpr)))

    def read_frame(self, frame: np.ndarray, aspect: float) -> tuple[str, float] | None:
        pts, pr = hands_from_frame(frame, aspect)
        if not pr.any():
            return None
        prob = self.predict_proba(pts[None], pr[None])[0]
        k = int(prob.argmax())
        return self.labels[k], float(prob[k])

    # -- spelling a word from a run of frames ----------------------------
    LETTER_ON = 0.45  # a frame counts as a letter at this confidence (tuned: evaluate_isl_spelling.py)
    STILL = 0.12  # hand movement per frame (palm sizes) that still counts as held
    MIN_RUN = 5  # frames a letter must be held (~0.17 s at 30 fps)

    HELD_GAP = 10  # a held letter lost for this many frames or fewer is still the same one
    HELD_RUN = 9  # frames (0.3 s) that make a letter someone is holding; flowing ones are shorter

    def track(self, frames: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """(T, 189) -> per-frame (letter index or -1, confidence); -1 = no held letter."""
        idx, conf, _, _ = self._track(frames, aspect)
        return idx, conf

    def _track(self, frames: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``track``, plus every letter's probability per frame and whether a hand is in view."""
        frames = np.asarray(frames, dtype=np.float32)
        T = len(frames)
        pts = np.zeros((T, 2, 21, 2), np.float32)
        pr = np.zeros((T, 2), bool)
        for t in range(T):
            pts[t], pr[t] = hands_from_frame(frames[t], aspect)
        idx = np.full(T, -1)
        conf = np.zeros(T, np.float32)
        has = pr.any(1)
        prob = np.zeros((T, len(self.labels)), np.float32)
        if not has.any():
            return idx, conf, prob, has
        prob[has] = self.predict_proba(pts[has], pr[has])
        idx[has], conf[has] = prob[has].argmax(1), prob[has].max(1)
        # held still?  movement of the hands' points between frames, in palm sizes
        scale = np.maximum(_scale(pts[:, 0]), 1e-3)
        move = np.zeros(T, np.float32)
        same = pr[1:].sum(1) == pr[:-1].sum(1)
        d = np.abs(pts[1:] - pts[:-1]).mean((1, 2, 3)) / scale[1:]
        move[1:] = np.where(same, d, 1.0)
        move = np.convolve(move, np.ones(3) / 3)[1 : T + 1]  # mode="same" is too long for T < 3
        idx[(conf < self.LETTER_ON) | (move > self.STILL)] = -1
        return idx, conf, prob, has

    def spelling_score(self, frames: np.ndarray, aspect: float) -> float:
        """0..1: how much of this stretch is held, confident letters."""
        idx, _ = self.track(frames, aspect)
        return float((idx >= 0).mean()) if len(idx) else 0.0

    def spell(self, frames: np.ndarray, aspect: float) -> tuple[str, float] | None:
        """Read held letters in order -> (TEXT, confidence), or None."""
        idx, conf = self.track(frames, aspect)
        runs = self._runs(idx)
        if not runs:
            return None
        confs = [float(conf[start : end + 1].mean()) for _, start, end, _ in runs]
        return "".join(self.labels[k] for k, *_ in runs).upper(), float(np.mean(confs))

    def held(self, frames: np.ndarray, aspect: float) -> tuple[np.ndarray, float]:
        """Letters held for ``HELD_RUN`` frames or more, in order: (each one's probabilities over the
        alphabet, the share of the hands' time in view they fill)."""
        idx, _, prob, has = self._track(frames, aspect)
        runs = [
            (start, last) for _, start, _, last in self._runs(idx, self.HELD_GAP) if last - start + 1 >= self.HELD_RUN
        ]
        if not runs:
            return np.zeros((0, len(self.labels)), np.float32), 0.0
        share = sum(last - start + 1 for start, last in runs) / max(1, int(has.sum()))
        return np.stack([prob[start : last + 1].mean(0) for start, last in runs]), float(share)

    def _runs(self, idx: np.ndarray, gap: int = 4) -> list[tuple[int, int, int, int]]:
        """Per-frame letters -> (letter, first frame, end of its first stretch, last frame) for each hold."""
        # smooth: each frame takes the most common letter around it
        sm = idx.copy()
        for t in range(len(idx)):
            w = idx[max(0, t - 2) : t + 3]
            w = w[w >= 0]
            if len(w):
                vals, counts = np.unique(w, return_counts=True)
                sm[t] = vals[counts.argmax()] if idx[t] >= 0 or counts.max() >= 3 else -1
        runs: list[tuple[int, int, int, int]] = []
        t = 0
        while t < len(sm):
            k = sm[t]
            end = t
            while end + 1 < len(sm) and sm[end + 1] == k:
                end += 1
            if k >= 0 and end - t + 1 >= self.MIN_RUN:
                # the same letter again right after a tiny gap is one long hold
                if runs and runs[-1][0] == k and t - runs[-1][3] <= gap:
                    runs[-1] = (*runs[-1][:3], end)
                else:
                    runs.append((int(k), t, end, end))
            t = end + 1
        return runs

    @classmethod
    def load(cls, models_dir: str | Path = "models", language: str = "isl") -> LettersModel | None:
        path = Path(models_dir) / f"{language}_letters.npz"
        if not path.exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None
