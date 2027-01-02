"""
echo.pipeline.sequence — features and inference for *moving* signs
==================================================================

Most words in ASL and ISL are movements, not still hand shapes.  This module
turns a short clip of Echo's 189-number landmark frames into features for a
small sequence model (trained by ``scripts/train_sequence.py`` on real signers:
Google/PopSign *ASL Signs* and AI4Bharat *INCLUDE*), and runs that model.

Frame layout (Echo's 189-dim vector)::

    0:63     left hand  21 x (x, y, z)
    63:126   right hand 21 x (x, y, z)
    126:159  pose       11 x (x, y, z)   MediaPipe pose ids 0,2,5,7,8,11,12,13,14,15,16
    159:189  face       10 x (x, y, z)   face-mesh ids 1,33,61,199,263,291,4,13,14,78

x/y are normalised to the image; *aspect* (image height / width) makes them
isotropic.  Clips are canonicalised so the busier hand is always the "right"
(dominant) hand, centred between the shoulders and scaled by shoulder width.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = [
    "SEQ_LEN",
    "SPELLING_LABEL",
    "clip_features",
    "active_span",
    "SequenceModel",
    "SignSegmenter",
    "feature_dim",
]

SEQ_LEN = 32  # frames the model sees (clips are resampled to this length)
# A class in the moving-sign model meaning "this is fingerspelling, not a sign":
# never spoken itself; it hands the stretch over to the spelling reader.
SPELLING_LABEL = "__spelling__"

# Indices inside Echo's 11 pose points / 10 face points that swap on mirroring.
_POSE_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
_FACE_PAIRS = [(1, 4), (2, 5)]
_SHOULDERS = (5, 6)  # pose points 11 and 12


def _split(seq: np.ndarray) -> tuple[np.ndarray, ...]:
    n = len(seq)
    lh = seq[:, 0:63].reshape(n, 21, 3)
    rh = seq[:, 63:126].reshape(n, 21, 3)
    pose = seq[:, 126:159].reshape(n, 11, 3)
    face = seq[:, 159:189].reshape(n, 10, 3)
    return lh, rh, pose, face


def _present(points: np.ndarray) -> np.ndarray:
    """(T, K, 3) -> (T,) bool: points detected in that frame."""
    return np.any(points[:, :, :2] != 0.0, axis=(1, 2))


def active_span(seq: np.ndarray, pad: int = 2) -> tuple[int, int] | None:
    """First/last frame with any hand visible (padded), or None."""
    lh, rh, _, _ = _split(seq)
    idx = np.where(_present(lh) | _present(rh))[0]
    if len(idx) == 0:
        return None
    return max(0, int(idx[0]) - pad), min(len(seq), int(idx[-1]) + 1 + pad)


def _fill_gaps(points: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Linearly fill short dropouts of a tracked part (edges are held)."""
    if present.all() or not present.any():
        return points
    t = np.arange(len(points))
    good = np.where(present)[0]
    flat = points.reshape(len(points), -1)
    out = np.empty_like(flat)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t, good, flat[good, j])
    return out.reshape(points.shape)


def _resample(x: np.ndarray, length: int) -> np.ndarray:
    """Resample (T, ...) to (length, ...) by linear interpolation in time."""
    T = len(x)
    if length == T:
        return x
    pos = np.linspace(0, T - 1, length)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return x[lo] * (1 - w) + x[hi] * w


def clip_features(
    seq: np.ndarray,
    aspect: float,
    use_face: bool = True,
    length: int | None = SEQ_LEN,
) -> np.ndarray | None:
    """(T, 189) landmark frames -> (length, F) model features, or None.

    ``length=None`` keeps every frame (T', F) — used for fingerspelling,
    where letters go by too fast to resample.  Returns None when no hand is
    visible anywhere in the clip.
    """
    seq = np.asarray(seq, dtype=np.float32)
    span = active_span(seq)
    if span is None:
        return None
    seq = seq[span[0] : span[1]]
    lh, rh, pose, face = (a.copy() for a in _split(seq))
    for part in (lh, rh, pose, face):
        part[:, :, 1] *= aspect  # isotropic

    lp, rp = _present(lh), _present(rh)
    pp, fp = _present(pose), _present(face)

    # Dominant hand = the one seen more (ties: the one that moves more).
    def motion(h, p):
        if p.sum() < 2:
            return 0.0
        w = h[p, 0, :2]
        return float(np.abs(np.diff(w, axis=0)).sum())

    mirror = (lp.sum(), motion(lh, lp)) > (rp.sum(), motion(rh, rp))
    if mirror:
        lh, rh, lp, rp = rh, lh, rp, lp
        for part in (lh, rh, pose, face):
            part[:, :, 0] *= -1.0
        for a, b in _POSE_PAIRS:
            pose[:, [a, b]] = pose[:, [b, a]]
        for a, b in _FACE_PAIRS:
            face[:, [a, b]] = face[:, [b, a]]

    # Body frame of reference: shoulder centre and width (fallbacks: face, hand).
    if pp.any():
        sh = pose[pp][:, list(_SHOULDERS), :2]
        centre = sh.mean(axis=(0, 1))
        scale = float(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1).mean())
    elif fp.any():
        centre = face[fp][:, :, :2].mean(axis=(0, 1))
        scale = 3.0 * float(np.linalg.norm(face[fp][:, 1, :2] - face[fp][:, 4, :2], axis=1).mean())
    else:
        hands = np.concatenate([rh[rp], lh[lp]])[:, :, :2]
        centre = hands.mean(axis=(0, 1)) + np.array([0.0, -0.3], dtype=np.float32)
        scale = 6.0 * float(np.linalg.norm(hands[:, 9] - hands[:, 0], axis=1).mean())
    scale = max(scale, 1e-3)

    def body(points):
        q = points.copy()
        q[:, :, :2] = (q[:, :, :2] - centre) / scale
        q[:, :, 2] = q[:, :, 2] / scale
        return q

    rh_n = body(_fill_gaps(rh, rp))
    lh_n = body(_fill_gaps(lh, lp))
    pose_n = body(_fill_gaps(pose, pp))[:, :, :2]
    face_n = body(_fill_gaps(face, fp))[:, :, :2]
    if not lp.any():
        lh_n[:] = 0.0
    if not fp.any() or not use_face:
        face_n[:] = 0.0
    if not pp.any():
        pose_n[:] = 0.0

    # Dominant-hand shape, independent of where the hand is.
    def local(h):
        w = h[:, :1, :]
        palm = np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=1)[:, None, None] + 1e-4
        return (h - w) / palm

    rh_local = local(rh_n)
    lh_local = local(lh_n) if lp.any() else np.zeros_like(lh_n)

    frames = np.concatenate(
        [
            rh_n.reshape(len(seq), -1),  # 63
            lh_n.reshape(len(seq), -1),  # 63
            rh_local.reshape(len(seq), -1),  # 63
            lh_local.reshape(len(seq), -1),  # 63
            pose_n.reshape(len(seq), -1),  # 22
            face_n.reshape(len(seq), -1),  # 20
            np.stack([rp, lp], axis=1).astype(np.float32),  # 2
        ],
        axis=1,
    )
    if length is not None:
        frames = _resample(frames, length)
    vel = np.diff(frames[:, :126], axis=0, prepend=frames[:1, :126])  # hand motion
    return np.concatenate([frames, vel], axis=1).astype(np.float32)


def feature_dim() -> int:
    return 63 * 4 + 22 + 20 + 2 + 126


class SignSegmenter:
    """Cut a live landmark stream into single-sign clips.

    A clip starts when a visible hand starts moving (with a short pre-roll so
    the start of the sign isn't lost) and ends when the hands pause or leave
    the frame.  Hands resting in view, or held still in a shape, never make a
    clip; still shapes are the hand-shape model's job.
    """

    PRE_ROLL = 8  # frames kept from before the movement starts
    # Palm lengths per second = "moving".  A still hand's tracking jitter stays under ~0.3; people
    # signing on a phone (hand close to the camera, gentle movements) move at 1-1.7, which 2.5 missed
    # (a real 47 s phone recording: 1 sign cut out instead of 3 of 4).  1.0 also reads more test
    # clips right, in both languages, as filmed and as a phone sees them.
    MOVE_SPEED = 1.0
    MIN_MOVING = 4  # moving frames needed for a clip to count
    END_STILL = 0.22  # seconds of stillness that end a sign
    END_ABSENT = 3  # frames without hands that end a sign
    MAX_SECONDS = 3.5  # longer than any single sign: cut it

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames: list[np.ndarray] = []
        self.recording = False
        self.moving = False
        self._moving_frames = 0
        self._still_since: float | None = None
        self._absent = 0
        self._last: tuple[float, np.ndarray] | None = None
        self._started = 0.0

    @staticmethod
    def _wrists(frame: np.ndarray, aspect: float) -> tuple[list[np.ndarray], float]:
        out, palm = [], 0.0
        for start in (0, 63):
            h = frame[start : start + 63].reshape(21, 3)
            if np.any(h[:, :2] != 0):
                p = h[:, :2] * np.array([1.0, aspect], dtype=np.float32)
                out.append(p[[0, 5, 9, 13, 17]].mean(axis=0))
                palm = max(palm, float(np.linalg.norm(p[9] - p[0])))
        return out, palm

    def feed(self, frame: np.ndarray, now: float, aspect: float) -> np.ndarray | None:
        """Add one frame; returns a finished clip (T, 189) or None."""
        frame = np.asarray(frame, dtype=np.float32)
        centres, palm = self._wrists(frame, aspect)
        if not centres:
            self._absent += 1
            self.moving = False
            self._last = None
            if self.recording:
                self.frames.append(frame)
                if self._absent >= self.END_ABSENT:
                    return self._finish()
            return None
        self._absent = 0

        speed = 0.0
        if self._last is not None and palm > 1e-4:
            dt = max(now - self._last[0], 1e-3)
            prev = self._last[1]
            n = min(len(prev), len(centres))
            if n and len(prev) == len(centres):
                speed = max(float(np.linalg.norm(centres[i] - prev[i])) for i in range(n)) / palm / dt
        self._last = (now, np.array(centres))
        self.moving = speed > self.MOVE_SPEED

        self.frames.append(frame)
        if not self.recording:
            if self.moving:
                self.recording = True
                self._started = now
                self._moving_frames = 1
                self._still_since = None
                self.frames = self.frames[-(self.PRE_ROLL + 1) :]
            else:
                self.frames = self.frames[-self.PRE_ROLL :]
            return None

        if self.moving:
            self._moving_frames += 1
            self._still_since = None
        elif self._still_since is None:
            self._still_since = now
        if self._still_since is not None and now - self._still_since >= self.END_STILL:
            return self._finish()
        if now - self._started > self.MAX_SECONDS:
            return self._finish()
        return None

    def _finish(self) -> np.ndarray | None:
        clip = np.stack(self.frames) if self.frames else None
        enough = self._moving_frames >= self.MIN_MOVING
        tail = self.frames[-self.PRE_ROLL :] if self._absent == 0 else []
        self.reset()
        self.frames = tail
        if clip is None or not enough or len(clip) < 8:
            return None
        return clip


# How much a word's place in everyday talk counts (scripts/build_word_prior.py): each tenfold in how
# often it is said multiplies its score by 10 ** this.  Chosen on held-out clips: common words gain,
# and the score over all words stays within half a point.
WORD_WEIGHT = 0.25
USUAL = 4.5  # log10 count of a fairly common word; also used for labels without a count


def word_weights(labels: list[str], prior: dict[str, float]) -> np.ndarray:
    """One factor per label: above 1 for words people say often, below 1 for rare ones."""
    return 10.0 ** (WORD_WEIGHT * (np.array([float(prior.get(w, USUAL)) for w in labels]) - USUAL))


def load_word_prior(models_dir: str | Path) -> dict[str, float]:
    path = Path(models_dir) / "word_prior.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["prior"]
    except (OSError, ValueError, KeyError):
        return {}  # every word equally likely, as before


class SequenceModel:
    """ONNX sequence classifier + its labels (``models/<lang>_signs.onnx``)."""

    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        path = Path(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # Newer models also output each sign's "fingerprint" (embedding),
        # used to match a person's own recorded examples.
        self.has_embedding = len(self.session.get_outputs()) > 1
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.labels: list[str] = meta["labels"]
        self.use_face: bool = bool(meta.get("use_face", True))
        self.meta = meta

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        """(SEQ_LEN, F) or (N, SEQ_LEN, F) -> class probabilities."""
        x = np.asarray(feats, dtype=np.float32)
        single = x.ndim == 2
        if single:
            x = x[None]
        p, _ = self.predict(x)
        return p[0] if single else p

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(N, SEQ_LEN, F) -> (probabilities, unit-length embeddings or None)."""
        outs = self.session.run(None, {self.input_name: np.asarray(x, dtype=np.float32)})
        logits = outs[0] - outs[0].max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return p, (outs[1] if self.has_embedding and len(outs) > 1 else None)

    @classmethod
    def load(cls, models_dir: str | Path, language: str) -> SequenceModel | None:
        path = Path(models_dir) / f"{language}_signs.onnx"
        if not path.exists() or not path.with_suffix(".json").exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None
