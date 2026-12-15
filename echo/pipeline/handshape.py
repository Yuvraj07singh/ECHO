"""
echo.pipeline.handshape — trained hand-shape classifier
=======================================================

A small MLP that classifies one hand's 21 landmarks into a static hand shape
(open hand, fist, thumbs up, V, ...), or ``none`` when the hand is not making
any shape Echo knows.  It is trained on real people (HaGRID, see
``scripts/train_handshape.py``) and runs in pure NumPy, so the server needs
no deep-learning runtime.

Only x/y are used: the training data is 2D and MediaPipe's z is noisy.  Points
must be *isotropic* (x and y in the same units), i.e. normalised y multiplied
by the camera's height/width ratio before calling :func:`hand_features`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

__all__ = ["hand_features", "HandshapeModel", "FEATURE_DIM"]

_PAIRS = np.array([(i, j) for i in range(21) for j in range(i + 1, 21)], dtype=np.int64)
FEATURE_DIM = 42 + len(_PAIRS)  # 252


def _scale(p: np.ndarray) -> np.ndarray:
    """Palm size: mean wrist→MCP distance (stable whether fingers are open or closed)."""
    return np.linalg.norm(p[..., [5, 9, 13, 17], :] - p[..., :1, :], axis=-1).mean(axis=-1)


def hand_features(points: np.ndarray) -> np.ndarray:
    """Features for one hand (21, 2) or a batch (N, 21, 2) of isotropic points.

    Wrist-centred, palm-size-normalised coordinates (keeps orientation, so
    thumbs up and thumbs down differ) plus all pairwise distances
    (rotation-invariant shape).
    """
    p = np.asarray(points, dtype=np.float32)
    single = p.ndim == 2
    if single:
        p = p[None]
    s = _scale(p)[:, None, None] + 1e-6
    q = (p - p[:, :1, :]) / s
    d = np.linalg.norm(q[:, _PAIRS[:, 0], :] - q[:, _PAIRS[:, 1], :], axis=-1)
    feats = np.concatenate([q.reshape(len(q), -1), d], axis=1).astype(np.float32)
    return feats[0] if single else feats


class HandshapeModel:
    """NumPy inference for the exported MLP (``models/handshape.npz``)."""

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
        self.meta: dict = {}
        if meta_path.exists():
            try:
                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}

    def predict_proba(self, points: np.ndarray) -> np.ndarray:
        """Class probabilities for (21, 2) or (N, 21, 2) isotropic points."""
        x = hand_features(points)
        single = x.ndim == 1
        if single:
            x = x[None]
        h = (x - self.mean) / self.std
        for k, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        prob = e / e.sum(axis=1, keepdims=True)
        return prob[0] if single else prob

    @classmethod
    def load_default(cls, models_dir: str | Path = "models") -> Optional["HandshapeModel"]:
        path = Path(models_dir) / "handshape.npz"
        if not path.exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None
