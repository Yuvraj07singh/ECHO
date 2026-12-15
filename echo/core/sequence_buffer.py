"""
Sequence Buffer — Thread-safe sliding window
===============================================

A fixed-size circular buffer that accumulates per-frame feature vectors
and exposes the most recent *N* frames as a contiguous NumPy array for
model inference.

Thread safety is provided via ``threading.Lock`` so the camera-reader
thread and the inference thread can operate concurrently.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional

import numpy as np


class SequenceBuffer:
    """Fixed-length sliding window over landmark feature vectors.

    Parameters
    ----------
    max_length:
        Number of frames the window holds (default 30 — one second at 30 fps).
    feature_dim:
        Expected dimensionality of each frame's feature vector.  Used only
        for the shape of the array returned by :meth:`get_sequence` when
        the buffer has been cleared.
    overlap:
        Number of frames to retain after a :meth:`consume` call, enabling
        overlapping windows for continuous recognition.  Defaults to half
        the window size.
    """

    def __init__(
        self,
        max_length: int = 30,
        feature_dim: int = 189,
        overlap: Optional[int] = None,
    ) -> None:
        self.max_length = max_length
        self.feature_dim = feature_dim
        self.overlap = overlap if overlap is not None else max_length // 2

        self._buffer: deque[np.ndarray] = deque(maxlen=max_length)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def add_frame(self, frame: np.ndarray) -> None:
        """Append a feature vector; oldest frame is dropped when full.

        Parameters
        ----------
        frame:
            1-D array of shape ``(feature_dim,)`` or compatible.
        """
        frame = np.asarray(frame, dtype=np.float32).ravel()
        with self._lock:
            self._buffer.append(frame)

    def get_sequence(self) -> np.ndarray:
        """Return the current window as a ``(T, feature_dim)`` array.

        ``T`` equals :pyattr:`max_length` when the buffer is full, otherwise
        it equals the number of frames added so far (which may be 0).
        """
        with self._lock:
            if len(self._buffer) == 0:
                return np.empty((0, self.feature_dim), dtype=np.float32)
            return np.stack(list(self._buffer))

    def is_ready(self) -> bool:
        """Return *True* when the buffer contains a full window."""
        with self._lock:
            return len(self._buffer) == self.max_length

    def clear(self) -> None:
        """Remove all frames."""
        with self._lock:
            self._buffer.clear()

    def consume(self) -> np.ndarray:
        """Return the full window and slide forward, keeping *overlap* frames.

        Raises ``RuntimeError`` if the buffer is not ready.
        """
        with self._lock:
            if len(self._buffer) < self.max_length:
                raise RuntimeError(
                    f"Buffer not ready: {len(self._buffer)}/{self.max_length} frames"
                )
            seq = np.stack(list(self._buffer))
            # Keep the last `overlap` frames for the next window
            keep = list(self._buffer)[-self.overlap :]
            self._buffer.clear()
            self._buffer.extend(keep)
            return seq

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"SequenceBuffer(length={len(self)}/{self.max_length}, "
            f"feature_dim={self.feature_dim}, overlap={self.overlap})"
        )
