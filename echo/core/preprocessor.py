"""
Preprocessor — Landmark normalisation and feature engineering
===============================================================

Transforms raw 189-dim landmark vectors into model-ready features:

1. **Shoulder-centre normalisation** — translates all landmarks so that the
   midpoint of the two shoulders is the origin.
2. **Scale invariance** — divides by the shoulder-to-shoulder distance so
   gestures look the same regardless of distance from the camera.
3. **Velocity features** — appends frame-to-frame deltas (Δ) so the model
   sees motion as well as position.
4. **NaN / missing handling** — replaces any NaN or Inf with zero.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class Preprocessor:
    """Stateful preprocessor that keeps track of the previous frame for deltas."""

    # Indices into the 189-dim raw vector where the two shoulder landmarks live.
    # Layout: left_hand(63) | right_hand(63) | pose(33) | face(30)
    # Pose subset order matches pose_indices [0,2,5,7,8,11,12,13,14,15,16].
    # Indices 11 and 12 in MediaPipe Pose are the left & right shoulders;
    # they appear at positions 5 and 6 in our 11-element subset, i.e.
    #   pose_offset = 63 + 63 = 126
    #   left_shoulder  starts at 126 + 5*3 = 141  (x,y,z at 141-143)
    #   right_shoulder starts at 126 + 6*3 = 144  (x,y,z at 144-146)
    _POSE_OFFSET = 126
    _LEFT_SHOULDER_IDX = 5   # index within our 11-element pose subset
    _RIGHT_SHOULDER_IDX = 6

    def __init__(self, feature_dim: int = 189, eps: float = 1e-6) -> None:
        self.feature_dim = feature_dim
        self.eps = eps
        self._prev_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, raw: np.ndarray, *, compute_velocity: bool = True) -> np.ndarray:
        """Normalise a single 189-dim raw vector and return the processed features.

        Parameters
        ----------
        raw:
            Shape ``(feature_dim,)`` — the flat output of ``LandmarkExtractor.extract``.
        compute_velocity:
            If *True* (default), appends a 189-dim velocity vector, yielding
            a 378-dim output.  Set to *False* for the very first frame if
            you don't want a zero-delta pad.

        Returns
        -------
        np.ndarray
            Processed feature vector (float32).
        """
        raw = np.array(raw, dtype=np.float32).copy()
        raw = self._sanitise(raw)

        # --- 1. Shoulder-centre translation ---
        centre = self._shoulder_centre(raw)
        normalised = self._translate(raw, centre)

        # --- 2. Scale invariance ---
        scale = self._shoulder_distance(raw)
        if scale > self.eps:
            normalised /= scale

        normalised = self._sanitise(normalised)

        # --- 3. Velocity features ---
        if compute_velocity:
            if self._prev_frame is not None:
                velocity = normalised - self._prev_frame
            else:
                velocity = np.zeros_like(normalised)
            self._prev_frame = normalised.copy()
            velocity = self._sanitise(velocity)
            return np.concatenate([normalised, velocity]).astype(np.float32)

        self._prev_frame = normalised.copy()
        return normalised.astype(np.float32)

    def process_sequence(
        self,
        frames: np.ndarray,
        *,
        compute_velocity: bool = True,
    ) -> np.ndarray:
        """Process a batch of frames ``(T, feature_dim)`` → ``(T, out_dim)``."""
        self.reset()
        return np.stack([self.process(f, compute_velocity=compute_velocity) for f in frames])

    def reset(self) -> None:
        """Clear internal state (previous frame)."""
        self._prev_frame = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _shoulder_centre(self, vec: np.ndarray) -> np.ndarray:
        """Return the 3-D midpoint of the two shoulder landmarks."""
        ls = self._get_landmark(vec, self._LEFT_SHOULDER_IDX)
        rs = self._get_landmark(vec, self._RIGHT_SHOULDER_IDX)
        return (ls + rs) / 2.0

    def _shoulder_distance(self, vec: np.ndarray) -> float:
        """Euclidean distance between the two shoulders (for scale)."""
        ls = self._get_landmark(vec, self._LEFT_SHOULDER_IDX)
        rs = self._get_landmark(vec, self._RIGHT_SHOULDER_IDX)
        return float(np.linalg.norm(ls - rs))

    def _get_landmark(self, vec: np.ndarray, pose_subset_idx: int) -> np.ndarray:
        """Get a single (x, y, z) from the pose region of the flat vector."""
        start = self._POSE_OFFSET + pose_subset_idx * 3
        return vec[start : start + 3]

    @staticmethod
    def _translate(vec: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Subtract *centre* from every (x, y, z) triplet in the vector."""
        out = vec.copy()
        num_landmarks = len(out) // 3
        for i in range(num_landmarks):
            out[i * 3 : i * 3 + 3] -= centre
        return out

    @staticmethod
    def _sanitise(arr: np.ndarray) -> np.ndarray:
        """Replace NaN / Inf with 0."""
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return arr
