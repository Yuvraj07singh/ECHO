"""
echo.data.collector — Custom sign-language data recorder
=========================================================

Records landmark sequences from the camera for user-contributed signs,
saving them as .npy files with accompanying JSON metadata.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["DataCollector", "MAX_FRAMES_PER_RECORDING", "MIN_HAND_FRAMES", "normalise_label"]

MAX_FRAMES_PER_RECORDING = 600  # ~20 s at 30 FPS
# A recording needs this many frames with a visible hand to be saved.
MIN_HAND_FRAMES = 8
_LABEL_PUNCT = frozenset(" -_'")


def normalise_label(label: object) -> str:
    """Validate a user-supplied sign label.

    Allows letters, combining marks and digits in any script (so Devanagari
    etc. work), plus spaces, ``-``, ``_`` and ``'``; 1–64 chars; must start
    with a letter or digit.  Raises ``ValueError`` otherwise.
    """
    import unicodedata

    text = unicodedata.normalize("NFC", str(label or "").strip())

    def _ok(ch: str) -> bool:
        return ch in _LABEL_PUNCT or unicodedata.category(ch)[0] in {"L", "M", "N"}

    if (
        not text
        or len(text) > 64
        or unicodedata.category(text[0])[0] not in {"L", "N"}
        or not all(_ok(ch) for ch in text)
    ):
        raise ValueError(
            "label must be 1-64 characters: letters, digits, spaces, '-', '_' or apostrophe"
        )
    return text


class DataCollector:
    """Captures landmark frames and persists them for model training.

    Parameters
    ----------
    output_dir : str | Path
        Directory where recorded sequences are saved.
    landmark_extractor : object
        An instance of :class:`echo.core.LandmarkExtractor` (or any object
        with an ``extract(frame) → np.ndarray | None`` method).
    language : str
        Sign-language variant being recorded (``"asl"`` or ``"isl"``).
    contributor_id : str | None
        Optional contributor identifier attached to metadata.
    """

    def __init__(
        self,
        output_dir: str | Path,
        landmark_extractor: Any,
        language: str = "asl",
        contributor_id: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.landmark_extractor = landmark_extractor
        self.language = language
        self.contributor_id = contributor_id or "anonymous"

        # Recording state
        self._recording = False
        self._current_label: str | None = None
        self._frames: list[np.ndarray] = []
        self._start_time: float | None = None
        self._extra_meta: dict[str, Any] = {}
        # Optional: (frames, metadata) -> quality report, stored with the recording.
        self.quality_check: Any = None
        #: Why the last ``stop_recording`` saved nothing (``None`` if it saved).
        self.last_error: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_recording(self, sign_label: str, extra_meta: dict[str, Any] | None = None) -> None:
        """Begin capturing landmark frames for *sign_label*.

        Raises
        ------
        RuntimeError
            If a recording is already in progress.
        """
        if self._recording:
            raise RuntimeError(
                f"Already recording '{self._current_label}'. "
                "Call stop_recording() first."
            )
        self._current_label = normalise_label(sign_label)
        self._frames = []
        self._start_time = time.monotonic()
        self._extra_meta = dict(extra_meta or {})
        self._recording = True
        logger.info("Recording started for label '%s'", sign_label)

    def add_frame(self, frame: np.ndarray) -> bool:
        """Extract landmarks from *frame* and append to the buffer.

        Returns ``True`` if landmarks were successfully extracted, else
        ``False`` (the frame is silently skipped).
        """
        if not self._recording:
            return False

        if len(self._frames) >= MAX_FRAMES_PER_RECORDING:
            return False

        landmarks = self.landmark_extractor.extract(frame)
        if landmarks is not None:
            self._frames.append(landmarks)
            return True
        return False

    def add_landmarks(self, landmarks: np.ndarray) -> bool:
        """Append an already-extracted landmark vector (browser-side tracking)."""
        if not self._recording or len(self._frames) >= MAX_FRAMES_PER_RECORDING:
            return False
        self._frames.append(np.asarray(landmarks, dtype=np.float32))
        return True

    def stop_recording(self) -> dict[str, Any] | None:
        """Stop recording and save the captured sequence to disk.

        Returns
        -------
        dict or None
            Metadata dict for the saved recording, or ``None`` if no
            frames were captured.
        """
        if not self._recording:
            logger.warning("stop_recording() called but not recording")
            return None

        self._recording = False
        duration = time.monotonic() - (self._start_time or 0.0)

        self.last_error = None
        hand_frames = sum(1 for f in self._frames if np.any(f[:126] != 0.0))
        if hand_frames < MIN_HAND_FRAMES:
            logger.warning(
                "Not enough hand frames for '%s' (%d) — discarded", self._current_label, hand_frames
            )
            self.last_error = "no_hands" if self._frames else "no_frames"
            self._frames = []
            return None

        # Build sequence array: (num_frames, feature_dim)
        sequence = np.stack(self._frames, axis=0)
        num_frames = sequence.shape[0]

        # File naming: {label}_{timestamp}_{uuid}.npy
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:8]
        # Label is already validated; slug it again so the file name can never
        # contain path separators regardless of how this method is reached.
        slug = re.sub(r"[\s/\\:.'\"<>|?*]+", "_", self._current_label).strip("_") or "sign"
        base_name = f"{slug}_{ts}_{uid}"
        npy_path = self.output_dir / f"{base_name}.npy"
        meta_path = self.output_dir / f"{base_name}.json"

        # Save
        np.save(str(npy_path), sequence)

        metadata: dict[str, Any] = {
            "label": self._current_label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "num_frames": num_frames,
            "feature_dim": int(sequence.shape[1]) if sequence.ndim > 1 else 0,
            "duration_seconds": round(duration, 3),
            "language": self.language,
            "contributor_id": self.contributor_id,
            "npy_file": npy_path.name,
            "id": base_name,
            "hand_frames": hand_frames,
            "fps_estimate": round(num_frames / duration, 1) if duration > 0 else None,
        }
        metadata.update(self._extra_meta)
        if self.quality_check is not None:
            # Automatic checks (echo.data.quality): score, issues and fixes.
            try:
                metadata["quality"] = self.quality_check(sequence, metadata)
            except Exception:
                logger.exception("Quality check failed for '%s'", self._current_label)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)

        logger.info(
            "Saved %d frames (%.1fs) for '%s' → %s",
            num_frames,
            duration,
            self._current_label,
            npy_path.name,
        )

        # Reset
        self._frames = []
        self._current_label = None
        self._start_time = None

        return metadata

    def get_recording_status(self) -> dict[str, Any]:
        """Return current recording state."""
        if not self._recording:
            return {
                "recording": False,
                "frame_count": 0,
                "duration": 0.0,
                "label": None,
            }
        return {
            "recording": True,
            "frame_count": len(self._frames),
            "duration": round(time.monotonic() - (self._start_time or 0.0), 3),
            "label": self._current_label,
        }

    @property
    def is_recording(self) -> bool:
        """``True`` while a recording session is active."""
        return self._recording
