"""
Camera Handler — OpenCV video capture wrapper
================================================

Provides a clean interface for opening/closing a camera, reading frames,
optional horizontal flip (mirror mode), FPS measurement, and an
extensible callback mechanism.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import cv2
import numpy as np


FrameCallback = Callable[[np.ndarray], Optional[np.ndarray]]


class CameraHandler:
    """High-level OpenCV camera wrapper.

    Parameters
    ----------
    device_index:
        Camera device id (0 = default webcam).
    width, height:
        Requested capture resolution.
    fps:
        Requested capture frame rate.
    flip:
        If *True*, horizontally flip every frame (mirror mode).
    """

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        flip: bool = True,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.flip = flip

        self._cap: Optional[cv2.VideoCapture] = None
        self._callbacks: list[FrameCallback] = []

        # FPS tracking
        self._frame_count: int = 0
        self._fps_start: float = 0.0
        self._measured_fps: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> "CameraHandler":
        """Open the camera device.  Returns *self* for chaining."""
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {self.device_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._fps_start = time.perf_counter()
        self._frame_count = 0
        return self

    def close(self) -> None:
        """Release the camera device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # Context-manager support
    def __enter__(self) -> "CameraHandler":
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Frame reading
    # ------------------------------------------------------------------

    def read(self) -> Optional[np.ndarray]:
        """Read a single frame, apply flip and resize, run callbacks.

        Returns
        -------
        np.ndarray | None
            The (possibly transformed) BGR frame, or *None* if the read failed.
        """
        if self._cap is None or not self._cap.isOpened():
            return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None

        # Resize if the camera didn't honour the requested resolution
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        # Mirror mode
        if self.flip:
            frame = cv2.flip(frame, 1)

        # Run registered callbacks
        for cb in self._callbacks:
            result = cb(frame)
            if result is not None:
                frame = result

        # FPS bookkeeping
        self._frame_count += 1
        elapsed = time.perf_counter() - self._fps_start
        if elapsed >= 1.0:
            self._measured_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start = time.perf_counter()

        return frame

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def add_callback(self, callback: FrameCallback) -> None:
        """Register a function called on every frame.

        The callback receives the BGR frame and may return a modified frame
        (or *None* to leave it unchanged).
        """
        self._callbacks.append(callback)

    def remove_callback(self, callback: FrameCallback) -> None:
        """Un-register a previously added callback."""
        self._callbacks.remove(callback)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @property
    def measured_fps(self) -> float:
        """Smoothed FPS measured over the last one-second window."""
        return self._measured_fps

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        state = "open" if self.is_opened else "closed"
        return (
            f"CameraHandler(device={self.device_index}, "
            f"{self.width}×{self.height}@{self.fps}fps, {state})"
        )
