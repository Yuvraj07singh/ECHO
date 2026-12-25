"""
Landmark Extractor — MediaPipe Holistic
=========================================

Extracts hand, pose, and face landmarks from video frames using
MediaPipe Holistic, returning a flattened 189-dimensional feature vector.

Supports both:
- Classic ``mp.solutions.holistic`` (MediaPipe 0.10.x)
- Modern ``mp.tasks.python.vision.HolisticLandmarker`` (MediaPipe 1.x)

Landmark budget per frame:
    Left hand   : 21 landmarks × 3 (x, y, z) =  63
    Right hand  : 21 landmarks × 3 (x, y, z) =  63
    Upper-body  : 11 landmarks × 3 (x, y, z) =  33
    Face (key)  : 10 landmarks × 3 (x, y, z) =  30
    ─────────────────────────────────────────────
    TOTAL                                       189
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

# Upper-body pose indices (MediaPipe Pose has 33 total; we keep 11)
_DEFAULT_POSE_INDICES: list[int] = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16]

# Key face landmark indices out of MediaPipe's 468
_DEFAULT_FACE_INDICES: list[int] = [1, 33, 61, 199, 263, 291, 4, 13, 14, 78]

_NUM_HAND_LANDMARKS = 21
_COORDS_PER_LANDMARK = 3  # x, y, z

_HOLISTIC_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
_DEFAULT_TASK_PATH = Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "holistic_landmarker.task"

_HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


class LandmarkExtractor:
    """Extract and flatten MediaPipe Holistic landmarks from BGR frames."""

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        pose_indices: list[int] | None = None,
        face_indices: list[int] | None = None,
        task_model_path: str | Path | None = None,
    ) -> None:
        self.pose_indices = pose_indices or _DEFAULT_POSE_INDICES
        self.face_indices = face_indices or _DEFAULT_FACE_INDICES

        self._num_pose = len(self.pose_indices)
        self._num_face = len(self.face_indices)

        # Total feature dimension
        self.feature_dim: int = (
            _NUM_HAND_LANDMARKS * 2 + self._num_pose + self._num_face
        ) * _COORDS_PER_LANDMARK  # 189

        self._backend = "none"
        self._holistic: Any = None
        self._mp_drawing: Any = None
        self._mp_drawing_styles: Any = None
        self._mp_holistic_mod: Any = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
            self._init_solutions_backend(min_detection_confidence, min_tracking_confidence)
        else:
            self._init_tasks_backend(
                min_detection_confidence,
                min_tracking_confidence,
                Path(task_model_path) if task_model_path else _DEFAULT_TASK_PATH,
            )

    def _init_solutions_backend(
        self,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        mp_holistic = mp.solutions.holistic
        self._mp_holistic_mod = mp_holistic
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles
        self._holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._backend = "solutions"

    def _init_tasks_backend(
        self,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        task_path: Path,
    ) -> None:
        try:
            if not task_path.exists():
                task_path.parent.mkdir(parents=True, exist_ok=True)
                import urllib.request

                logger.info("Downloading MediaPipe Holistic task model → %s", task_path)
                urllib.request.urlretrieve(_HOLISTIC_TASK_URL, str(task_path))

            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(task_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_tracking_confidence,
                min_hand_landmarks_confidence=min_detection_confidence,
            )
            self._holistic = vision.HolisticLandmarker.create_from_options(options)
            self._backend = "tasks"
        except Exception as exc:
            logger.warning(
                "MediaPipe HolisticLandmarker unavailable (%s). Extractor will return zero-filled vectors.",
                exc,
            )
            self._backend = "none"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a 1-D float32 array of shape ``(feature_dim,)`` (189)."""
        if self._backend == "none" or self._holistic is None:
            return np.zeros(self.feature_dim, dtype=np.float32)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._backend == "solutions":
            frame_rgb.flags.writeable = False
            results = self._holistic.process(frame_rgb)
            lh = self._extract_list(results.left_hand_landmarks.landmark if results.left_hand_landmarks else None)
            rh = self._extract_list(results.right_hand_landmarks.landmark if results.right_hand_landmarks else None)
            pose = self._extract_indexed(
                results.pose_landmarks.landmark if results.pose_landmarks else None, self.pose_indices
            )
            face = self._extract_indexed(
                results.face_landmarks.landmark if results.face_landmarks else None, self.face_indices
            )
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
            results = self._holistic.detect(mp_image)
            lh = self._extract_list(results.left_hand_landmarks)
            rh = self._extract_list(results.right_hand_landmarks)
            pose = self._extract_indexed(results.pose_landmarks, self.pose_indices)
            face = self._extract_indexed(results.face_landmarks, self.face_indices)

        return np.concatenate([lh, rh, pose, face]).astype(np.float32)

    def extract_dict(self, frame_bgr: np.ndarray) -> dict[str, np.ndarray]:
        """Return per-component landmark arrays (useful for debugging)."""
        vec = self.extract(frame_bgr)
        p_end = 126 + self._num_pose * _COORDS_PER_LANDMARK
        return {
            "left_hand": vec[0:63],
            "right_hand": vec[63:126],
            "pose": vec[126:p_end],
            "face": vec[p_end:],
        }

    def draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw detected landmarks on a *copy* of the frame and return it."""
        annotated = frame_bgr.copy()
        if self._backend == "none" or self._holistic is None:
            return annotated

        if self._backend == "solutions":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = self._holistic.process(frame_rgb)
            if results.pose_landmarks:
                self._mp_drawing.draw_landmarks(
                    annotated,
                    results.pose_landmarks,
                    self._mp_holistic_mod.POSE_CONNECTIONS,
                    landmark_drawing_spec=self._mp_drawing_styles.get_default_pose_landmarks_style(),
                )
            for hand_landmarks in (results.left_hand_landmarks, results.right_hand_landmarks):
                if hand_landmarks:
                    self._mp_drawing.draw_landmarks(
                        annotated,
                        hand_landmarks,
                        self._mp_holistic_mod.HAND_CONNECTIONS,
                        self._mp_drawing_styles.get_default_hand_landmarks_style(),
                        self._mp_drawing_styles.get_default_hand_connections_style(),
                    )
            return annotated

        # Tasks backend drawing
        h, w = annotated.shape[:2]
        vec = self.extract(frame_bgr)
        for offset, color in ((0, (250, 165, 96)), (63, (238, 211, 34))):
            pts = vec[offset : offset + 63].reshape(21, 3)
            if not np.any(pts):
                continue
            px = [(int(p[0] * w), int(p[1] * h)) for p in pts]
            for i, j in _HAND_CONNECTIONS:
                if pts[i][0] > 0 and pts[j][0] > 0:
                    cv2.line(annotated, px[i], px[j], color, 2)
            for idx, (x, y) in enumerate(px):
                if pts[idx][0] > 0:
                    cv2.circle(annotated, (x, y), 4, (255, 255, 255), -1)
        return annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._holistic is not None and hasattr(self._holistic, "close"):
            holistic = self._holistic
            self._holistic = None
            if self._backend == "tasks":
                # MediaPipe Tasks HolisticLandmarker.close() can block ~40s on Windows
                # waiting for internal graph threads; close in a daemon thread.
                import threading

                t = threading.Thread(target=holistic.close, daemon=True)
                t.start()
                t.join(timeout=0.5)
            else:
                holistic.close()

    def __enter__(self) -> LandmarkExtractor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_list(landmarks: Any) -> np.ndarray:
        """Extract 21 hand landmarks → 63 values, or zeros if missing."""
        if not landmarks:
            return np.zeros(_NUM_HAND_LANDMARKS * _COORDS_PER_LANDMARK, dtype=np.float32)
        arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks[:_NUM_HAND_LANDMARKS]],
            dtype=np.float32,
        ).flatten()
        if len(arr) < _NUM_HAND_LANDMARKS * _COORDS_PER_LANDMARK:
            padded = np.zeros(_NUM_HAND_LANDMARKS * _COORDS_PER_LANDMARK, dtype=np.float32)
            padded[: len(arr)] = arr
            return padded
        return arr

    @staticmethod
    def _extract_indexed(landmarks: Any, indices: list[int]) -> np.ndarray:
        """Extract selected landmarks by index."""
        expected = len(indices) * _COORDS_PER_LANDMARK
        if not landmarks:
            return np.zeros(expected, dtype=np.float32)
        selected: list[float] = []
        n = len(landmarks)
        for idx in indices:
            if idx < n:
                lm = landmarks[idx]
                selected.extend([lm.x, lm.y, lm.z])
            else:
                selected.extend([0.0, 0.0, 0.0])
        return np.array(selected, dtype=np.float32)
