"""
echo.pipeline.realtime — Real-time sign-language inference pipeline
====================================================================

Coordinates landmark extraction → preprocessing → sequence buffering →
hybrid inference (trained EchoLSTM / ONNX when available, or instant
3D geometric + custom few-shot ``SignGestureRecognizer``) → zero-latency
multilingual translation.

Concurrency model
-----------------
* :class:`RealtimePipeline` holds the **shared, read-mostly** resources:
  the trained model, the gesture recognizer, the translator and a pool of
  MediaPipe extractors.  Create one per process.
* :class:`TranslationSession` holds **per-stream** state: its own MediaPipe
  extractor (MediaPipe tracks across frames, so it must not be shared),
  sequence buffer, temporal smoothing, commit state, user settings and
  stats.  Create one per WebSocket connection via
  :meth:`RealtimePipeline.create_session` and ``close()`` it afterwards.

Sessions never block each other except for a short lock around PyTorch
inference (ONNX Runtime sessions are thread-safe and are not locked).
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from echo.pipeline.continuous import ContinuousModel, ContinuousReader
from echo.pipeline.expression import ExpressionReader, parse_face_vector
from echo.pipeline.gesture_recognizer import DEFAULT_ASPECT, HELD_SIGNS, SignGestureRecognizer
from echo.pipeline.letters import LettersModel
from echo.pipeline.personal import EMBED_DIM, PersonalSigns, SessionSigns, clean_label, cut_signs, model_key
from echo.pipeline.sentences import SentenceBuilder
from echo.pipeline.sequence import (
    SPELLING_LABEL,
    SequenceModel,
    SignSegmenter,
    clip_features,
    load_word_prior,
    word_weights,
)
from echo.pipeline.spelling import SpellingModel, plausible_spelling, read_spelled, word_like

logger = logging.getLogger(__name__)

__all__ = [
    "RealtimePipeline",
    "TranslationSession",
    "SessionLimitError",
    "TrackingBusyError",
    "parse_landmark_vector",
]

SUPPORTED_SIGN_LANGUAGES = frozenset({"asl", "isl"})
_LANG_CODE_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z]{2,4})?$")
_MAX_TARGET_LANGUAGES = 12
# Frames wider than this are downscaled before landmark extraction.
_MAX_FRAME_WIDTH = 640


class SessionLimitError(RuntimeError):
    """Raised when the configured maximum number of live sessions is reached."""


class TrackingBusyError(SessionLimitError):
    """Raised when too many sessions need server-side (image) hand tracking."""


# Landmark coordinates are normalised to the image (about 0-1, z small);
# anything far outside that range is garbage and is clipped.
_LANDMARK_ABS_MAX = 10.0


def parse_landmark_vector(value: Any, feature_dim: int = 189) -> np.ndarray:
    """Validate a client-supplied landmark vector (browser-side tracking).

    Accepts a list of ``feature_dim`` numbers.  Raises ``ValueError``.
    """
    if not isinstance(value, (list, tuple)) or len(value) != feature_dim:
        raise ValueError(f"landmarks must be a list of {feature_dim} numbers")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise ValueError("landmarks must contain only numbers")
    vec = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(vec)):
        raise ValueError("landmarks must be finite numbers")
    return np.clip(vec, -_LANDMARK_ABS_MAX, _LANDMARK_ABS_MAX)


def _validate_sign_language(value: Any) -> str:
    lang = str(value).strip().lower()
    if lang not in SUPPORTED_SIGN_LANGUAGES:
        raise ValueError(f"unsupported sign_language {value!r}")
    return lang


def _validate_target_languages(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("target_languages must be a list")  # [] = no translation
    if len(value) > _MAX_TARGET_LANGUAGES:
        raise ValueError(f"at most {_MAX_TARGET_LANGUAGES} target_languages allowed")
    langs: list[str] = []
    for item in value:
        code = str(item).strip()
        if not _LANG_CODE_RE.match(code):
            raise ValueError(f"invalid language code {item!r}")
        if code not in langs:
            langs.append(code)
    return langs


def _validate_aspect(value: Any) -> float:
    """Camera height / width, e.g. 0.75 for 640x480."""
    try:
        aspect = float(value)
    except (TypeError, ValueError):
        raise ValueError("video_aspect must be a number") from None
    if not np.isfinite(aspect) or not 0.3 <= aspect <= 3.0:
        raise ValueError("video_aspect must be between 0.3 and 3")
    return aspect


# A sign is spoken only after it has been held steadily: this many frames in
# a row (one stray frame is tolerated) *and* this long.
_HOLD_FRAMES = 5
_HOLD_SECONDS = 0.4
# Never commit below this confidence, whatever the client asks for.
_MIN_COMMIT_CONFIDENCE = 0.7
# The same sign is said again only after the hands drop out of view, or after
# this long without any sign (hand relaxed between repetitions).
_REARM_IDLE_SECONDS = 0.8
# Moving signs (sequence model): minimum confidence and lead over the runner-up.
_SEQ_MIN_CONFIDENCE = 0.6
_SEQ_MIN_MARGIN = 0.25
# Many signs contain a short hold, so the live stream can cut one sign into
# pieces.  A piece is said at once only when the model is this sure of it;
# otherwise it waits this long for the rest of the sign and the pieces are
# read together.  A piece that continues an already-spoken sign is not
# spoken again.
_SEQ_SURE_CONFIDENCE = 0.7
_SEQ_SURE_MARGIN = 0.3
_SEQ_JOIN_SECONDS = 0.5
# When the hands drop and nothing was said since they came up, everything in
# between is read as one sign — with a higher bar, since it may be nothing.
_SPAN_MIN_CONFIDENCE = 0.7
_SPAN_MIN_MARGIN = 0.35
_SPAN_MAX_FRAMES = 150  # ~5 s: longer than any one sign
_SPAN_MIN_FRAMES = 10
# Fingerspelling (see echo.pipeline.spelling): a spelled stretch may run longer
# than one sign; text is said when the reader is at least this sure.
_SPELL_MAX_FRAMES = 330
# Spell mode (the visitor turned on "Spell"): letters read so far are sent while the hands are
# up, every few frames; the final word is read (with letter context) when they drop.
_SPELL_LIVE_EVERY = 8
_SPELL_MODE_MAX_FRAMES = 1200  # 40 s: someone holding each letter takes seconds over it
_SPELL_LIVE_MIN_FRAMES = 12
_SPELL_MODE_MIN_CONFIDENCE = 0.3
# Spelling is deliberate: a word ends when the hands have been down ~0.5 s, not at a few
# frames where the tracker lost the hand mid-word.
_SPELL_MODE_END_ABSENT = 15
_SPELL_MIN_CONFIDENCE = 0.45
_LETTERS_MIN_CONFIDENCE = 0.7  # ISL still letters (echo.pipeline.letters)
# Spelling the sign model never flagged must be clearer, and three letters or more.
_SPELL_UNFLAGGED_CONFIDENCE = 0.7
# A moving sign equal to the one just said, with the hands up all along, is
# the same sign continuing (a long hold split it), not a repetition.
_REPEAT_SECONDS = 2.0
# The hand tracker often loses fast-moving hands for a few frames mid-sign;
# only a longer absence counts as the hands going down (a real new sign).
_HANDS_DOWN_FRAMES = 10
# A person's own taught signs: fingerprint similarity needed (and a little
# more for a piece spoken before the sign has finished).
_PERSONAL_SIMILARITY = 0.80
_PERSONAL_SURE_EXTRA = 0.04
# A hand shape said this shortly before a moving sign in the same raise of the
# hands was the sign's starting shape: it is withdrawn.
_SHAPE_RETRACT_SECONDS = 2.0


_TEACH_MAX_FRAMES = 300  # one taught sign: at most ~10 s of frames
_FLUENT_MIN_CONFIDENCE = 0.5  # continuous reader: say a word at this certainty or more
_FLUENT_SHAPE_STILL_SECONDS = 0.6  # fluent mode: hands still this long before a hand shape counts
# HELLO as most people make it: an open palm held up, still.  The moving-sign model knows HELLO too,
# so an open hand is normally left to it (many signs start with an open hand); a palm raised above
# the shoulders and held still this long is a greeting, not the start of another sign.
_HELLO_HOLD_SECONDS = 1.0


def _hand_raised(raw: np.ndarray) -> bool:
    """A visible hand's palm is above the shoulder line (True when the shoulders aren't seen)."""
    v = np.asarray(raw, dtype=np.float32)
    shoulders = v[141:147].reshape(2, 3)  # pose points 11 and 12 (Echo's points 47 and 48)
    if not np.all(np.any(shoulders[:, :2] != 0, axis=1)):
        return True
    line = float(shoulders[:, 1].mean())
    for start in (0, 63):
        hand = v[start : start + 63].reshape(21, 3)
        if np.any(hand[:, :2] != 0) and float(hand[[0, 5, 9, 13, 17], 1].mean()) < line:
            return True
    return False


def _vocab_key(word: str) -> str:
    """'thank_you', 'thankyou' and 'Thank You' are the same word."""
    return word.lower().replace("_", "").replace(" ", "").replace("-", "")


def _validate_threshold(value: Any) -> float:
    try:
        thresh = float(value)
    except (TypeError, ValueError):
        raise ValueError("confidence_threshold must be a number") from None
    if not np.isfinite(thresh):
        raise ValueError("confidence_threshold must be finite")
    return max(0.05, min(0.99, thresh))


# ======================================================================
# Shared pipeline
# ======================================================================


class RealtimePipeline:
    """Shared model/translator resources plus a factory for per-stream sessions."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: dict | None = None,
        use_onnx: bool = True,
        language: str = "asl",
        confidence_threshold: float = 0.8,
        translate: bool = True,
        max_sessions: int | None = None,
    ) -> None:
        self._config = config or {}
        self._default_language = _validate_sign_language(language)
        self._default_threshold = _validate_threshold(
            self._config.get("model", {}).get("confidence_threshold", confidence_threshold)
        )
        api_cfg = self._config.get("api", {})
        self._max_sessions = int(max_sessions or api_cfg.get("max_sessions", 8))
        # Sessions whose browser can't track hands send camera images and use
        # a server-side MediaPipe instance; those are expensive, so cap them.
        # 0 turns it off (public server: camera images never leave the visitor's device).
        self._max_server_tracking = max(0, min(self._max_sessions, int(api_cfg.get("max_server_tracking", 4))))
        self._tracking_in_use = 0

        # ---- Model configuration ----
        model_cfg = self._config.get("model", {})
        self._seq_len: int = model_cfg.get("sequence_length", 30)
        self._feature_dim: int = model_cfg.get("feature_dim", 189)
        self._num_classes: int = model_cfg.get(f"num_classes_{self._default_language}", 100)

        paths_cfg = self._config.get("paths", {})
        custom_dir = paths_cfg.get("custom_data_dir", "data/custom")
        self._gesture_recognizer = SignGestureRecognizer(
            custom_dir=custom_dir,
            language=self._default_language,
            model_dir=paths_cfg.get("model_dir", "models"),
        )
        # Moving-sign models, one per sign language (models/<lang>_signs.onnx),
        # and one real example of each sign for the dictionary.
        self._sequence_models: dict[str, SequenceModel] = {}
        self._spelling_models: dict[str, SpellingModel] = {}
        # Continuous readers: fluent signing without pauses (models/<lang>_continuous.onnx).
        self._continuous_models: dict[str, ContinuousModel] = {}
        self._models_dir = Path(paths_cfg.get("model_dir", "models"))
        # Letters held still: all of ISL's spelling, and ASL as learners spell (models/<lang>_letters.npz).
        self._letters_models: dict[str, LettersModel] = {}
        for lang in sorted(SUPPORTED_SIGN_LANGUAGES):
            letters = LettersModel.load(self._models_dir, lang)
            if letters is not None:
                self._letters_models[lang] = letters
                logger.info("%s held letters: %d letters", lang.upper(), len(letters.labels))
        self._word_prior = load_word_prior(self._models_dir)
        self._sign_demos: dict[str, dict[str, np.ndarray]] = {}
        self._shape_demos: dict[str, np.ndarray] = {}
        shape_path = Path(paths_cfg.get("model_dir", "models")) / "handshape_demos.npz"
        if shape_path.exists():
            with np.load(shape_path, allow_pickle=False) as demos:
                self._shape_demos = {k: demos[k] for k in demos.files}
        for lang in sorted(SUPPORTED_SIGN_LANGUAGES):
            demo_path = Path(paths_cfg.get("model_dir", "models")) / f"{lang}_sign_demos.npz"
            if demo_path.exists():
                try:
                    with np.load(demo_path, allow_pickle=False) as demos:
                        self._sign_demos[lang] = {k: demos[k] for k in demos.files}
                except Exception:
                    logger.warning("Could not read %s", demo_path)
            cont = ContinuousModel.load(paths_cfg.get("model_dir", "models"), lang)
            if cont is not None:
                self._continuous_models[lang] = cont
                logger.info(
                    "%s continuous reader: %d signs, word error %.1f%% on unseen signers",
                    lang.upper(),
                    len(cont.labels),
                    100 * cont.meta.get("test_word_error_rate", 1.0),
                )
            spell = SpellingModel.load(paths_cfg.get("model_dir", "models"), lang)
            if spell is not None:
                self._spelling_models[lang] = spell
                logger.info(
                    "%s fingerspelling reader: %.1f%% characters right for unseen signers",
                    lang.upper(),
                    100 * spell.meta.get("test_char_accuracy", 0.0),
                )
            seq_model = SequenceModel.load(paths_cfg.get("model_dir", "models"), lang)
            if seq_model is not None:
                self._sequence_models[lang] = seq_model
                logger.info(
                    "%s moving-sign model: %d signs, %.1f%% top-1 on held-out clips",
                    lang.upper(),
                    len(seq_model.labels),
                    100 * seq_model.meta.get("test_top1", 0.0),
                )
        # A person's own recorded versions of signs (see echo.pipeline.personal).
        self._personal = PersonalSigns(custom_dir)
        try:
            self._personal.load(self._sequence_models)
        except Exception:
            logger.exception("Could not load personal signs")

        # ---- Model loading ----
        self._model = None
        self._onnx_session = None
        self._onnx_input_name: str | None = None
        self._has_trained_model = False
        self._torch_lock = threading.Lock()
        self._label_map: dict[int, str] = {}

        if model_path is not None:
            self._load_model(Path(model_path), use_onnx)

        if not self._has_trained_model:
            vocab = self._gesture_recognizer.get_vocabulary()
            self._label_map = {i: sign for i, sign in enumerate(vocab)}
            self._num_classes = len(vocab)
            info = self.handshape_model_info
            logger.info(
                "Pipeline ready: hand-shape model %s, %d signs",
                f"({info['test_accuracy']:.1%} on unseen people)" if info else "MISSING",
                self._num_classes,
            )

        # ---- Translator ----
        self._translator = self._create_translator() if translate else None
        self._default_targets: list[str] = list(self._translator.target_languages) if self._translator else []

        # ---- Extractor pool & session registry ----
        self._pool_lock = threading.Lock()
        self._idle_extractors: list[Any] = []
        self._sessions: set[TranslationSession] = set()
        self._extractor_backend = "unknown"
        self._extractor_error: str | None = None
        if self._max_server_tracking == 0:
            # Every browser tracks hands itself (public server): no server-side
            # MediaPipe at all, so it doesn't need to be installed.
            self._extractor_backend = "browser"
        else:
            # Create one extractor eagerly so readiness reflects reality and the
            # first user doesn't pay MediaPipe start-up cost.
            self._idle_extractors.append(self._new_extractor())
        self._default_session: TranslationSession | None = None

        # ---- Aggregate stats ----
        self._stats_lock = threading.Lock()
        self._frame_count = 0
        self._prediction_count = 0
        self._total_latency = 0.0
        # (timestamp, latency_s) of recent real frames for windowed fps/latency
        self._recent: deque[tuple[float, float]] = deque(maxlen=4096)
        self._start_time = time.monotonic()

    # ==================================================================
    # Component factories
    # ==================================================================

    def _new_extractor(self) -> Any:
        try:
            from echo.core.landmark_extractor import LandmarkExtractor

            landmarks_cfg = self._config.get("landmarks", {})
            extractor = LandmarkExtractor(
                min_detection_confidence=landmarks_cfg.get("min_detection_confidence", 0.6),
                min_tracking_confidence=landmarks_cfg.get("min_tracking_confidence", 0.5),
                pose_indices=landmarks_cfg.get("pose_indices"),
                face_indices=landmarks_cfg.get("face_indices"),
            )
            self._extractor_backend = getattr(extractor, "_backend", "unknown")
            if self._extractor_backend == "none":
                self._extractor_error = "MediaPipe backend unavailable"
            return extractor
        except Exception as exc:
            logger.error("LandmarkExtractor unavailable (%s) — sessions will see no landmarks", exc)
            self._extractor_backend = "none"
            self._extractor_error = str(exc)
            return _StubExtractor(self._feature_dim)

    def _create_translator(self) -> Any:
        try:
            from echo.translation.translator import MultilingualTranslator

            target_langs = self._config.get("translation", {}).get("target_langs") or [
                "hi",
                "es",
                "fr",
                "de",
                "ja",
                "ar",
            ]
            return MultilingualTranslator(target_languages=target_langs)
        except Exception as exc:
            logger.warning("MultilingualTranslator unavailable (%s)", exc)
            return None

    def _acquire_extractor(self) -> Any:
        with self._pool_lock:
            if self._idle_extractors:
                return self._idle_extractors.pop()
        return self._new_extractor()

    def _release_extractor(self, extractor: Any) -> None:
        with self._pool_lock:
            if len(self._idle_extractors) < self._max_sessions:
                self._idle_extractors.append(extractor)
                return
        if hasattr(extractor, "close"):
            extractor.close()

    # ==================================================================
    # Model loading
    # ==================================================================

    def _load_model(self, model_path: Path, use_onnx: bool) -> None:
        if not model_path.exists():
            logger.warning("Model file %s not found — using geometric mode", model_path)
            return

        if use_onnx and model_path.suffix == ".onnx":
            self._load_onnx(model_path)
        else:
            self._load_pytorch(model_path)

    def _load_onnx(self, path: Path) -> None:
        try:
            import onnxruntime as ort

            self._onnx_session = ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"],
            )
            self._onnx_input_name = self._onnx_session.get_inputs()[0].name
            self._has_trained_model = True
            self._load_label_map_sidecar(path)
            logger.info("ONNX model loaded from %s", path)
        except Exception as exc:
            logger.error("Failed to load ONNX model: %s", exc)

    def _load_label_map_sidecar(self, model_path: Path) -> None:
        """Load ``<model>.labels.json`` or ``label_map.json`` next to an ONNX model."""
        import json

        for candidate in (
            model_path.with_suffix(".labels.json"),
            model_path.parent / "label_map.json",
        ):
            if candidate.exists():
                try:
                    lmap = json.loads(candidate.read_text(encoding="utf-8"))
                    self._label_map = self._normalise_label_map(lmap)
                    return
                except Exception as exc:
                    logger.warning("Could not read label map %s: %s", candidate, exc)
        logger.warning(
            "No label map found for %s — predictions will be reported as class_<n>",
            model_path,
        )

    @staticmethod
    def _normalise_label_map(lmap: dict) -> dict[int, str]:
        if not lmap:
            return {}
        first_k = next(iter(lmap.keys()))
        if isinstance(first_k, str) and not first_k.isdigit():
            return {int(v): str(k) for k, v in lmap.items()}
        return {int(k): str(v) for k, v in lmap.items()}

    def _load_pytorch(self, path: Path) -> None:
        try:
            import torch

            # weights_only=False is required for the label map; only load
            # checkpoints you produced yourself.
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                from echo.models.lstm_classifier import EchoLSTM

                state_dict = checkpoint["model_state_dict"]
                inferred_classes = (
                    state_dict["fc3.weight"].shape[0] if "fc3.weight" in state_dict else self._num_classes
                )
                self._num_classes = inferred_classes
                hidden = self._config.get("model", {}).get("lstm_hidden", 256)
                self._model = EchoLSTM(
                    num_classes=inferred_classes,
                    input_dim=self._feature_dim,
                    seq_len=self._seq_len,
                    lstm1_hidden=hidden,
                    lstm2_hidden=hidden // 2,
                    num_heads=self._config.get("model", {}).get("attention_heads", 4),
                    dropout_lstm=self._config.get("model", {}).get("dropout", 0.3),
                )
                self._model.load_state_dict(state_dict)
                if checkpoint.get("label_map"):
                    self._label_map = self._normalise_label_map(checkpoint["label_map"])
            else:
                self._model = checkpoint
            if hasattr(self._model, "eval"):
                self._model.eval()
            self._has_trained_model = True
            logger.info("PyTorch model loaded from %s", path)
        except Exception as exc:
            logger.error("Failed to load PyTorch model: %s", exc)

    # ==================================================================
    # Sessions
    # ==================================================================

    def create_session(
        self,
        language: str | None = None,
        confidence_threshold: float | None = None,
        target_languages: list[str] | None = None,
    ) -> TranslationSession:
        """Create an isolated per-stream session.

        Raises :class:`SessionLimitError` when ``max_sessions`` are live.
        """
        with self._pool_lock:
            if len(self._sessions) >= self._max_sessions:
                raise SessionLimitError(f"server is at capacity ({self._max_sessions} sessions)")
            # Reserve the slot before the (slow) extractor acquisition.
            placeholder = object()
            self._sessions.add(placeholder)  # type: ignore[arg-type]
        try:
            session = TranslationSession(
                pipeline=self,
                extractor=None,  # acquired lazily, only if images are sent
                language=language or self._default_language,
                confidence_threshold=(
                    self._default_threshold if confidence_threshold is None else confidence_threshold
                ),
                target_languages=target_languages or self._default_targets,
            )
        except Exception:
            with self._pool_lock:
                self._sessions.discard(placeholder)  # type: ignore[arg-type]
            raise
        with self._pool_lock:
            self._sessions.discard(placeholder)  # type: ignore[arg-type]
            self._sessions.add(session)
        return session

    def _checkout_tracking_extractor(self) -> Any:
        """Reserve a server-side tracker for one session (bounded)."""
        with self._pool_lock:
            if self._tracking_in_use >= self._max_server_tracking:
                raise TrackingBusyError(f"server-side hand tracking is at capacity ({self._max_server_tracking})")
            self._tracking_in_use += 1
        try:
            return self._acquire_extractor()
        except Exception:
            with self._pool_lock:
                self._tracking_in_use -= 1
            raise

    def _release_tracking_extractor(self, extractor: Any) -> None:
        with self._pool_lock:
            self._tracking_in_use = max(0, self._tracking_in_use - 1)
        self._release_extractor(extractor)

    def _on_session_closed(self, session: TranslationSession, extractor: Any) -> None:
        with self._pool_lock:
            self._sessions.discard(session)
        if extractor is not None:
            self._release_tracking_extractor(extractor)

    @property
    def active_sessions(self) -> int:
        with self._pool_lock:
            return len(self._sessions)

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    def _get_default_session(self) -> TranslationSession:
        if self._default_session is None or self._default_session.closed:
            self._default_session = self.create_session()
        return self._default_session

    # Backwards-compatible single-stream API (scripts / notebooks).
    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        return self._get_default_session().process_frame(frame)

    def process_frame_bytes(self, frame_bytes: bytes) -> dict[str, Any]:
        return self._get_default_session().process_frame_bytes(frame_bytes)

    # ==================================================================
    # Inference (shared, thread-safe)
    # ==================================================================

    def _run_model_inference(self, sequence: np.ndarray) -> tuple[str | None, float, list[dict[str, Any]]]:
        if self._onnx_session is not None:
            input_data = sequence[np.newaxis, ...].astype(np.float32)
            outputs = self._onnx_session.run(None, {self._onnx_input_name: input_data})
            return self._logits_to_prediction(outputs[0][0])

        if self._model is not None:
            import torch

            with self._torch_lock, torch.no_grad():
                tensor = torch.from_numpy(sequence).unsqueeze(0).float()
                output = self._model(tensor)
                logits = output[0] if isinstance(output, tuple) else output
                logits = logits[0].cpu().numpy()
            return self._logits_to_prediction(logits)

        return None, 0.0, []

    def _logits_to_prediction(self, logits: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
        exp = np.exp(logits - np.max(logits))
        probs = exp / (exp.sum() + 1e-9)
        top_indices = np.argsort(probs)[::-1][:5]

        pred_idx = int(top_indices[0])
        confidence = float(probs[pred_idx])
        label = self._label_map.get(pred_idx, f"class_{pred_idx}")

        top_k = [
            {
                "label": self._label_map.get(int(i), f"class_{i}"),
                "confidence": round(float(probs[i]), 4),
            }
            for i in top_indices
        ]
        return label, confidence, top_k

    def _translate(self, text: str, targets: list[str]) -> dict[str, str]:
        # No target languages = no translation (not "every language").
        if not self._translator or not targets:
            return {}
        return self._translator.translate(text.replace("_", " "), non_blocking=True, target_languages=targets)

    def _record_frame(self, latency_s: float, committed: bool) -> None:
        with self._stats_lock:
            self._frame_count += 1
            self._total_latency += latency_s
            self._recent.append((time.monotonic(), latency_s))
            if committed:
                self._prediction_count += 1

    # ==================================================================
    # Simulation (UI testing only — gated by the API layer)
    # ==================================================================

    def simulate_prediction(self) -> dict[str, Any]:
        """Generate a simulated prediction for camera-free UI testing."""
        vocab = self.get_sign_labels() or ["hello", "thank_you", "i_love_you", "yes", "good"]
        label = random.choice(vocab)
        confidence = round(random.uniform(0.86, 0.98), 4)
        # Simulations are not real frames: they must not skew fps / latency.
        landmarks = [
            {
                "x": round(0.4 + 0.2 * (i % 5) / 5 + random.uniform(-0.01, 0.01), 4),
                "y": round(0.3 + 0.3 * (i // 5) / 5 + random.uniform(-0.01, 0.01), 4),
            }
            for i in range(21)
        ]
        return {
            "landmarks_found": True,
            "sign": label,
            "confidence": confidence,
            "top_k": [{"label": label, "confidence": confidence}],
            "translation": self._translate(label, self._default_targets),
            "landmarks": landmarks,
            "fps": 30.0,
            "latency_ms": 12.0,
            "commit": True,
            "demo_mode": self.demo_mode,
            "simulated": True,
        }

    # ==================================================================
    # Stats & controls
    # ==================================================================

    def get_stats(self) -> dict[str, Any]:
        window = 5.0
        with self._stats_lock:
            now = time.monotonic()
            elapsed = max(now - self._start_time, 1e-6)
            recent = [lat for t, lat in self._recent if now - t <= window]
            # Throughput over the last few seconds, across all sessions.
            fps = len(recent) / min(window, elapsed) if recent else 0.0
            if recent:
                avg_latency = sum(recent) / len(recent) * 1000
            elif self._frame_count:
                avg_latency = self._total_latency / self._frame_count * 1000
            else:
                avg_latency = 0.0
            frames, preds = self._frame_count, self._prediction_count
        return {
            "fps": round(fps, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "total_frames": frames,
            "prediction_count": preds,
            "demo_mode": self.demo_mode,
            "language": self._default_language,
            "uptime_seconds": round(elapsed, 1),
            "active_sessions": self.active_sessions,
            "max_sessions": self._max_sessions,
            "server_tracking_sessions": self._tracking_in_use,
            "max_server_tracking": self._max_server_tracking,
        }

    @property
    def handshape_model_info(self) -> dict[str, Any] | None:
        """Summary of the loaded hand-shape model, or None if there is none."""
        model = self._gesture_recognizer.model
        if model is None:
            return None
        meta = model.meta or {}
        return {
            "test_accuracy": float(meta.get("test_accuracy", 0.0)),
            "test_hands": int(meta.get("test_hands", 0)),
            "test_people": int(meta.get("test_people", 0)),
            "trained_at": meta.get("trained_at"),
            "credit": meta.get("credit"),
        }

    @property
    def sequence_model_info(self) -> dict[str, dict[str, Any]]:
        """Per language: size and held-out accuracy of the moving-sign model."""
        out = {}
        for lang, m in self._sequence_models.items():
            out[lang] = {
                "signs": len(m.labels),
                "test_top1": float(m.meta.get("test_top1", 0.0)),
                "test_top5": float(m.meta.get("test_top5", 0.0)),
                "test_clips": int(m.meta.get("test_clips", 0)),
                "unseen_signers": bool(m.meta.get("test_is_unseen_signers", False)),
                "live_right_when_spoke": float(m.meta.get("live_eval", {}).get("right_when_it_spoke", 0.0)),
                "live_said_right_sign": float(m.meta.get("live_eval", {}).get("said_the_right_sign", 0.0)),
                "credit": m.meta.get("credit"),
            }
        return out

    @property
    def spelling_model_info(self) -> dict[str, dict[str, Any]]:
        """Per language: held-out score of the fingerspelling reader."""
        return {
            lang: {
                "char_accuracy": float(m.meta.get("test_char_accuracy", 0.0)),
                "exact_phrases": float(m.meta.get("test_exact_phrases", 0.0)),
                "test_phrases": int(m.meta.get("test_phrases", 0)),
                "unseen_signers": bool(m.meta.get("test_is_unseen_signers", False)),
                "credit": m.meta.get("credit"),
            }
            for lang, m in self._spelling_models.items()
        }

    def dictionary(self, language: str) -> dict[str, Any]:
        """Every sign Echo knows in *language*, how it's recognised, and credit."""
        lang = _validate_sign_language(language)
        seq = self._sequence_models.get(lang)
        demos = self._sign_demos.get(lang, {})
        entries: dict[str, dict[str, Any]] = {}
        if seq is not None:
            acc = seq.meta.get("per_class_accuracy", {})
            for w in seq.labels:
                if w == SPELLING_LABEL:
                    continue
                entries[w] = {"sign": w, "kind": "moving", "demo": w in demos, "accuracy": acc.get(w)}
        for w in self._gesture_recognizer.get_vocabulary(lang):
            entries.setdefault(
                w, {"sign": w, "kind": "shape", "accuracy": None, "demo": self._shape_for(lang, w) in self._shape_demos}
            )
        return {
            "language": lang,
            "signs": sorted(entries.values(), key=lambda e: e["sign"].lower()),
            "credit": seq.meta.get("credit") if seq is not None else None,
        }

    @staticmethod
    def _shape_for(lang: str, sign: str) -> str | None:
        """Which hand shape a still sign is made with."""
        from echo.pipeline.gesture_recognizer import _SHAPE_SIGN

        for shape, word in _SHAPE_SIGN.get(lang, {}).items():
            if word == sign:
                return shape
        return {"hello": "open_hand", "thank_you": "open_hand", "please": "open_hand", "i_love_you": "ily"}.get(sign)

    def sign_demo(self, language: str, sign: str) -> np.ndarray | None:
        """(T, 63, 2) points of a real person making *sign*, or None.

        Moving signs replay a real signer from the training datasets; still
        hand shapes show one real hand (HaGRID) as a single frame.
        """
        lang = _validate_sign_language(language)
        clip = self._sign_demos.get(lang, {}).get(sign)
        if clip is not None:
            return clip
        hand = self._shape_demos.get(self._shape_for(lang, sign) or "")
        if hand is None:
            return None
        frame = np.zeros((1, 63, 2), dtype=np.float32)
        frame[0, 21:42] = hand.astype(np.float32) * 0.1 + np.array([0.5, 0.42], dtype=np.float32)
        return frame

    @property
    def demo_mode(self) -> bool:
        """True when no trained sign model is loaded (geometric recognizer only)."""
        return not (self._has_trained_model or self._sequence_models)

    @property
    def has_frame_classifier(self) -> bool:
        """True when the legacy single-frame classifier (model_path) is loaded."""
        return self._has_trained_model

    @property
    def extractor_backend(self) -> str:
        return self._extractor_backend

    @property
    def extractor_error(self) -> str | None:
        return self._extractor_error

    @property
    def ready(self) -> bool:
        return self._extractor_backend not in {"none", "unknown"}

    @property
    def label_map(self) -> dict[int, str]:
        return dict(self._label_map)

    def get_sign_labels(self, language: str | None = None) -> list[str]:
        if self._has_trained_model and self._label_map:
            return [self._label_map[k] for k in sorted(self._label_map)]
        vocab = self._gesture_recognizer.get_vocabulary(language)
        lang = (language or self._default_language).lower()
        seq = self._sequence_models.get(lang)
        if seq is not None:
            vocab = vocab + [w for w in seq.labels if w not in vocab and w != SPELLING_LABEL]
        return vocab

    def reload_continuous(self, language: str) -> bool:
        """Load ``models/<language>_continuous.onnx`` again (after personal adaptation).

        Sessions notice the new model on their next frame and start a fresh reader.
        """
        cont = ContinuousModel.load(self._models_dir, language)
        if cont is None:
            return False
        self._continuous_models[language] = cont
        logger.info("%s continuous reader reloaded: %d signs", language.upper(), len(cont.labels))
        return True

    def reload_custom_signs(self) -> int:
        count = self._gesture_recognizer.reload_custom_prototypes()
        try:
            count += self._personal.load(self._sequence_models)
        except Exception:
            logger.exception("Could not reload personal signs")
        if not self._has_trained_model:
            vocab = self._gesture_recognizer.get_vocabulary()
            self._label_map = {i: sign for i, sign in enumerate(vocab)}
            self._num_classes = len(vocab)
        return count

    # Defaults applied to *new* sessions (and the compat default session).
    def set_confidence_threshold(self, threshold: float) -> None:
        self._default_threshold = _validate_threshold(threshold)
        if self._default_session and not self._default_session.closed:
            self._default_session.update_settings(confidence_threshold=threshold)

    def set_language(self, language: str) -> None:
        self._default_language = _validate_sign_language(language)
        if self._default_session and not self._default_session.closed:
            self._default_session.update_settings(sign_language=language)

    def set_target_languages(self, target_langs: list[str]) -> None:
        self._default_targets = _validate_target_languages(target_langs)
        if self._default_session and not self._default_session.closed:
            self._default_session.update_settings(target_languages=target_langs)

    def reset(self) -> None:
        if self._default_session and not self._default_session.closed:
            self._default_session.reset()

    def cleanup(self) -> None:
        with self._pool_lock:
            sessions = [s for s in self._sessions if isinstance(s, TranslationSession)]
        for session in sessions:
            session.close()
        with self._pool_lock:
            idle, self._idle_extractors = self._idle_extractors, []
        for extractor in idle:
            if hasattr(extractor, "close"):
                extractor.close()


# ======================================================================
# Per-stream session
# ======================================================================


class TranslationSession:
    """Isolated recognition state for one video stream (one WebSocket)."""

    def __init__(
        self,
        pipeline: RealtimePipeline,
        extractor: Any,
        language: str,
        confidence_threshold: float,
        target_languages: list[str],
    ) -> None:
        self._pipeline = pipeline
        self._extractor = extractor
        self._lock = threading.Lock()
        self.closed = False
        # Steady 30 fps from any camera/device speed (see process_landmarks).

        self.language = _validate_sign_language(language)
        self.confidence_threshold = _validate_threshold(confidence_threshold)
        self.target_languages = _validate_target_languages(target_languages) if target_languages else []

        self._preprocessor = self._create_preprocessor(pipeline._feature_dim)
        self._buffer = self._create_buffer(pipeline._seq_len, pipeline._feature_dim)

        self.video_aspect: float | None = None  # camera height / width

        # Moving signs: the segmenter cuts the stream into single-sign clips.
        self._segmenter = SignSegmenter()
        self._last_clip_top_k: list[dict[str, Any]] = []
        # Fingerprint of the last sign read (for "Not right? tap the right one").
        self._last_clip_emb: np.ndarray | None = None
        self._last_clip_lang = ""
        self._static_blocked = False  # a moving sign just ended: don't re-read the final pose
        # The last piece of a moving sign, kept briefly in case the sign continues.
        self._piece: np.ndarray | None = None
        self._piece_time = 0.0
        self._piece_said: str | None = None  # what that piece was spoken as, if anything
        self._last_clip_len = 0
        # Every frame since the hands came into view (see _span_sign).
        self._span: list[np.ndarray] = []
        self._span_said = False
        self._span_absent = 0
        self._spelling = False  # this raise of the hands looks like fingerspelling
        self._hit_kind = "sign"  # what the last spoken thing was: sign / spelled
        self._absent_run = 0
        self._hands_gone_since_commit = True
        self._shape_word: tuple[str, float] | None = None  # last hand-shape word said
        # The face: questions and feelings (see echo.pipeline.expression).
        self._expression = ExpressionReader()
        # Words -> sentences (finished when the signer pauses).
        self._sentence = SentenceBuilder()
        self._unsaid_frames = 0  # signing frames since the last spoken word
        # Fluent signing: the continuous reader names signs without pauses.
        self.fluent = False  # the browser turns it on (setting "Fluent signing")
        self.spell_mode = False  # the browser's "Spell" switch: read everything as letters
        self._spell_buf: list[np.ndarray] = []
        self._spell_absent = 0
        self._spell_read_at = 0
        self._reader: ContinuousReader | None = None
        self._reader_lang: str | None = None
        self._fluent_queue: deque[tuple[str, float, str]] = deque()
        self._moved_at = -1e9  # last time the hands were moving (fluent mode: no shape words soon after)

        # Hold-to-commit state (see _update_hold)
        self._candidate: str | None = None
        self._candidate_hits = 0
        self._candidate_misses = 0
        self._candidate_since = 0.0
        self._empty_hand_streak = 0
        self._last_committed_sign: str | None = None
        self._last_commit_time = 0.0
        self._armed = True  # may the last committed sign be said again?
        self._last_sign_seen = 0.0

        # "Teach Echo": signs this visitor taught, kept for this connection only.
        self._mine = SessionSigns()
        self._teach_frames: list[np.ndarray] | None = None
        self._teach_label = ""

        # Per-session stats
        self._frame_times: deque[float] = deque(maxlen=30)
        self._latencies: deque[float] = deque(maxlen=30)

    @staticmethod
    def _create_preprocessor(feature_dim: int) -> Any:
        try:
            from echo.core.preprocessor import Preprocessor

            return Preprocessor(feature_dim=feature_dim)
        except Exception as exc:
            logger.warning("Preprocessor unavailable (%s) — using passthrough", exc)
            return _StubPreprocessor()

    @staticmethod
    def _create_buffer(seq_len: int, feature_dim: int) -> Any:
        try:
            from echo.core.sequence_buffer import SequenceBuffer

            return SequenceBuffer(max_length=seq_len, feature_dim=feature_dim)
        except Exception as exc:
            logger.warning("SequenceBuffer unavailable (%s) — using stub", exc)
            return _StubBuffer(seq_len)

    @property
    def _moving_vocab(self) -> frozenset[str]:
        """Words the moving-sign model for this language can name."""
        model = self._pipeline._sequence_models.get(self.language)
        if model is None:
            return frozenset()
        cached = getattr(model, "_echo_vocab_keys", None)
        if cached is None:
            cached = frozenset(_vocab_key(w) for w in model.labels)
            model._echo_vocab_keys = cached
        return cached

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def update_settings(
        self,
        sign_language: Any = None,
        target_languages: Any = None,
        confidence_threshold: Any = None,
        video_aspect: Any = None,
        fluent: Any = None,
        spell: Any = None,
    ) -> None:
        """Validate and apply settings. Raises ``ValueError`` on bad input."""
        if fluent is not None and not isinstance(fluent, bool):
            raise ValueError("fluent must be true or false")
        if spell is not None and not isinstance(spell, bool):
            raise ValueError("spell must be true or false")
        lang = _validate_sign_language(sign_language) if sign_language is not None else None
        targets = _validate_target_languages(target_languages) if target_languages is not None else None
        thresh = _validate_threshold(confidence_threshold) if confidence_threshold is not None else None
        aspect = _validate_aspect(video_aspect) if video_aspect is not None else None
        with self._lock:
            if aspect is not None:
                self.video_aspect = aspect
            if lang is not None and lang != self.language:
                self.language = lang
                self._reset_locked()
            if targets is not None:
                self.target_languages = targets
            if thresh is not None:
                self.confidence_threshold = thresh
            if fluent is not None and fluent != self.fluent:
                self.fluent = fluent
                self._reset_locked()
            if spell is not None and spell != self.spell_mode:
                self.spell_mode = spell
                self._spell_buf, self._spell_absent, self._spell_read_at = [], 0, 0

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Track hands in a BGR frame on the server, then recognise the sign.

        Raises :class:`TrackingBusyError` if no server-side tracker is free.
        """
        if self.closed:
            raise RuntimeError("session is closed")
        if self._extractor is None:
            extractor = self._pipeline._checkout_tracking_extractor()
            with self._lock:
                if self._extractor is None and not self.closed:
                    self._extractor = extractor
                    extractor = None
            if extractor is not None:  # lost a race, or closed meanwhile
                self._pipeline._release_tracking_extractor(extractor)
        return self._process(frame=frame)

    def process_landmarks(self, raw_landmarks: np.ndarray, face: np.ndarray | None = None) -> dict[str, Any]:
        """Recognise the sign from a landmark vector tracked in the browser.

        ``face`` optionally carries the face's blendshape scores
        (:data:`echo.pipeline.expression.FACE_CHANNELS`).
        """
        if self.closed:
            raise RuntimeError("session is closed")
        return self._process(raw=np.asarray(raw_landmarks, dtype=np.float32), face=face)

    def _process(
        self,
        frame: np.ndarray | None = None,
        raw: np.ndarray | None = None,
        face: np.ndarray | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        result: dict[str, Any] = {
            "landmarks_found": False,
            "prediction": None,
            "confidence": 0.0,
            "top_k": [],
            "translated_text": {},
            "raw_landmarks": None,
            "commit": False,
        }
        p = self._pipeline

        with self._lock:
            self._frame_times.append(time.monotonic())
            try:
                if raw is not None:
                    raw_landmarks = raw
                elif self._extractor is not None:
                    raw_landmarks = self._extractor.extract(frame)
                else:
                    raise RuntimeError("session is closed")
                if raw_landmarks is None:
                    return result

                now = time.monotonic()
                aspect = self.video_aspect or DEFAULT_ASPECT
                has_hands = bool(np.any(raw_landmarks[:126] != 0.0))
                self._absent_run = 0 if has_hands else self._absent_run + 1
                if self._absent_run > SignSegmenter.END_ABSENT:
                    self._shape_word = None
                if self._absent_run > _HANDS_DOWN_FRAMES:
                    self._hands_gone_since_commit = True

                if self.spell_mode:
                    return self._spell_step(raw_landmarks, has_hands, now, aspect, result)

                # Moving signs: finished clips are classified as a whole.
                clip = self._segmenter.feed(raw_landmarks, now, aspect)
                if self._segmenter.moving or not has_hands:
                    self._static_blocked = False
                signing = has_hands and (
                    self._segmenter.recording or self._segmenter.moving or self._candidate is not None
                )
                self._expression.feed(face, signing)
                busy = signing or (self._piece is not None and self._piece_said is None)
                if busy:
                    self._unsaid_frames += 1
                elif self._unsaid_frames >= 10:
                    # Signing stopped without a word for it: keep what the face said.
                    self._sentence.set_tail(self._expression.read(self._unsaid_frames + 8))
                    self._unsaid_frames = 0
                if self._sentence.due(now, busy):
                    result["sentence"] = self._sentence.finish()
                reader = self._fluent_reader()
                if reader is not None:
                    # Fluent signing: words come from the continuous reader,
                    # one per frame when several are ready at once.
                    self._fluent_queue.extend(reader.feed(raw_landmarks, aspect))
                    hit = None
                    if self._fluent_queue:
                        word, conf, kind = self._fluent_queue.popleft()
                        hit = (word, conf, [{"label": word, "confidence": round(conf, 4)}])
                        self._hit_kind = kind
                        self._last_clip_len = 20
                        self._last_clip_top_k = hit[2]
                        self._hands_gone_since_commit = True  # the reader already avoids repeats
                else:
                    hit = self._moving_sign(clip, now, aspect, has_hands)
                    if hit is None:
                        hit = self._span_sign(raw_landmarks, has_hands, aspect)
                if hit is not None and (
                    hit[0] == self._last_committed_sign
                    and not self._hands_gone_since_commit
                    and now - self._last_commit_time < _REPEAT_SECONDS
                ):
                    self._last_commit_time = now  # the same sign, still going
                    self._static_blocked = True
                    hit = None
                if hit is not None:
                    self._span_said = True
                    label, conf, top_k = hit
                    kind, self._hit_kind = self._hit_kind, "sign"
                    if kind == "spelled":
                        result["kind"] = "spelled"
                    result["clip_top_k"] = self._last_clip_top_k
                    shape = self._shape_word
                    if shape and shape[0] != label and now - shape[1] < _SHAPE_RETRACT_SECONDS:
                        result["retract"] = shape[0]
                        self._sentence.retract(shape[0])
                    self._shape_word = None
                    self._hands_gone_since_commit = False
                    result["expression"] = self._expression.read(self._last_clip_len, label)
                    self._sentence.add(label, result["expression"], now, kind=kind)
                    self._unsaid_frames = 0
                    result.update(prediction=label, confidence=round(conf, 4), top_k=top_k, commit=True)
                    result["translated_text"] = p._translate(label, self.target_languages)
                    result["landmarks_found"] = has_hands
                    self._last_committed_sign = label
                    self._last_commit_time = now
                    self._armed = False
                    self._static_blocked = True
                    self._candidate, self._candidate_hits = None, 0
                    if has_hands:
                        result["raw_landmarks"] = raw_landmarks
                    return result
                if clip is not None:
                    result["clip_top_k"] = self._last_clip_top_k

                if not has_hands:
                    self._empty_hand_streak += 1
                    self._update_hold(None, now)
                    if self._empty_hand_streak >= 3:
                        self._armed = True  # hands gone: any sign may be said again
                    return result

                self._empty_hand_streak = 0
                result["landmarks_found"] = True
                result["raw_landmarks"] = raw_landmarks

                if p._has_trained_model:
                    compute_vel = p._feature_dim == 378
                    try:
                        features = self._preprocessor.process(raw_landmarks, compute_velocity=compute_vel)
                    except TypeError:
                        features = self._preprocessor.process(raw_landmarks)
                    self._buffer.add_frame(features)

                if p._has_trained_model and self._buffer.is_ready():
                    pred_label, confidence, top_k = p._run_model_inference(self._buffer.get_sequence())
                else:
                    pred_label, confidence, top_k = p._gesture_recognizer.predict(
                        raw_landmarks, language=self.language, aspect=self.video_aspect
                    )

                threshold = max(self.confidence_threshold, _MIN_COMMIT_CONFIDENCE)
                sign = pred_label if (pred_label and confidence >= threshold) else None
                # A word the moving-sign model knows is left to it: that model
                # sees the whole sign, a still shape is only its first moment
                # (THANK YOU starts as the open hand that would read HELLO).
                held_hello = sign == "hello" and _hand_raised(raw_landmarks)
                if (
                    sign
                    and sign not in HELD_SIGNS
                    and not held_hello
                    and self._moving_vocab
                    and _vocab_key(sign) in self._moving_vocab
                ):
                    sign = None
                # Hand shapes count only while the hand is still: a shape
                # passed through mid-movement is part of a moving sign.
                if self._segmenter.recording or self._segmenter.moving or self._spelling:
                    sign = None
                # Fluent signing: a hand shape is a word only when the hand is
                # really held still (not a moment inside a flowing sign such as
                # PLEASE's circle), and never while someone is fingerspelling.
                if self._segmenter.moving:
                    self._moved_at = now
                if reader is not None and (now - self._moved_at < _FLUENT_SHAPE_STILL_SECONDS or reader.spelling):
                    sign = None
                stable = self._update_hold(sign, now)
                if (
                    stable == "hello"
                    and self._moving_vocab
                    and "hello" in self._moving_vocab
                    and now - self._candidate_since < _HELLO_HOLD_SECONDS
                ):
                    stable = None  # a raised open palm: HELLO only once it has been held a moment
                if stable and not self._static_blocked:
                    result["prediction"] = stable
                    result["confidence"] = round(confidence, 4)
                    result["top_k"] = top_k
                    if stable != self._last_committed_sign or self._armed:
                        result["commit"] = True
                        result["expression"] = self._expression.read(15, stable)
                        self._span_said = True
                        self._sentence.add(stable, result["expression"], now)
                        self._unsaid_frames = 0
                        self._shape_word = (stable, now)
                        self._hands_gone_since_commit = False
                        self._last_committed_sign = stable
                        self._last_commit_time = now
                        self._armed = False
                    result["translated_text"] = p._translate(stable, self.target_languages)
                return result
            finally:
                latency = time.perf_counter() - t0
                self._latencies.append(latency)
                p._record_frame(latency, committed=bool(result["commit"]))

    def process_frame_bytes(self, frame_bytes: bytes) -> dict[str, Any]:
        """Decode JPEG/PNG bytes and return a WebSocket-ready payload.

        Raises ``ValueError`` if the bytes are not a decodable image.
        """
        import cv2

        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode image bytes")
        h, w = frame.shape[:2]
        if w > _MAX_FRAME_WIDTH:
            scale = _MAX_FRAME_WIDTH / w
            frame = cv2.resize(frame, (_MAX_FRAME_WIDTH, max(1, int(h * scale))))

        return self._payload(self.process_frame(frame), include_landmarks=True)

    def process_landmarks_payload(self, value: Any, face: Any = None) -> dict[str, Any]:
        """Validate a browser landmark vector and return a WebSocket payload.

        The browser already has the landmarks, so they are not echoed back.
        Raises ``ValueError`` for malformed vectors.
        """
        vec = parse_landmark_vector(value, self._pipeline._feature_dim)
        if self._teach_frames is not None:
            # Recording a sign to teach: keep the frame, say nothing.
            if len(self._teach_frames) < _TEACH_MAX_FRAMES:
                self._teach_frames.append(vec.astype(np.float32))
            hands = bool(np.any(vec[:126] != 0))
            return {"teaching": True, "frames": len(self._teach_frames), "landmarks_found": hands}
        return self._payload(self.process_landmarks(vec, parse_face_vector(face)), include_landmarks=False)

    # ------------------------------------------------------------------
    # Teach Echo: a visitor's own signs (fingerprints only; see SessionSigns)
    # ------------------------------------------------------------------
    def teach(self, command: Any) -> dict[str, Any]:
        """``{"action": "start", "label": ...}`` / ``{"action": "stop"}`` / ``{"action": "cancel"}``
        / ``{"action": "forget", "label": ...}``.  Returns the reply to send."""
        if not isinstance(command, dict):
            raise ValueError("teach must be an object")
        action = command.get("action")
        if action == "start":
            self._teach_label = self._personal_label(self.language, command.get("label"))
            self._teach_frames = []
            return {"type": "teach", "status": "recording", "label": self._teach_label}
        if action == "cancel":
            self._teach_frames = None
            return {"type": "teach", "status": "cancelled"}
        if action == "correct":
            # "That last sign was <label>": learn this person's version of it.
            label = self._personal_label(self.language, command.get("label"))
            emb, lang = self._last_clip_emb, self._last_clip_lang
            model = self._pipeline._sequence_models.get(self.language)
            if emb is None or lang != self.language or model is None:
                return {"type": "teach", "status": "no_sign", "label": label}
            examples = self._mine.add(lang, label, emb[None])
            wrong = command.get("wrong")
            with self._lock:
                words = self._sentence.words
                if isinstance(wrong, str) and wrong != label and words and words[-1]["sign"] == wrong:
                    words[-1]["sign"] = label  # fix the sentence being built, too
                self._last_clip_emb = None  # one correction per sign
            return {
                "type": "teach",
                "status": "done",
                "corrected": True,
                "label": label,
                "language": lang,
                "known": label in self._known_labels(lang),
                "model": model_key(model),
                "examples": examples,
                "embedding": [round(float(x), 4) for x in emb],
            }
        if action == "forget":
            label = self._personal_label(self.language, command.get("label"))
            self._mine.remove(self.language, label)
            return {"type": "teach", "status": "forgotten", "label": label}
        if action != "stop":
            raise ValueError("unknown teach action")
        frames, label = self._teach_frames, self._teach_label
        self._teach_frames = None
        if not frames:
            raise ValueError("nothing recorded")
        model = self._pipeline._sequence_models.get(self.language)
        if model is None or not getattr(model, "has_embedding", False):
            return {"type": "teach", "status": "unavailable", "label": label}
        aspect = self.video_aspect or DEFAULT_ASPECT
        seq = np.stack(frames)
        clips = cut_signs(seq, aspect)
        feats = [f for f in (clip_features(c, aspect, use_face=model.use_face) for c in clips) if f is not None]
        if not feats:
            return {"type": "teach", "status": "no_sign", "label": label}
        # One take = one sign: if the cut found several pieces, keep the longest.
        best = max(range(len(feats)), key=lambda i: len(clips[i]))
        _, emb = model.predict(feats[best][None])
        if emb is None:
            return {"type": "teach", "status": "unavailable", "label": label}
        examples = self._mine.add(self.language, label, emb)
        return {
            "type": "teach",
            "status": "done",
            "label": label,
            "language": self.language,
            "known": label in self._known_labels(self.language),
            "model": model_key(model),
            "examples": examples,
            "embedding": [round(float(x), 4) for x in emb[0]],
        }

    def _known_labels(self, language: str) -> frozenset[str]:
        model = self._pipeline._sequence_models.get(language)
        if model is None:
            return frozenset()
        known = getattr(model, "_echo_label_set", None)
        if known is None:
            known = model._echo_label_set = frozenset(model.labels) - {SPELLING_LABEL}
        return known

    def _personal_label(self, language: str, value: Any) -> str:
        """A sign the model knows keeps its own label ("thank_you"); anything else is a new word."""
        if isinstance(value, str) and value in self._known_labels(language):
            return value
        return clean_label(value)

    def load_personal(self, items: Any) -> dict[str, Any]:
        """Fingerprints the browser kept from earlier visits: ``[{label, language, model, embeddings}]``."""
        if not isinstance(items, list) or len(items) > SessionSigns.MAX_WORDS:
            raise ValueError("personal must be a list of taught signs")
        loaded = skipped = 0
        for item in items:
            try:
                if not isinstance(item, dict):
                    raise ValueError
                lang = _validate_sign_language(item.get("language"))
                model = self._pipeline._sequence_models.get(lang)
                if model is None or item.get("model") != model_key(model):
                    raise ValueError  # taught with another version of the sign model
                emb = np.asarray(item.get("embeddings"), dtype=np.float32)
                if emb.ndim != 2 or emb.shape[1] != EMBED_DIM or not 1 <= len(emb) <= SessionSigns.MAX_EXAMPLES:
                    raise ValueError
                self._mine.add(lang, self._personal_label(lang, item.get("label")), emb)
                loaded += 1
            except (ValueError, TypeError):
                skipped += 1
        return {"type": "personal", "loaded": loaded, "skipped": skipped}

    def _payload(self, raw_res: dict[str, Any], include_landmarks: bool) -> dict[str, Any]:
        stats = self.get_stats()
        payload: dict[str, Any] = {
            "landmarks_found": raw_res["landmarks_found"],
            "sign": raw_res["prediction"] or "",
            "confidence": raw_res["confidence"],
            "top_k": raw_res["top_k"],
            "translation": raw_res["translated_text"],
            "fps": stats["fps"],
            "latency_ms": stats["avg_latency_ms"],
            "commit": raw_res["commit"],
            "demo_mode": self._pipeline.demo_mode,
        }
        if "clip_top_k" in raw_res:
            payload["clip_top_k"] = raw_res["clip_top_k"]
        if raw_res.get("expression"):
            payload["expression"] = raw_res["expression"]
        if raw_res.get("sentence"):
            payload["sentence"] = raw_res["sentence"]
        if raw_res.get("retract"):
            payload["retract"] = raw_res["retract"]
        if raw_res.get("kind"):
            payload["kind"] = raw_res["kind"]
        if "spelling" in raw_res:
            payload["spelling"] = raw_res["spelling"]
        if include_landmarks:
            payload["landmarks"] = _extract_hand_points_2d(raw_res.get("raw_landmarks"))
        return payload

    def _fluent_reader(self) -> ContinuousReader | None:
        """The continuous reader for this language, when fluent mode is on."""
        if not self.fluent:
            return None
        model = self._pipeline._continuous_models.get(self.language)
        if model is None:
            return None
        if self._reader is None or self._reader_lang != self.language or self._reader.model is not model:
            detect = read = None
            seq = self._pipeline._sequence_models.get(self.language)
            if (
                seq is not None
                and SPELLING_LABEL in seq.labels
                and self._pipeline._spelling_models.get(self.language) is not None
            ):
                spell_idx = seq.labels.index(SPELLING_LABEL)

                def detect(frames: np.ndarray, aspect: float) -> float:
                    feats = clip_features(frames, aspect, use_face=seq.use_face)
                    if feats is None:
                        return 0.0
                    return float(seq.predict(feats[None])[0][0][spell_idx])

                def read(frames: np.ndarray, aspect: float):
                    got = self._pipeline._spelling_models[self.language].read(frames, aspect, letters_only=True)
                    if not got or got[1] < _SPELL_MIN_CONFIDENCE or not word_like(got[0]):
                        return None
                    return got

            elif self._pipeline._letters_models.get(self.language) is not None:
                # Spelling with still letters (ISL): held letter poses, read one by one.
                letters = self._pipeline._letters_models[self.language]
                detect = letters.spelling_score

                def read(frames: np.ndarray, aspect: float):
                    got = letters.spell(frames, aspect)
                    if not got or len(got[0]) < 2 or got[1] < _LETTERS_MIN_CONFIDENCE:
                        return None
                    return got

            self._reader = ContinuousReader(
                model,
                min_confidence=float(model.meta.get("min_confidence", _FLUENT_MIN_CONFIDENCE)),
                detect_spelling=detect,
                read_spelling=read,
            )
            self._reader_lang = self.language
        return self._reader

    def _moving_sign(
        self, clip: np.ndarray | None, now: float, aspect: float, has_hands: bool
    ) -> tuple[str, float, list[dict[str, Any]]] | None:
        """Decide whether a moving sign should be spoken on this frame.

        ``clip`` is a piece just cut by the segmenter (or None).  Pieces that
        follow each other within ``_SEQ_JOIN_SECONDS`` are read together, so a
        sign with a hold in the middle is said once, as a whole.
        """
        piece, said = self._piece, self._piece_said
        # A kept piece survives only while signing resumes within the join
        # window (it is dropped below otherwise), so any piece still here
        # belongs with the clip that just ended.
        joinable = piece is not None

        if clip is None:
            if piece is None or self._segmenter.recording:
                return None
            # One frame without hands is usually the tracker blinking, not the
            # hands going down: wait for the same absence that ends a clip.
            if now - self._piece_time > _SEQ_JOIN_SECONDS or self._absent_run >= SignSegmenter.END_ABSENT:
                self._piece, self._piece_said = None, None
                if said is None:  # nothing more came: read what we have
                    return self._classify_clip(piece, aspect)
            return None

        ended = not has_hands  # hands left the frame: the sign is certainly over
        if joinable and said is not None:
            # The sign that was just spoken may be continuing...
            whole = np.concatenate([piece, clip])
            same = self._classify_clip(whole, aspect)
            if same is not None and same[0] == said:
                self._keep_piece(None if ended else whole, now, said)
                return None
            # ...or a new sign followed quickly.
            hit = self._classify_clip(clip, aspect, sure=True)
            if hit is not None and hit[0] != said:
                self._keep_piece(None if ended else clip, now, hit[0])
                return hit
            self._keep_piece(None if ended else whole, now, said)
            return None

        if joinable:
            clip = np.concatenate([piece, clip])
        hit = self._classify_clip(clip, aspect, sure=not ended)
        if hit is None and ended:
            hit = self._classify_clip(clip, aspect)
        if hit is not None:
            self._keep_piece(None if ended else clip, now, hit[0])
            return hit
        self._keep_piece(None if ended else clip, now, None)
        return None

    def _span_sign(
        self, frame: np.ndarray, has_hands: bool, aspect: float
    ) -> tuple[str, float, list[dict[str, Any]]] | None:
        """Last chance for a sign the movement detector didn't catch whole.

        Collects frames while the hands are up.  When they drop (and nothing
        was said meanwhile), the whole span is read as one sign.
        """
        if has_hands:
            self._span_absent = 0
            self._span.append(frame)
            limit = _SPELL_MAX_FRAMES if self._spelling else _SPAN_MAX_FRAMES
            if len(self._span) > limit:
                self._span_said = True  # too long to read as one thing: don't guess
                self._span = self._span[-limit:]
            return None
        if not self._span:
            return None
        self._span_absent += 1
        if self._span_absent < SignSegmenter.END_ABSENT:
            self._span.append(frame)
            return None
        span, said, spelling = self._span, self._span_said, self._spelling
        self._span, self._span_said, self._spelling = [], False, False
        if len(span) < _SPAN_MIN_FRAMES or self._piece is not None:
            return None
        clip = np.stack(span)
        if spelling:
            return self._read_spelling(clip, aspect, _SPELL_MIN_CONFIDENCE, 2)
        if said:
            return None
        hit = self._classify_clip(clip, aspect, need=(_SPAN_MIN_CONFIDENCE, _SPAN_MIN_MARGIN))
        if hit is None and not self._spelling:
            hit = self._read_spelling(clip, aspect, _SPELL_UNFLAGGED_CONFIDENCE, 3)
        self._spelling = False
        return hit

    def _spell_step(
        self, raw: np.ndarray, has_hands: bool, now: float, aspect: float, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Spell mode: every raise of the hands is fingerspelling.  Shows the letters as they come
        (``spelling: {text, final: false}``) and says the word when the hands drop."""
        p = self._pipeline
        reader = self._spell_reader()
        if has_hands:
            result["landmarks_found"] = True
            self._spell_absent = 0
            self._spell_buf.append(raw)
            if len(self._spell_buf) > _SPELL_MODE_MAX_FRAMES:
                self._spell_buf = self._spell_buf[-_SPELL_MODE_MAX_FRAMES:]
                self._spell_read_at = 0
            n = len(self._spell_buf)
            if (
                reader is not None
                and n >= _SPELL_LIVE_MIN_FRAMES
                and n - self._spell_read_at >= max(_SPELL_LIVE_EVERY, n // 40)
            ):
                self._spell_read_at = n
                read = reader(np.stack(self._spell_buf), aspect, True)
                if read is not None:
                    result["spelling"] = {"text": read[0].strip(), "final": False}
            return result
        if not self._spell_buf:
            return result
        self._spell_absent += 1
        if self._spell_absent < _SPELL_MODE_END_ABSENT:
            self._spell_buf.append(raw)
            return result
        # The hands-down frames at the end carry no letters.
        self._spell_buf = self._spell_buf[: len(self._spell_buf) - (_SPELL_MODE_END_ABSENT - 1)] or self._spell_buf
        clip = np.stack(self._spell_buf)
        self._spell_buf, self._spell_absent, self._spell_read_at = [], 0, 0
        read = reader(clip, aspect, False) if reader is not None else None
        text, conf = (read[0].strip(), read[1]) if read else ("", 0.0)
        if not text or conf < _SPELL_MODE_MIN_CONFIDENCE:
            result["spelling"] = {"text": "", "final": True}
            return result
        self._hit_kind = "spelled"
        self._last_clip_top_k = []
        self._last_clip_emb = None
        top_k = [{"label": text, "confidence": round(conf, 4)}]
        result.update(prediction=text, confidence=round(conf, 4), top_k=top_k, commit=True, kind="spelled")
        result["spelling"] = {"text": text, "final": True}
        self._sentence.add(text, None, now, kind="spelled")
        result["translated_text"] = p._translate(text, self.target_languages)
        self._last_committed_sign, self._last_commit_time = text, now
        return result

    def _spell_reader(self):
        """(frames, aspect, live) -> (text, confidence) | None for this language's fingerspelling:
        ASL's flowing and held letters, or ISL's held-letter reader."""
        p = self._pipeline
        model = p._spelling_models.get(self.language)
        letters = p._letters_models.get(self.language)
        if model is not None:
            return lambda frames, aspect, live: read_spelled(model, letters, frames, aspect, live)
        if letters is not None:
            return lambda frames, aspect, live: letters.spell(frames, aspect)
        return None

    def _read_spelling(
        self, clip: np.ndarray, aspect: float, need: float, min_chars: int
    ) -> tuple[str, float, list[dict[str, Any]]] | None:
        """Read a stretch of fingerspelling as text (None if unclear).

        Only words: nobody asked for spelling here (that is Spell mode), and a resting hand read
        with digits allowed comes out as a phone number.
        """
        model = self._pipeline._spelling_models.get(self.language)
        if model is None:
            return None
        read = model.read(clip, aspect, letters_only=True)
        if read is None:
            return None
        text, conf = read
        text = text.strip()
        if len(text.replace(" ", "")) < min_chars or conf < need:
            return None
        if not plausible_spelling(text) or not word_like(text):
            return None
        self._hit_kind = "spelled"
        self._last_clip_len = len(clip)
        return text, conf, [{"label": text, "confidence": round(conf, 4)}]

    def _keep_piece(self, clip: np.ndarray | None, now: float, said: str | None) -> None:
        self._piece, self._piece_time, self._piece_said = clip, now, said

    def _classify_clip(
        self,
        clip: np.ndarray,
        aspect: float,
        sure: bool = False,
        need: tuple[float, float] | None = None,
    ) -> tuple[str, float, list[dict[str, Any]]] | None:
        """Name a moving-sign clip, or None if the model isn't sure enough.

        ``sure`` asks for the higher bar used to speak a piece straight away.
        """
        model = self._pipeline._sequence_models.get(self.language)
        if model is None:
            return None
        self._last_clip_len = len(clip)
        feats = clip_features(clip, aspect, use_face=model.use_face)
        if feats is None:
            return None
        probs, emb = model.predict(feats[None])
        prob = probs[0]
        # This person's own version of a sign they taught Echo comes first: taught in this
        # browser (Teach Echo), then recorded on this server (/teach on a local Echo).
        need_mine = _PERSONAL_SIMILARITY + (_PERSONAL_SURE_EXTRA if sure else 0.0)
        vec = None if emb is None else emb[0]
        self._last_clip_emb, self._last_clip_lang = vec, self.language
        known = self._known_labels(self.language)
        mine = self._mine.match(
            self.language, vec, similarity=need_mine, known=known
        ) or self._pipeline._personal.match(
            self.language,
            vec,
            similarity=need_mine,
        )
        if mine is not None:
            top_k = [{"label": mine.label, "confidence": round(mine.similarity, 4), "personal": True}]
            self._last_clip_top_k = top_k
            return mine.label, mine.similarity, top_k
        weights = getattr(model, "_echo_word_weights", None)
        if weights is None:
            weights = model._echo_word_weights = word_weights(model.labels, self._pipeline._word_prior)
        prob = prob * weights
        prob = prob / prob.sum()
        order = np.argsort(prob)[::-1]
        if model.labels[order[0]] == SPELLING_LABEL:
            # Fingerspelling, not a sign: read it as text when the hands drop.
            if prob[order[0]] >= 0.4 and self._pipeline._spelling_models.get(self.language):
                self._spelling = True
            self._last_clip_top_k = []
            return None
        top, second = float(prob[order[0]]), float(prob[order[1]])
        top_k = [{"label": model.labels[i], "confidence": round(float(prob[i]), 4)} for i in order[:5]]
        self._last_clip_top_k = top_k
        if need is None:
            need = (_SEQ_SURE_CONFIDENCE, _SEQ_SURE_MARGIN) if sure else (_SEQ_MIN_CONFIDENCE, _SEQ_MIN_MARGIN)
        if top < need[0] or top - second < need[1]:
            return None
        return model.labels[order[0]], top, top_k

    def _update_hold(self, sign: str | None, now: float) -> str | None:
        """Track how long one sign has been held; return it once it is steady.

        A sign must be seen for ``_HOLD_FRAMES`` frames over ``_HOLD_SECONDS``
        (one stray frame in between is forgiven).  Passing through a shape
        while moving the hand never lasts that long, so it is never spoken.
        """
        if sign is not None:
            self._last_sign_seen = now
        elif now - self._last_sign_seen >= _REARM_IDLE_SECONDS:
            self._armed = True  # relaxed for a while: the same sign may repeat

        if sign is not None and sign == self._candidate:
            self._candidate_hits += 1
            self._candidate_misses = 0
        elif self._candidate is not None and self._candidate_misses == 0:
            self._candidate_misses = 1  # forgive one stray frame
        else:  # a different sign, or a second miss in a row: start over
            self._candidate = sign
            self._candidate_hits = 1 if sign is not None else 0
            self._candidate_misses = 0
            self._candidate_since = now

        if (
            self._candidate is not None
            and self._candidate_misses == 0
            and self._candidate_hits >= _HOLD_FRAMES
            and now - self._candidate_since >= _HOLD_SECONDS
        ):
            return self._candidate
        return None

    # ------------------------------------------------------------------
    # Stats & lifecycle
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        fps = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 1e-6:
                fps = (len(self._frame_times) - 1) / span
        avg_latency = (sum(self._latencies) / len(self._latencies) * 1000) if self._latencies else 0.0
        return {"fps": round(fps, 1), "avg_latency_ms": round(avg_latency, 1)}

    def _reset_locked(self) -> None:
        self._buffer.clear()
        self._segmenter.reset()
        self._static_blocked = False
        self._piece, self._piece_said = None, None
        self._span, self._span_said, self._span_absent = [], False, 0
        self._spelling, self._hit_kind = False, "sign"
        self._absent_run, self._hands_gone_since_commit, self._shape_word = 0, True, None
        self._sentence.reset()
        if self._reader is not None:
            self._reader.reset()
        self._fluent_queue.clear()
        self._spell_buf, self._spell_absent, self._spell_read_at = [], 0, 0
        self._candidate = None
        self._candidate_hits = 0
        self._candidate_misses = 0
        self._armed = True
        self._last_committed_sign = None

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            extractor, self._extractor = self._extractor, None
        self._pipeline._on_session_closed(self, extractor)

    def __enter__(self) -> TranslationSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _extract_hand_points_2d(raw_landmarks: np.ndarray | None) -> list[dict[str, float]]:
    """Convert the 42 hand landmarks (126 floats) into 2D {x, y} dicts."""
    if raw_landmarks is None or len(raw_landmarks) < 126:
        return []
    hand_slice = raw_landmarks[:126].reshape(42, 3)
    return [{"x": float(pt[0]), "y": float(pt[1])} for pt in hand_slice]


class _StubExtractor:
    def __init__(self, feature_dim: int = 189) -> None:
        self._dim = feature_dim
        self._backend = "none"

    def extract(self, frame: np.ndarray) -> np.ndarray:
        return np.zeros(self._dim, dtype=np.float32)


class _StubPreprocessor:
    def process(self, landmarks: np.ndarray, **_: Any) -> np.ndarray:
        return landmarks


class _StubBuffer:
    def __init__(self, max_length: int = 30) -> None:
        self._max = max_length
        self._buf: list[np.ndarray] = []

    def add_frame(self, frame: np.ndarray) -> None:
        self._buf.append(frame)
        if len(self._buf) > self._max:
            self._buf.pop(0)

    def is_ready(self) -> bool:
        return len(self._buf) >= self._max

    def get_sequence(self) -> np.ndarray:
        return np.stack(self._buf, axis=0)

    def clear(self) -> None:
        self._buf.clear()
