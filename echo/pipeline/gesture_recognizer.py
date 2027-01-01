"""
echo.pipeline.gesture_recognizer — per-frame sign recognition from landmarks
============================================================================

Turns one 189-dim MediaPipe Holistic vector into ``(sign, confidence, top_k)``.

1. **Trained hand-shape model** (:mod:`echo.pipeline.handshape`) — an MLP
   trained on 92k hands of real people (HaGRID) that names the hand shape,
   or says ``none``.  99% accurate on people it never saw.  Its probability
   *is* the confidence, so an unclear hand gets a low score instead of a
   made-up word.
2. **Sign rules on top of the shape** — where the hand is (open hand at the
   chin = THANK YOU, on the chest = PLEASE, else HELLO), the thumb (horns with
   the thumb out = I LOVE YOU) and two-hand signs (NAMASTE, HELP).
3. **Custom signs** recorded in ``data/custom`` — nearest-neighbour match,
   used only when the hand is not one of the built-in signs.

Hands cut off by the edge of the frame are ignored: MediaPipe guesses the
missing points, and those guesses are where random words came from.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from echo.pipeline.handshape import HandshapeModel, hand_features

logger = logging.getLogger(__name__)

__all__ = ["SignGestureRecognizer", "LANGUAGE_SIGNS", "DEFAULT_ASPECT"]

# Camera height / width.  Browsers ask for 640x480.
DEFAULT_ASPECT = 0.75

# Built-in vocabulary per sign language.  Only signs whose *static* form the
# hand-shape model can see are offered; signs that need motion (NO, STOP...)
# are left out rather than guessed.
LANGUAGE_SIGNS: dict[str, list[str]] = {
    "asl": [
        "hello",
        "thank_you",
        "please",
        "i_love_you",
        "yes",
        "good",
        "bad",
        "ok",
        "peace",
        "help",
        "call_me",
        "one",
        "three",
        "four",
        "W",
        "L",
    ],
    "isl": [
        "namaste",
        "hello",
        "help",
        "good",
        "bad",
        "ok",
        "peace",
        "i_love_you",
        "call_me",
        "one",
    ],
}

# Hand shape -> sign, per language (open_hand, rock and holy are resolved
# by rules below).  Shapes missing here are not signs in that language.
_SHAPE_SIGN: dict[str, dict[str, str]] = {
    "asl": {
        "fist": "yes",
        "thumbs_up": "good",
        "thumbs_down": "bad",
        "ok": "ok",
        "one": "one",
        "v": "peace",
        "three": "three",
        "w": "W",
        "four": "four",
        "call": "call_me",
        "l": "L",
    },
    "isl": {
        "thumbs_up": "good",
        "thumbs_down": "bad",
        "ok": "ok",
        "one": "one",
        "v": "peace",
        "call": "call_me",
    },
}

# Signs that ARE a held hand shape (no movement in the sign itself). The moving-sign model may know
# these words too (ASL Citizen has I LOVE YOU, ONE...), but a held shape must still be read for them;
# every other still-shape word is only the first moment of a moving sign and is left to that model.
HELD_SIGNS: frozenset[str] = frozenset(
    {"i_love_you", "one", "three", "four", "W", "L", "peace", "ok", "good", "bad"}
)  # thumbs up / down: held gestures, not a moment of GOOD/BAD

BUILTIN_SIGNS: list[str] = list(dict.fromkeys(label for signs in LANGUAGE_SIGNS.values() for label in signs))

_EDGE = 0.004  # a landmark this close to the frame edge = hand is cut off
_MIN_PALM = 0.02  # palm smaller than 2% of the frame width = too far to read
_THUMB_OUT = 0.68  # thumb tip ↔ index knuckle, in palm sizes (horns vs I-love-you)
_MOUTH_EYES = 0.8  # THANK YOU: fingertips this close to the mouth, in eye widths (outer corners)

# Custom-sign matching in the model's standardised feature space.  Measured on
# HaGRID: the same shape by different people is ~4.8 apart (3 nearest of 60),
# different shapes are rarely closer than ~7.
_CUSTOM_MID = 5.2
_CUSTOM_SLOPE = 0.45


def _palm(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[[5, 9, 13, 17]] - p[0], axis=1).mean())


class SignGestureRecognizer:
    """Trained hand-shape model + sign rules + custom few-shot signs."""

    def __init__(
        self,
        custom_dir: str | Path = "data/custom",
        language: str = "asl",
        model_dir: str | Path = "models",
        model: HandshapeModel | None = None,
    ) -> None:
        self.custom_dir = Path(custom_dir)
        self.language = language.lower()
        self.model = model or HandshapeModel.load_default(model_dir)
        if self.model is None:
            logger.warning(
                "No hand-shape model in %s — built-in signs are off. "
                "Run scripts/download_hagrid.py and scripts/train_handshape.py.",
                model_dir,
            )
        # language -> label -> (frames, D) standardised features
        self._custom: dict[str, dict[str, np.ndarray]] = {}
        self.reload_custom_prototypes()

    # ------------------------------------------------------------------
    # Vocabulary
    # ------------------------------------------------------------------

    def set_language(self, language: str) -> None:
        self.language = language.lower()

    def _lang(self, language: str | None) -> str:
        lang = (language or self.language or "asl").lower()
        return lang if lang in LANGUAGE_SIGNS else "asl"

    def get_vocabulary(self, language: str | None = None) -> list[str]:
        lang = self._lang(language)
        vocab = list(LANGUAGE_SIGNS[lang]) if self.model is not None else []
        for lbl in self._custom.get(lang, {}):
            if lbl not in vocab:
                vocab.append(lbl)
        return vocab

    @property
    def _prototypes_by_lang(self) -> dict[str, dict[str, np.ndarray]]:
        """Custom signs per language (kept for callers that list them)."""
        return self._custom

    # ------------------------------------------------------------------
    # Hands
    # ------------------------------------------------------------------

    @staticmethod
    def _hands(raw: np.ndarray, aspect: float) -> list[dict[str, Any]]:
        """Usable hands in the frame, as isotropic 2D points."""
        out = []
        for side, start in (("left", 0), ("right", 63)):
            h = raw[start : start + 63].reshape(21, 3)
            if not np.any(h != 0.0):
                continue
            xy = h[:, :2].astype(np.float32)
            cut = bool((xy < _EDGE).any() or (xy > 1.0 - _EDGE).any())
            iso = xy.copy()
            iso[:, 1] *= aspect
            palm = _palm(iso)
            out.append({"side": side, "iso": iso, "palm": palm, "cut": cut, "usable": (not cut) and palm >= _MIN_PALM})
        return out

    def _features(self, iso: np.ndarray, side: str) -> np.ndarray:
        """Standardised features, left hands mirrored to look like right hands."""
        p = iso - iso[0]
        if side == "left":
            p = p * np.array([-1.0, 1.0], dtype=np.float32)
        f = hand_features(p)
        if self.model is not None:
            return (f - self.model.mean) / self.model.std
        return f

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        raw_landmarks: np.ndarray,
        language: str | None = None,
        aspect: float | None = None,
    ) -> tuple[str | None, float, list[dict[str, Any]]]:
        """Classify one 189-dim holistic landmark vector.

        Returns ``(label, confidence, top_k)`` or ``(None, 0.0, top_k)`` when
        the hands are not clearly making a sign of *language*.
        """
        lang = self._lang(language)
        aspect = float(aspect or DEFAULT_ASPECT)
        raw = np.asarray(raw_landmarks, dtype=np.float32)
        hands = [h for h in self._hands(raw, aspect) if h["usable"]]
        if not hands:
            return None, 0.0, []

        pose = raw[126:159].reshape(11, 3)
        face = raw[159:189].reshape(10, 3)

        if self.model is not None:
            for h in hands:
                h["prob"] = self.model.predict_proba(h["iso"])
                h["shapes"] = dict(zip(self.model.labels, (float(x) for x in h["prob"])))

        candidates: dict[str, float] = {}

        def offer(label: str | None, conf: float) -> None:
            if label and label in LANGUAGE_SIGNS[lang] and conf > candidates.get(label, 0.0):
                candidates[label] = conf

        if self.model is not None:
            if len(hands) == 2:
                for label, conf in self._two_hand_signs(hands[0], hands[1]):
                    offer(label, conf)
            # A clear two-hand sign explains both hands; otherwise read each hand.
            if not candidates or max(candidates.values()) < 0.6:
                for h in hands:
                    for label, conf in self._one_hand_signs(h, lang, pose, face, aspect):
                        offer(label, conf)

        ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)

        # Custom signs only fill in where the hand is not a built-in sign, so a
        # recording that happens to look like "peace" can't hijack it.
        best_builtin = ranked[0][1] if ranked else 0.0
        if best_builtin < 0.6:
            custom = self._match_custom(hands, lang)
            if custom is not None and custom[1] >= 0.5 and custom[1] > best_builtin:
                ranked.insert(0, custom)

        top_k = [{"label": label, "confidence": round(c, 4)} for label, c in ranked[:5]]
        if not ranked:
            return None, 0.0, top_k
        label, conf = ranked[0]
        # Two signs nearly tied = the hand is between shapes: don't guess.
        if len(ranked) > 1 and conf - ranked[1][1] < 0.15:
            return None, 0.0, top_k
        return label, float(conf), top_k

    def _one_hand_signs(
        self, h: dict[str, Any], lang: str, pose: np.ndarray, face: np.ndarray, aspect: float
    ) -> list[tuple[str, float]]:
        shapes = h["shapes"]
        shape = max(shapes, key=shapes.get)
        conf = shapes[shape]
        if shape == "none":
            return []
        if shape in _SHAPE_SIGN[lang]:
            return [(_SHAPE_SIGN[lang][shape], conf)]
        p, palm = h["iso"], h["palm"]
        if shape == "rock":
            # Index + pinky up: I LOVE YOU needs the thumb out too.
            thumb = float(np.linalg.norm(p[4] - p[5])) / palm
            if thumb >= _THUMB_OUT:
                return [("i_love_you", conf * float(np.clip((thumb - 0.55) / 0.2, 0.0, 1.0)))]
            return []
        if shape == "open_hand":
            if lang == "asl":
                place = self._open_hand_place(p, palm, pose, face, aspect)
                if place:
                    return [(place, conf)]
            return [("hello", conf)]
        return []

    @staticmethod
    def _open_hand_place(p: np.ndarray, palm: float, pose: np.ndarray, face: np.ndarray, aspect: float) -> str | None:
        """THANK YOU (fingers at the mouth/chin) or PLEASE (hand on the chest)."""
        mouth_pts = face[[3, 7, 8]]  # chin, upper lip, lower lip
        mouth_pts = mouth_pts[np.any(mouth_pts != 0.0, axis=1)]
        if len(mouth_pts):
            scale = np.array([1.0, aspect], dtype=np.float32)
            mouth = mouth_pts[:, :2].mean(axis=0) * scale
            tips = p[[8, 12]]
            near = float(np.linalg.norm(tips - mouth, axis=1).min())
            # Measured against the face too: a hand close to a phone camera looks far bigger than the
            # face, so "within a palm of the mouth" took in a palm held up beside the face (HELLO).
            # Fingertips on the chin are within ~0.35 eye widths; a palm beside the face, ~1.4.
            eyes = face[[1, 4], :2]
            eye = float(np.linalg.norm((eyes[0] - eyes[1]) * scale)) if np.all(np.any(eyes != 0.0, axis=1)) else 0.0
            if near / palm < 1.1 and (eye <= 0 or near / eye < _MOUTH_EYES):
                return "thank_you"
        sh = pose[[5, 6]]
        if np.all(np.any(sh != 0.0, axis=1)):
            sh = sh[:, :2] * np.array([1.0, aspect], dtype=np.float32)
            centre = p[[0, 5, 9, 13, 17]].mean(axis=0)
            mid = sh.mean(axis=0)
            width = float(abs(sh[0, 0] - sh[1, 0]))
            below = centre[1] - mid[1]
            if below > 0.9 * palm and abs(centre[0] - mid[0]) < 0.45 * width:
                return "please"
        return None

    @staticmethod
    def _two_hand_signs(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, float]]:
        out = []
        palm = (a["palm"] + b["palm"]) / 2
        pa, pb = a["shapes"], b["shapes"]
        # NAMASTE: flat palms pressed together.
        flat_a = pa.get("holy", 0) + pa.get("open_hand", 0)
        flat_b = pb.get("holy", 0) + pb.get("open_hand", 0)
        wrists = float(np.linalg.norm(a["iso"][0] - b["iso"][0])) / palm
        tips = float(np.linalg.norm(a["iso"][12] - b["iso"][12])) / palm
        if wrists < 1.6 and tips < 1.0 and max(pa.get("holy", 0), pb.get("holy", 0)) > 0.3:
            out.append(("namaste", min(flat_a, flat_b)))
        # HELP: a fist / thumbs-up resting on a flat open hand.
        centre_a = a["iso"][[0, 5, 9, 13, 17]].mean(axis=0)
        centre_b = b["iso"][[0, 5, 9, 13, 17]].mean(axis=0)
        close = float(np.linalg.norm(centre_a - centre_b)) / palm < 1.8
        if close:
            fist_a = pa.get("fist", 0) + pa.get("thumbs_up", 0)
            fist_b = pb.get("fist", 0) + pb.get("thumbs_up", 0)
            open_a = pa.get("open_hand", 0) + pa.get("holy", 0)
            open_b = pb.get("open_hand", 0) + pb.get("holy", 0)
            out.append(("help", max(min(fist_a, open_b), min(fist_b, open_a))))
        return out

    # ------------------------------------------------------------------
    # Custom signs
    # ------------------------------------------------------------------

    def reload_custom_prototypes(self) -> int:
        """Load recorded custom signs from ``data/custom`` (grouped by language)."""
        if not self.custom_dir.exists():
            self._custom = {}
            return 0
        grouped: dict[tuple[str, str], list[np.ndarray]] = {}
        for meta_path in sorted(self.custom_dir.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                label = str(meta.get("label", "")).strip()
                lang = str(meta.get("language", "asl")).strip().lower() or "asl"
                npy_name = meta.get("npy_file")
                if not label or not npy_name:
                    continue
                npy_path = self.custom_dir / Path(str(npy_name)).name
                if not npy_path.exists():
                    continue
                seq = np.load(npy_path).astype(np.float32)
                if seq.ndim != 2 or seq.shape[0] == 0:
                    continue
                for frame in seq:
                    hands = [h for h in self._hands(frame, DEFAULT_ASPECT) if h["usable"]]
                    if hands:
                        h = max(hands, key=lambda x: x["palm"])
                        grouped.setdefault((lang, label), []).append(self._features(h["iso"], h["side"]))
            except Exception:
                continue

        custom: dict[str, dict[str, np.ndarray]] = {}
        for (lang, label), feats in grouped.items():
            if len(feats) >= 3:
                custom.setdefault(lang, {})[label] = np.stack(feats)
        self._custom = custom  # swap atomically for concurrent readers

        total = sum(len(v) for v in custom.values())
        if total:
            logger.info("Loaded %d custom signs: %s", total, {label: list(v) for label, v in custom.items()})
        return total

    def _match_custom(self, hands: list[dict[str, Any]], lang: str) -> tuple[str, float] | None:
        signs = self._custom.get(lang, {})
        if not signs:
            return None
        h = max(hands, key=lambda x: x["palm"])
        f = self._features(h["iso"], h["side"])
        scores = []
        for label, frames in signs.items():
            d = np.sort(np.linalg.norm(frames - f, axis=1))[:3].mean()
            conf = 1.0 / (1.0 + np.exp(min(50.0, (d - _CUSTOM_MID) / _CUSTOM_SLOPE)))
            scores.append((label, float(conf)))
        scores.sort(key=lambda x: x[1], reverse=True)
        if len(scores) > 1 and scores[0][1] - scores[1][1] < 0.15:
            return None
        return scores[0]
