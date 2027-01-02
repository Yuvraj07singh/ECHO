"""
echo.pipeline.spelling — reading fingerspelled words (names, places)
====================================================================

Names and words without a sign of their own are spelled letter by letter.
The spelling model (``scripts/train_fingerspelling.py``, trained on Google's
ASL Fingerspelling dataset: real signers spelling whole phrases) reads a run
of frames and writes the characters directly (CTC), so it follows the flow of
real spelling instead of needing each letter posed and held.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from echo.pipeline.sequence import clip_features

__all__ = ["SpellingModel", "plausible_spelling", "read_spelled", "word_like"]

HELD_SHARE = 0.45  # held letters fill this much of the time: the signer is holding, not flowing
# Held letters are mostly read right already, so word context only settles the unsure ones (words of
# unseen signers' letters: 56% right without it, 75% at this strength, fewer names right above it).
HELD_CONTEXT = 0.3


def plausible_spelling(text: str) -> bool:
    """False for letter strings no name or word looks like.

    A hand held still (or slowly shifting) can look like the same letter over
    and over to the spelling reader: "AA", "OLLL", "LLLLLD".  Real spelled
    words never have a letter three times in a row and are never one letter
    repeated.  Digits are left alone ("000" is a fine part of a phone number).
    """
    letters = "".join(c for c in text.upper() if c.isalpha())
    if not letters:
        return bool(text.strip())
    if re.search(r"([A-Z])\1\1", letters):
        return False
    return not (len(letters) >= 2 and len(set(letters)) == 1)


def word_like(text: str) -> bool:
    """Could this be a spelled word or name?  Asked of spelling nobody announced (Spell mode is off),
    where a hand at rest can read as "VKR": a vowel, no long run of consonants, letters only."""
    words = text.upper().split()
    return bool(words) and all(
        w.isalpha() and len(w) >= 2 and re.search(r"[AEIOUY]", w) and not re.search(r"[^AEIOUY]{5}", w) for w in words
    )


def read_spelled(model, letters, frames: np.ndarray, aspect: float, live: bool) -> tuple[str, float] | None:
    """Spell mode's reading: letters held one by one when that is what the hands do, flowing spelling
    otherwise.  Either reader may be missing.  ``live`` readings skip the word context."""
    if letters is not None:
        probs, share = letters.held(frames, aspect)
        if len(probs) and share >= HELD_SHARE:
            best = probs.argmax(1)
            text, conf = "".join(letters.labels[k] for k in best), float(probs.max(1).mean())
            if live or len(best) < 2 or getattr(model, "lm", None) is None:
                return text.upper(), conf
            from echo.pipeline.ctc_lm import beam_decode

            # One step per held letter with a blank between, so the word context can settle the
            # look-alikes (M/N/T/S, U/R/V) the way it does for flowing spelling.
            chars = [c.lower() for c in model.chars]
            logp = np.full((2 * len(probs), len(chars) + 1), np.log(1e-4))
            logp[0::2, 0] = 0.0
            for k, label in enumerate(letters.labels):
                logp[1::2, 1 + chars.index(label)] = np.log(np.maximum(probs[:, k], 1e-4))
            ids, _ = beam_decode(logp, model.chars, model.lm, HELD_CONTEXT, model.lm_beta, model.lm_beam)
            fixed = "".join(model.chars[i] for i in ids)
            return (fixed if len(fixed) == len(text) else text).upper(), conf
    if model is None:
        return None
    return model.read(frames[-FLOWING_FRAMES:], aspect, use_lm=not live, letters_only=True)


FLOWING_FRAMES = 330  # flowing spelling: the most frames read at once (11 s)


class SpellingModel:
    """ONNX fingerspelling reader (``models/<lang>_spelling.onnx``)."""

    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        path = Path(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.chars: list[str] = meta["chars"]
        self.use_face = bool(meta.get("use_face", True))
        self.max_frames = int(meta.get("max_frames", 320))
        self.meta = meta
        # Optional context: which letters usually follow which (scripts/build_spelling_lm.py).
        self.lm = None
        self.lm_alpha = self.lm_beta = 0.0
        self.lm_beam = 12
        lm_path = path.with_name(path.stem + "_lm.json")
        if lm_path.exists():
            try:
                from echo.pipeline.ctc_lm import NGramLM

                lm_meta = json.loads(lm_path.read_text(encoding="utf-8"))
                self.lm = NGramLM(int(lm_meta["order"]), lm_meta["vocab"], lm_meta["counts"])
                self.lm_alpha = float(lm_meta.get("alpha", 0.5))
                self.lm_beta = float(lm_meta.get("beta", 2.0))
                self.lm_beam = int(lm_meta.get("beam", 12))
            except Exception:
                self.lm = None  # a broken file must not stop spelling

    def read(
        self, frames: np.ndarray, aspect: float, use_lm: bool = True, letters_only: bool = False
    ) -> tuple[str, float] | None:
        """(T, 189) frames -> (text, confidence 0..1), or None if no hand.

        Confidence is the model's average certainty over the characters it
        wrote (how clearly each letter stood out from the alternatives).
        """
        frames = np.asarray(frames, dtype=np.float32)
        if len(frames) > self.max_frames:
            pos = np.linspace(0, len(frames) - 1, self.max_frames).round().astype(int)
            frames = frames[pos]
        feats = clip_features(frames, aspect, use_face=self.use_face, length=None)
        if feats is None or len(feats) < 8:
            return None
        logp = self.session.run(None, {self.input_name: feats[None]})[0][0]
        if letters_only:
            # A name or word: only letters (and spaces) can be written; renormalise the rest.
            keep = np.array([True] + [c.isalpha() or c == " " for c in self.chars])
            logp = np.where(keep, logp, -1e9)
            logp = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
        best = logp.argmax(axis=1)
        text, probs, last = [], [], 0
        for t, k in enumerate(best):
            if k != last and k != 0:
                text.append(self.chars[k - 1])
                probs.append(float(np.exp(logp[t, k])))
            last = k
        if not text:
            return "", 0.0
        conf = float(np.mean(probs))  # how clearly the hands showed the letters
        if use_lm and self.lm is not None and len(text) >= 2:
            from echo.pipeline.ctc_lm import beam_decode

            # Weigh the hands against likely text ("www.goo?le.com" -> g), like reading messy handwriting.
            # Only when the hands already show 2+ letters: context corrects a spelling, it never invents
            # one from a hand held still.
            ids, _ = beam_decode(logp, self.chars, self.lm, self.lm_alpha, self.lm_beta, self.lm_beam)
            if ids:
                return "".join(self.chars[i] for i in ids), conf
        return "".join(text), conf

    @classmethod
    def load(cls, models_dir: str | Path, language: str) -> SpellingModel | None:
        path = Path(models_dir) / f"{language}_spelling.onnx"
        if not path.exists() or not path.with_suffix(".json").exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None
