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
from typing import Optional

import numpy as np

from echo.pipeline.sequence import clip_features

__all__ = ["SpellingModel"]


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

    def read(self, frames: np.ndarray, aspect: float, use_lm: bool = True,
             letters_only: bool = False) -> Optional[tuple[str, float]]:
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
    def load(cls, models_dir: str | Path, language: str) -> Optional["SpellingModel"]:
        path = Path(models_dir) / f"{language}_spelling.onnx"
        if not path.exists() or not path.with_suffix(".json").exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None
