"""
echo.pipeline.continuous — reading fluent signing (no pauses needed)
====================================================================

Fluent signers go from one sign straight into the next without lowering
their hands.  The single-sign path waits for a pause to know where a sign
ends; this reader doesn't.  It looks at the last few seconds of frames, and
the continuous model (``scripts/train_continuous.py``, CTC) writes every sign
it sees there, in order, each at the moment it was made.

A word is said once the reader has seen a little of what comes after it
(``SETTLE`` frames) — enough to be sure — and is never said twice.  When the
hands go down, everything still unsaid is read at once.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from echo.pipeline.sequence import active_span, clip_features

__all__ = ["ContinuousModel", "ContinuousReader"]


class ContinuousModel:
    """ONNX continuous reader + labels (``models/<lang>_continuous.onnx``)."""

    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        path = Path(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.labels: list[str] = meta["labels"]
        self.use_face = bool(meta.get("use_face", True))
        self.time_step = int(meta.get("time_step", 2))
        self.meta = meta
        # More readers trained differently ("ensemble" in the .json): each moment is read by all of
        # them and their beliefs are averaged, so one reader's slip is outvoted by the others.
        self.sessions = [self.session]
        for extra in meta.get("ensemble", []):
            other = path.with_name(extra)
            other_meta = json.loads(other.with_suffix(".json").read_text(encoding="utf-8"))
            if other_meta.get("labels") != self.labels or int(other_meta.get("time_step", 2)) != self.time_step:
                raise ValueError(f"{other.name} reads different signs than {path.name}")
            self.sessions.append(ort.InferenceSession(str(other), opts, providers=["CPUExecutionProvider"]))
        # Optional context: which signs usually come together (scripts/build_sign_lm.py).
        self.lm = None
        self.lm_alpha = self.lm_beta = 0.0
        self.lm_beam = 8
        lm_path = path.with_name(path.stem + "_lm.json")
        if lm_path.exists():
            try:
                from echo.pipeline.ctc_lm import NGramLM

                lm_meta = json.loads(lm_path.read_text(encoding="utf-8"))
                self.set_lm(NGramLM(int(lm_meta["order"]), lm_meta["vocab"], lm_meta["counts"]),
                            float(lm_meta.get("alpha", 0.3)), float(lm_meta.get("beta", 0.0)),
                            int(lm_meta.get("beam", 8)))
            except Exception:
                self.lm = None  # a broken file must not stop reading

    def _logp(self, feats: np.ndarray) -> np.ndarray:
        """(T', 1 + labels) log-probabilities, averaged over the readers when there are several."""
        outs = [s.run(None, {s.get_inputs()[0].name: feats[None]})[0][0] for s in self.sessions]
        if len(outs) == 1:
            return outs[0]
        return np.log(np.maximum(np.mean([np.exp(o) for o in outs], axis=0), 1e-12))

    def set_lm(self, lm, alpha: float, beta: float, beam: int = 8) -> None:
        self.lm, self.lm_alpha, self.lm_beta, self.lm_beam = lm, alpha, beta, beam

    def read(self, frames: np.ndarray, aspect: float) -> list[tuple[str, int, float]]:
        """(T, 189) frames -> [(word, frame index in *frames*, confidence)], in order."""
        span = active_span(frames)
        if span is None or span[1] - span[0] < 8:
            return []
        feats = clip_features(frames[span[0]:span[1]], aspect, use_face=self.use_face, length=None)
        if feats is None or len(feats) < 8:
            return []
        logp = self._logp(feats)
        if self.lm is not None:
            from echo.pipeline.ctc_lm import beam_decode

            ids, _, spans = beam_decode(logp, self.labels, self.lm, self.lm_alpha, self.lm_beta, self.lm_beam,
                                        with_spans=True)
            out_lm: list[tuple[str, int, float]] = []
            for k, (a, b) in zip(ids, spans):
                conf = float(np.exp(logp[a:b + 1, k + 1].max()))
                frame = span[0] + self.time_step * ((a + b) // 2) + self.time_step // 2
                out_lm.append((self.labels[k], frame, conf))
            return out_lm
        best = logp.argmax(axis=1)
        out: list[tuple[str, int, float]] = []
        t = 0
        while t < len(best):
            k = int(best[t])
            end = t
            while end + 1 < len(best) and best[end + 1] == k:
                end += 1
            if k != 0:
                conf = float(np.exp(logp[t:end + 1, k].max()))
                frame = span[0] + self.time_step * ((t + end) // 2) + self.time_step // 2
                out.append((self.labels[k - 1], frame, conf))
            t = end + 1
        return out

    @classmethod
    def load(cls, models_dir: str | Path, language: str) -> Optional["ContinuousModel"]:
        path = Path(models_dir) / f"{language}_continuous.onnx"
        if not path.exists() or not path.with_suffix(".json").exists():
            return None
        try:
            return cls(path)
        except Exception:
            return None


class ContinuousReader:
    """Feed frames one at a time; get words back as soon as they are sure.

    ``feed`` returns ``[(text, confidence, kind)]`` where kind is ``"sign"``
    or ``"spelled"`` (a fingerspelled name or word, read letter by letter).

    Fingerspelling (optional): ``detect_spelling(frames, aspect) -> 0..1``
    says whether a short stretch looks like fingerspelling, and
    ``read_spelling(frames, aspect) -> (text, confidence) | None`` reads it.
    While someone is spelling, sign words are held back; when the spelling
    stops, the letters are read as one name or word, in its place.
    """

    WINDOW = 150        # frames looked at (5 s at 30 fps)
    STEP = 6            # read again every this many frames
    SETTLE = 14         # frames after a word before it is said (~0.45 s)
    END_ABSENT = 8      # frames without hands = hands down: say the rest
    SAME_WORD_GAP = 36  # the same word within 1.2 s, with nothing between, is the same sign
    SPELL_WINDOW = 24   # frames checked for "is this fingerspelling?"
    SPELL_ON = 0.5      # spelling probability that counts as spelling
    SPELL_MIN_STEPS = 3  # checks in a row (~0.6 s) before a stretch counts as spelling
    HISTORY = 360       # frames kept for reading a long spelled name (12 s)
    SPELL_PAD_BEFORE = 10  # frames read before the detected start of spelling
    SPELL_PAD_AFTER = 6    # ... and after its detected end

    def __init__(self, model: ContinuousModel, min_confidence: float = 0.5,
                 detect_spelling=None, read_spelling=None) -> None:
        self.model = model
        self.min_confidence = min_confidence
        self.detect_spelling = detect_spelling
        self.read_spelling = read_spelling
        self.reset()

    def reset(self) -> None:
        self._frames: deque[np.ndarray] = deque(maxlen=self.WINDOW)
        self._history: deque[np.ndarray] = deque(maxlen=self.HISTORY)
        self._n = 0                     # frames fed so far
        self._since_read = 0
        self._absent = 0
        self._unread = False            # hands seen since the last full read
        self._said: list[tuple[str, int]] = []   # (word, absolute frame)
        self._last_pos = -1
        self._spans: list[tuple[int, int]] = []  # spelled stretches (absolute frames)
        self._open: Optional[int] = None         # start of a stretch that looks like spelling
        self._open_last = 0
        self._open_steps = 0
        self._checked = -1              # frames up to here are known spelling / not spelling

    @property
    def spelling(self) -> bool:
        """Is the signer fingerspelling right now?"""
        return self._open is not None and self._open_steps >= self.SPELL_MIN_STEPS

    def feed(self, frame: np.ndarray, aspect: float) -> list[tuple[str, float, str]]:
        frame = np.asarray(frame, dtype=np.float32)
        self._frames.append(frame)
        self._history.append(frame)
        self._n += 1
        self._since_read += 1
        if np.any(frame[:126] != 0):
            self._absent = 0
            self._unread = True
        else:
            self._absent += 1
        if self._absent >= self.END_ABSENT:
            if not self._unread:
                return []
            out = self._close_spelling(aspect) + self._read(aspect, final=True)
            self._unread = False
            self._frames.clear()
            return self._ordered(out)
        if self._absent == 0 and self._since_read >= self.STEP:
            self._since_read = 0
            out = self._check_spelling(aspect)
            return self._ordered(out + self._read(aspect, final=False))
        return []

    @staticmethod
    def _ordered(items: list[tuple[str, float, str, int]]) -> list[tuple[str, float, str]]:
        return [(w, c, k) for w, c, k, _ in sorted(items, key=lambda x: x[3])]

    # -- fingerspelling --------------------------------------------------
    def _check_spelling(self, aspect: float) -> list[tuple[str, float, str, int]]:
        if self.detect_spelling is None or len(self._history) < self.SPELL_WINDOW:
            self._checked = self._n
            return []
        window = np.stack(list(self._history)[-self.SPELL_WINDOW:])
        p = float(self.detect_spelling(window, aspect))
        out: list[tuple[str, float, str, int]] = []
        if p >= self.SPELL_ON:
            if self._open is None:
                self._open, self._open_steps = self._n - self.SPELL_WINDOW, 0
            self._open_steps += 1
            self._open_last = self._n
        elif self._open is not None:
            out = self._close_spelling(aspect)
        self._checked = self._n - self.SPELL_WINDOW // 2
        return out

    def _close_spelling(self, aspect: float) -> list[tuple[str, float, str, int]]:
        start, end, steps = self._open, self._open_last, self._open_steps
        self._open, self._open_steps = None, 0
        if start is None or steps < self.SPELL_MIN_STEPS or self.read_spelling is None:
            return []
        self._spans.append((start, end))
        self._spans = self._spans[-6:]
        # A little extra on each side: the first letters come before spelling is detected.
        start, end = start - self.SPELL_PAD_BEFORE, min(self._n, end + self.SPELL_PAD_AFTER)
        first = self._n - len(self._history)
        frames = list(self._history)[max(0, start - first):max(0, end - first)]
        if len(frames) < 8:
            return []
        got = self.read_spelling(np.stack(frames), aspect)
        if not got or not got[0].strip():
            return []
        from echo.pipeline.spelling import plausible_spelling

        if not plausible_spelling(got[0]):
            return []  # a still hand read as "OLLL": not a word
        self._last_pos = max(self._last_pos, end)
        return [(got[0].strip(), float(got[1]), "spelled", start)]

    def _in_spelling(self, pos: int) -> bool:
        if self._open is not None and pos >= self._open:
            return True
        return any(a <= pos < b for a, b in self._spans)

    # -- signs -----------------------------------------------------------
    def _read(self, aspect: float, final: bool) -> list[tuple[str, float, str, int]]:
        frames = np.stack(self._frames)
        start = self._n - len(frames)
        out: list[tuple[str, float, str, int]] = []
        for word, rel, conf in self.model.read(frames, aspect):
            pos = start + rel
            if pos <= self._last_pos:
                continue
            if not final and (pos > self._n - self.SETTLE
                              or (self.detect_spelling is not None and pos > self._checked)):
                break  # too recent: wait to see what comes next
            if conf < self.min_confidence or self._in_spelling(pos):
                continue
            last = self._said[-1] if self._said else None
            if last and last[0] == word and pos - last[1] < self.SAME_WORD_GAP:
                continue  # one sign read twice
            self._said.append((word, pos))
            self._said = self._said[-8:]
            self._last_pos = pos
            out.append((word, conf, "sign", pos))
        return out
