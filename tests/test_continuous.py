"""The continuous reader's timing rules (echo.pipeline.continuous)."""

from __future__ import annotations

import numpy as np

from echo.pipeline.continuous import ContinuousReader

HANDS = np.zeros(189, dtype=np.float32)
HANDS[63:126] = 0.5
EMPTY = np.zeros(189, dtype=np.float32)


class ScriptedModel:
    """Says WORDS at fixed absolute frames, once those frames are in the window."""

    def __init__(self, words):
        self.words = words  # [(word, absolute frame, confidence)]
        self.reader = None

    def read(self, frames, aspect):
        r = self.reader
        start = r._n - len(frames)
        return [(w, f - start, c) for w, f, c in self.words if start <= f < r._n]


def _run(words, frames):
    model = ScriptedModel(words)
    reader = ContinuousReader(model, min_confidence=0.5)
    model.reader = reader
    said = []
    for k, f in enumerate(frames):
        for w, *_ in reader.feed(f, 0.75):
            said.append((w, k))
    return said


def test_words_flow_without_pauses_and_wait_to_settle():
    frames = [HANDS] * 120
    said = _run([("hello", 20, 0.9), ("you", 50, 0.9), ("name", 80, 0.9)], frames)
    assert [w for w, _ in said] == ["hello", "you", "name"]
    for (w, k), at in zip(said, (20, 50, 80)):
        assert at + ContinuousReader.SETTLE <= k + 1 <= at + ContinuousReader.SETTLE + ContinuousReader.STEP


def test_unsure_words_are_skipped_and_nothing_is_said_twice():
    frames = [HANDS] * 120
    said = _run([("hello", 20, 0.9), ("hello", 25, 0.9), ("maybe", 50, 0.3), ("you", 70, 0.8)], frames)
    assert [w for w, _ in said] == ["hello", "you"]


def test_hands_down_says_the_rest_at_once():
    frames = [HANDS] * 40 + [EMPTY] * 10
    said = _run([("thank_you", 35, 0.9)], frames)  # too recent to settle before the hands drop
    assert [w for w, _ in said] == ["thank_you"]
    assert said[0][1] == 40 + ContinuousReader.END_ABSENT - 1


def test_repeated_sign_far_apart_is_said_again():
    frames = [HANDS] * 120
    said = _run([("very", 20, 0.9), ("very", 60, 0.9)], frames)
    assert [w for w, _ in said] == ["very", "very"]



def test_fingerspelled_name_is_read_in_its_place():
    """MY NAME Y-U-V-R-A-J: signs, then spelling (detected as it happens), read as one name."""
    spelling_from, spelling_to = 60, 120
    model = ScriptedModel([("my", 20, 0.9), ("name", 45, 0.9), ("bad_guess", 90, 0.9)])
    seen = {}

    def detect(frames, aspect):
        n = reader._n
        return 1.0 if spelling_from + 12 <= n <= spelling_to else 0.0

    def read(frames, aspect):
        seen["frames"] = len(frames)
        return ("MAYA", 0.8)

    reader = ContinuousReader(model, min_confidence=0.5, detect_spelling=detect, read_spelling=read)
    model.reader = reader
    said = []
    for f in [HANDS] * 130 + [EMPTY] * 10:
        said += [(w, k) for w, _, k in reader.feed(f, 0.75)]
    assert said == [("my", "sign"), ("name", "sign"), ("MAYA", "spelled")]
    pad = ContinuousReader.SPELL_PAD_BEFORE + ContinuousReader.SPELL_PAD_AFTER
    assert 40 <= seen["frames"] <= 80 + pad  # about the spelled stretch, not the whole sentence


def test_spelling_check_holds_words_until_known():
    """A word is not said before the spelling check has covered its moment."""
    model = ScriptedModel([("hello", 30, 0.9)])
    reader = ContinuousReader(model, detect_spelling=lambda f, a: 0.0, read_spelling=lambda f, a: None)
    model.reader = reader
    said = [w for f in [HANDS] * 80 for w, *_ in reader.feed(f, 0.75)]
    assert said == ["hello"]

def test_fluent_session_reads_signs_without_a_pause(monkeypatch):
    """Two real signs flowing into each other (no hands-down between) give two words."""
    from pathlib import Path

    import pytest

    from echo.pipeline.realtime import RealtimePipeline
    from tests.test_pipeline import _camera_clock

    fixture = Path(__file__).with_name("fixtures") / "isl_clips.npz"
    if not fixture.exists() or not Path("models/isl_continuous.onnx").exists():
        pytest.skip("ISL continuous model not available")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_continuous import make_sentence

    clips = np.load(fixture)
    aspect = float(clips["aspect"])
    pipeline = RealtimePipeline(model_path=None, translate=False)
    reader = pipeline._continuous_models["isl"]
    # This tests segmentation (no pause between signs), not per-sign accuracy (evaluate_continuous.py
    # measures that on 300 sentences), so it uses the fixture signs the installed reader reads on their own.
    from echo.pipeline.continuous import ContinuousReader

    def alone(n):
        r = ContinuousReader(reader, min_confidence=0.7)
        frames = [EMPTY] * 6 + list(clips[n].astype(np.float32)) + [EMPTY] * 12
        return [w for f in frames for w, *_ in r.feed(f, aspect)]

    names = [n for n in clips.files if n != "aspect" and n in reader.labels and alone(n) == [n]]
    if len(names) < 3:
        pytest.skip("too few fixture signs that the installed reader reads alone")
    try:
        _camera_clock(monkeypatch)
        session = pipeline.create_session(language="isl")
        session.update_settings(video_aspect=aspect, fluent=True)
        hits = 0
        for k in range(len(names) - 1):
            pair = [names[k], names[k + 1]]
            fr = make_sentence([clips[n].astype(np.float32) for n in pair], [aspect, aspect],
                               np.random.default_rng(k))
            session.reset()
            said = []
            for f in list(fr) + [EMPTY] * 12:
                r = session.process_landmarks(f)
                if r["commit"]:
                    said.append(r["prediction"])
            hits += said == pair
        session.close()
    finally:
        pipeline.cleanup()
    assert hits >= len(names) - 2, "fluent reading of two-sign sentences"


def test_still_hand_read_as_repeated_letters_is_dropped():
    """A hand held still can look like "OLLL" to the spelling reader: say nothing for it."""
    from echo.pipeline.spelling import plausible_spelling

    for fake in ("AA", "OLLL", "LLLLLD"):
        assert not plausible_spelling(fake)
    for real in ("MAYA", "ANNA", "BOOK", "555 1234"):
        assert plausible_spelling(real)

    model = ScriptedModel([("my", 20, 0.9)])

    def detect(frames, aspect):
        return 1.0 if 72 <= reader._n <= 120 else 0.0

    reader = ContinuousReader(model, min_confidence=0.5, detect_spelling=detect,
                              read_spelling=lambda f, a: ("OLLL", 0.9))
    model.reader = reader
    said = [w for f in [HANDS] * 130 + [EMPTY] * 10 for w, *_ in reader.feed(f, 0.75)]
    assert said == ["my"]
