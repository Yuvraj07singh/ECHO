"""Sentences, fingerspelled names and facial grammar (questions, feelings)."""

import numpy as np
import pytest

from echo.pipeline import RealtimePipeline
from echo.pipeline.expression import FACE_CHANNELS, ExpressionReader, parse_face_vector
from echo.pipeline.sentences import compose
from tests.test_pipeline import _camera_clock, _real_hand, _vec


def _w(*signs, **expr):
    return [{"sign": s, "expression": expr or None} for s in signs]


def test_sign_order_becomes_english():
    assert compose(_w("your", "name", "what"))["text"] == "What is your name?"
    assert compose(_w("hello"))["text"] == "Hello."
    out = compose(_w("my", "name", "R", "A", "M"))
    assert out["text"] == "My name Ram."  # fingerspelled letters join into a name
    assert compose(_w("me", "happy"))["text"].startswith("I ")


def test_face_makes_questions_and_feelings():
    words = _w("you", "deaf") + [{"sign": "ok", "expression": {"question": "yesno"}}]
    assert compose(words)["text"].endswith("?")
    out = compose([{"sign": "thank_you", "expression": {"mood": "happy"}}])
    assert out["mood"] == "happy" and out["text"] == "Thank you!"


def _face(**cues):
    v = np.full(len(FACE_CHANNELS), 0.05, dtype=np.float32)
    for k, val in cues.items():
        v[FACE_CHANNELS.index(k)] = val
    return v


def test_expression_reader_is_relative_to_the_signers_own_face():
    r = ExpressionReader()
    # This person rests with a slight smile: that alone is not "happy".
    for _ in range(30):
        r.feed(_face(mouthSmileLeft=0.3, mouthSmileRight=0.3), signing=False)
    for _ in range(15):
        r.feed(_face(mouthSmileLeft=0.3, mouthSmileRight=0.3), signing=True)
    assert r.read(15, "hello")["mood"] is None

    for _ in range(15):
        r.feed(
            _face(mouthSmileLeft=0.3, mouthSmileRight=0.3, browInnerUp=0.6, browOuterUpLeft=0.5, browOuterUpRight=0.5),
            signing=True,
        )
    assert r.read(15, "deaf")["question"] == "yesno"

    for _ in range(15):
        r.feed(_face(mouthSmileLeft=0.85, mouthSmileRight=0.85), signing=True)
    assert r.read(15, "good")["mood"] == "happy"

    for _ in range(15):
        r.feed(_face(mouthSmileLeft=0.3, mouthSmileRight=0.3, browDownLeft=0.5, browDownRight=0.5), signing=True)
    assert r.read(15, "where")["question"] == "wh"


def test_face_vector_validation():
    assert parse_face_vector(None) is None
    assert parse_face_vector([0.1] * 3) is None
    assert parse_face_vector(["x"] * len(FACE_CHANNELS)) is None
    v = parse_face_vector([2.0] * len(FACE_CHANNELS))
    assert v is not None and float(v.max()) == 1.0


@pytest.mark.models
def test_session_finishes_a_sentence_when_the_signer_pauses(monkeypatch):
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="asl")
        ily = _vec(right=_real_hand("ily"))
        empty = np.zeros(189, dtype=np.float32)
        raised = _face(browInnerUp=0.7, browOuterUpLeft=0.6, browOuterUpRight=0.6)
        for _ in range(20):
            s.process_landmarks(empty, _face())  # resting face
        said, sentences = [], []
        for _ in range(30):
            r = s.process_landmarks(ily, raised)
            if r["commit"]:
                said.append(r["prediction"])
                assert r["expression"]["question"] == "yesno"
        for _ in range(75):  # 2.5 s with hands down
            r = s.process_landmarks(empty, _face())
            if r.get("sentence"):
                sentences.append(r["sentence"])
        assert said == ["i_love_you"]
        assert len(sentences) == 1
        assert sentences[0]["words"] == ["i_love_you"] and sentences[0]["text"] == "I love you?"
        s.close()
    finally:
        pipeline.cleanup()


class _StubSpeller:
    """Stands in for the trained fingerspelling reader."""

    meta = {"test_char_accuracy": 0.9}

    def __init__(self, text, conf):
        self.text, self.conf = text, conf

    def read(self, frames, aspect, use_lm=True, letters_only=False):
        assert letters_only  # digits are for nobody who didn't ask to spell
        return self.text, self.conf


def test_spelled_name_is_read_when_the_hands_drop():
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="asl")
        hand = _vec(right=_real_hand("ily"))
        empty = np.zeros(189, dtype=np.float32)

        def stream():
            for _ in range(20):
                assert s._span_sign(hand, True, 0.75) is None
            out = [s._span_sign(empty, False, 0.75) for _ in range(3)]
            return out[-1]

        # No reader for the language: nothing is guessed.
        assert stream() is None
        # An unflagged stretch must be clear, and at least three letters that could be a word.
        pipeline._spelling_models["asl"] = _StubSpeller("ram", 0.5)
        assert stream() is None
        pipeline._spelling_models["asl"] = _StubSpeller("ram", 0.9)
        assert stream()[0] == "ram" and s._hit_kind == "spelled"
        for noise in ("vkr", "ra"):  # what a resting hand reads as
            pipeline._spelling_models["asl"] = _StubSpeller(noise, 0.9)
            assert stream() is None, noise
        # Flagged by the sign model as spelling: a lower bar applies.
        s._hit_kind = "sign"
        pipeline._spelling_models["asl"] = _StubSpeller("ram", 0.5)
        s._spelling = True
        assert stream()[0] == "ram"
        s.close()
    finally:
        pipeline.cleanup()


def test_spelled_words_become_names_in_the_sentence():
    words = [
        {"sign": "my", "expression": None},
        {"sign": "name", "expression": None},
        {"sign": "priya sharma", "expression": None, "kind": "spelled"},
    ]
    assert compose(words)["text"] == "My name Priya Sharma."


class _GrowingSpeller:
    """More letters the longer the hands spell; remembers which reads were live."""

    meta = {"test_char_accuracy": 0.9}

    def __init__(self, word):
        self.word, self.calls = word, []

    def read(self, frames, aspect, use_lm=True, letters_only=False):
        self.calls.append(use_lm)
        n = max(1, min(len(self.word), len(frames) // 10))
        return self.word[:n], 0.8


def test_spell_mode_shows_letters_as_they_come_then_says_the_word():
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="asl")
        speller = _GrowingSpeller("yuvraj")
        pipeline._spelling_models["asl"] = speller
        pipeline._letters_models.pop("asl", None)  # the hand below is held still, like a letter
        s.update_settings(spell=True)
        hand = _vec(right=_real_hand("ily"))
        empty = np.zeros(189, dtype=np.float32)
        live, final = [], []
        for _ in range(60):
            r = s.process_landmarks(hand)
            assert not r["commit"]  # nothing is said while spelling
            if "spelling" in r:
                live.append(r["spelling"]["text"])
        for _ in range(20):
            r = s.process_landmarks(empty)
            if r["commit"]:
                final.append((r["prediction"], r["kind"], r["spelling"]))
        assert live and live == sorted(live, key=len) and live[-1].startswith("yuv"), live
        assert final == [("yuvraj", "spelled", {"text": "yuvraj", "final": True})], final
        assert False in speller.calls and speller.calls[-1] is True  # live reads skip the letter context
        with pytest.raises(ValueError):
            s.update_settings(spell="yes")
        s.update_settings(spell=False)
        assert s.spell_mode is False
        s.close()
    finally:
        pipeline.cleanup()
