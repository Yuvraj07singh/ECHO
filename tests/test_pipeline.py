"""Tests for RealtimePipeline, MultilingualTranslator, and DataCollector."""

from pathlib import Path

import numpy as np
import pytest

from echo.data.collector import DataCollector
from echo.data.downloader import generate_synthetic_data
from echo.pipeline.gesture_recognizer import SignGestureRecognizer
from echo.pipeline.realtime import RealtimePipeline
from echo.translation.translator import MultilingualTranslator

# Real hands of people the model never trained on (HaGRID test split),
# wrist-relative, x/y in the same units, palm size 1.  See handshapes.npz.
_FIXTURES = np.load(Path(__file__).with_name("fixtures") / "handshapes.npz")


def _real_hand(shape, i=0, side="right", palm=0.07, cx=0.5, cy=0.55, aspect=0.75):
    """A 63-float MediaPipe hand built from a real recorded hand shape."""
    q = _FIXTURES[shape][i] * palm
    if side == "left":
        q = q * np.array([-1.0, 1.0], dtype=np.float32)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = cx + q[:, 0]
    pts[:, 1] = cy + q[:, 1] / aspect
    return pts.flatten()


def _vec(right=None, left=None):
    vec = np.zeros(189, dtype=np.float32)
    if left is not None:
        vec[0:63] = left
    if right is not None:
        vec[63:126] = right
    return vec


ASL_EXPECTED = {
    "open_hand": "hello",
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
    "ily": "i_love_you",
}


@pytest.mark.models
def test_recognizer_reads_real_hands(tmp_path):
    rec = SignGestureRecognizer(custom_dir=tmp_path)
    assert rec.model is not None, "models/handshape.npz is missing"
    for shape, sign in ASL_EXPECTED.items():
        for i in range(len(_FIXTURES[shape])):
            for side in ("right", "left"):
                hand = _real_hand(shape, i, side=side)
                vec = _vec(right=hand) if side == "right" else _vec(left=hand)
                lbl, conf, _ = rec.predict(vec, language="asl")
                assert lbl == sign and conf >= 0.8, (shape, i, side, lbl, conf)


def test_recognizer_stays_quiet_when_unsure(tmp_path):
    rec = SignGestureRecognizer(custom_dir=tmp_path)
    # Relaxed / non-sign hands and horns without the thumb are not words.
    for shape in ("none", "rock"):
        for i in range(len(_FIXTURES[shape])):
            assert rec.predict(_vec(right=_real_hand(shape, i)))[0] is None, (shape, i)
    # A hand leaving the frame: MediaPipe guesses the cut-off points.
    assert rec.predict(_vec(right=_real_hand("thumbs_up", cx=0.01)))[0] is None
    assert rec.predict(_vec(right=_real_hand("v", cy=0.12)))[0] is None
    # Tiny, far-away hand.
    assert rec.predict(_vec(right=_real_hand("v", palm=0.01)))[0] is None
    assert rec.predict(np.zeros(189, dtype=np.float32)) == (None, 0.0, [])


@pytest.mark.models
def test_open_hand_location_signs(tmp_path):
    rec = SignGestureRecognizer(custom_dir=tmp_path)
    hand = _real_hand("open_hand", cx=0.5, cy=0.55)
    pts = hand.reshape(21, 3)

    at_mouth = _vec(right=hand)
    face = at_mouth[159:189].reshape(10, 3)
    face[[3, 7, 8]] = [pts[12, 0], pts[12, 1] + 0.02, 0.0]  # chin/lips at the fingertips
    assert rec.predict(at_mouth, language="asl")[0] == "thank_you"

    on_chest = _vec(right=hand)
    pose = on_chest[126:159].reshape(11, 3)
    pose[5] = [0.38, 0.25, 0.0]  # shoulders well above the hand
    pose[6] = [0.62, 0.25, 0.0]
    assert rec.predict(on_chest, language="asl")[0] == "please"

    assert rec.predict(_vec(right=hand), language="asl")[0] == "hello"
    assert rec.predict(at_mouth, language="isl")[0] == "hello"


@pytest.mark.models
def test_palm_beside_the_face_close_to_a_phone_is_not_thank_you(tmp_path):
    """Held close to a phone, a hand looks far bigger than the face: a palm raised beside the face
    was within a palm length of the mouth and read as THANK YOU.  Fingertips on the chin still are."""
    rec = SignGestureRecognizer(custom_dir=tmp_path)
    aspect = 0.75
    hand = _real_hand("open_hand", palm=0.18, cx=0.72, cy=0.85, aspect=aspect)
    pts = hand.reshape(21, 3)
    tip = pts[8] if pts[8, 0] < pts[12, 0] else pts[12]  # the fingertip nearest the face

    def with_face(mouth_x, mouth_y):
        vec = _vec(right=hand)
        face = vec[159:189].reshape(10, 3)
        face[1] = [mouth_x - 0.075, mouth_y - 0.12, 0.0]  # eyes 0.15 apart
        face[4] = [mouth_x + 0.075, mouth_y - 0.12, 0.0]
        face[[3, 7, 8]] = [mouth_x, mouth_y, 0.0]
        return vec

    beside = with_face(float(tip[0]) - 0.19, float(tip[1]))  # 1.05 palms but 1.27 eye widths away
    assert rec.predict(beside, language="asl", aspect=aspect)[0] == "hello"
    on_chin = with_face(float(tip[0]) - 0.02, float(tip[1]) + 0.01)
    assert rec.predict(on_chin, language="asl", aspect=aspect)[0] == "thank_you"


def test_realtime_pipeline_demo_mode():
    pipeline = RealtimePipeline(
        model_path=None, config={"model": {"sequence_length": 5, "feature_dim": 189}}, translate=False
    )
    # Demo mode means no trained sign model at all: the sign models in models/ count.
    assert pipeline.demo_mode is (not pipeline._sequence_models)

    sim = pipeline.simulate_prediction()
    assert sim["sign"]
    assert sim["confidence"] >= 0.5
    assert sim["landmarks_found"] is True

    stats = pipeline.get_stats()
    assert stats["demo_mode"] is pipeline.demo_mode
    pipeline.cleanup()


def test_translator_instant_offline_and_fallback():
    import time

    translator = MultilingualTranslator(target_languages=["hi", "es", "fr"])
    t0 = time.perf_counter()
    res = translator.translate("hello", source="en")
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert res == {"hi": "नमस्ते", "es": "Hola", "fr": "Bonjour"}
    assert elapsed_ms < 20.0

    empty = translator.translate("", source="en")
    assert empty == {"hi": "", "es": "", "fr": ""}


def test_translator_never_passes_english_off_as_a_translation():
    translator = MultilingualTranslator(target_languages=["es", "en"])
    translator._translator_available = False  # no online service
    res = translator.translate("the library opens at nine", source="en")
    assert res == {"es": "", "en": "the library opens at nine"}  # untranslated is empty, not English
    assert translator.translate("hello", source="en")["es"] == "Hola"  # offline phrases still work


def test_synthetic_data_and_collector(tmp_path):
    summary = generate_synthetic_data(tmp_path / "syn", num_samples=40, num_classes=4, seq_len=30, feature_dim=189)
    assert summary["num_samples"] == 40
    assert (tmp_path / "syn" / "sequences.npy").exists()

    class _DummyExtractor:
        def extract(self, frame):
            return np.ones(189, dtype=np.float32)

    collector = DataCollector(tmp_path / "custom", _DummyExtractor(), language="isl")
    collector.start_recording("namaste")
    for _ in range(10):
        assert collector.add_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    meta = collector.stop_recording()
    assert meta is not None
    assert meta["num_frames"] == 10
    assert meta["language"] == "isl"


@pytest.mark.models
def test_sessions_are_isolated(monkeypatch):
    import pytest

    from echo.pipeline import SessionLimitError

    pipeline = RealtimePipeline(model_path=None, config={"api": {"max_sessions": 2}}, translate=False)
    try:
        import echo.pipeline.realtime as rt

        monkeypatch.setattr(rt, "_HOLD_SECONDS", 0.0)
        vec = _vec(right=_real_hand("ily"))

        class _Fixed:
            def __init__(self, v):
                self.v = v

            def extract(self, frame):
                return self.v

        a = pipeline.create_session(confidence_threshold=0.5, target_languages=["es"])
        b = pipeline.create_session(confidence_threshold=0.99)
        a._extractor = _Fixed(vec)
        b._extractor = _Fixed(np.zeros(189, dtype=np.float32))

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        for _ in range(6):
            ra = a.process_frame(frame)
            rb = b.process_frame(frame)
        assert ra["prediction"] == "i_love_you"
        assert rb["prediction"] is None and rb["landmarks_found"] is False
        assert b.confidence_threshold == 0.99 and a.confidence_threshold == 0.5

        with pytest.raises(SessionLimitError):
            pipeline.create_session()
        a.close()
        assert pipeline.active_sessions == 1
        c = pipeline.create_session()  # slot freed
        c.close()
        b.close()
        assert pipeline.active_sessions == 0

        with pytest.raises(ValueError):
            pipeline.create_session(language="xx")
        assert pipeline.active_sessions == 0
    finally:
        pipeline.cleanup()


def test_collector_label_validation():
    import pytest

    from echo.data.collector import normalise_label

    assert normalise_label("  thank_you ") == "thank_you"
    assert normalise_label("धन्यवाद") == "धन्यवाद"
    for bad in ("", "../x", "a/b", "a\b", "<b>", "x" * 65):
        with pytest.raises(ValueError):
            normalise_label(bad)


@pytest.mark.models
def test_sign_language_selects_vocabulary(tmp_path):
    rec = SignGestureRecognizer(custom_dir=tmp_path)
    assert "L" in rec.get_vocabulary("asl")
    assert "L" not in rec.get_vocabulary("isl")
    assert "namaste" in rec.get_vocabulary("isl")

    vec = _vec(right=_real_hand("l"))  # ASL "L": thumb + index out
    lbl, conf, _ = rec.predict(vec, language="asl")
    assert lbl == "L" and conf > 0.9
    lbl, _, top_k = rec.predict(vec, language="isl")
    assert lbl != "L" and all(c["label"] != "L" for c in top_k)


@pytest.mark.models
def test_custom_signs_stay_with_their_language(tmp_path):
    # A fist is not a built-in ISL sign, so an ISL custom sign can use it.
    vec = _vec(right=_real_hand("fist"))

    class _Fixed:
        def extract(self, frame):
            return vec

    collector = DataCollector(tmp_path, _Fixed(), language="isl")
    collector.start_recording("चाय")
    for _ in range(10):
        collector.add_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    assert collector.stop_recording() is not None

    rec = SignGestureRecognizer(custom_dir=tmp_path)
    assert "चाय" in rec.get_vocabulary("isl")
    assert "चाय" not in rec.get_vocabulary("asl")
    lbl, conf, _ = rec.predict(_vec(right=_real_hand("fist", palm=0.08, cx=0.45)), language="isl")
    assert lbl == "चाय" and conf > 0.85
    assert rec.predict(vec, language="asl")[0] == "yes"  # the built-in ASL sign wins
    # A different shape is not the custom sign.
    assert rec.predict(_vec(right=_real_hand("w")), language="isl")[0] is None


def _camera_clock(monkeypatch):
    """Make the session see frames arriving at 30 fps, however fast the test runs."""
    import time as real_time
    import types

    import echo.pipeline.realtime as rt

    t = {"now": 1000.0}

    def monotonic():
        return t["now"]

    # Exactly 1/30 s per frame, however often the session reads the clock.
    original = rt.TranslationSession.process_landmarks

    def process_landmarks(self, *args, **kwargs):
        t["now"] += 1 / 30
        return original(self, *args, **kwargs)

    monkeypatch.setattr(rt.TranslationSession, "process_landmarks", process_landmarks)
    monkeypatch.setattr(
        rt,
        "time",
        types.SimpleNamespace(
            monotonic=monotonic,
            perf_counter=real_time.perf_counter,
            time=real_time.time,
            sleep=real_time.sleep,
        ),
    )
    return rt


@pytest.mark.models
def test_held_sign_is_spoken_once(monkeypatch):
    """The reported bug: a held hand kept talking, and so did a hand leaving."""
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="asl")
        ily = _vec(right=_real_hand("ily"))
        empty = np.zeros(189, dtype=np.float32)

        # Held for 2 seconds: said once, after about half a second.
        commits = [s.process_landmarks(ily)["commit"] for _ in range(60)]
        assert commits.count(True) == 1 and 4 <= commits.index(True) <= 20

        # Hands down, then the same sign again: said again, once.
        for _ in range(3):
            assert s.process_landmarks(empty)["commit"] is False
        commits = [s.process_landmarks(ily)["commit"] for _ in range(40)]
        assert commits.count(True) == 1

        # A different shape straight after: said once.
        good = _vec(right=_real_hand("thumbs_up"))
        commits = [s.process_landmarks(good)["commit"] for _ in range(40)]
        assert commits.count(True) == 1

        # Shapes flashing past while the hand moves are never said.
        for _ in range(3):
            s.process_landmarks(empty)
        shapes = ["v", "one", "w", "four", "l", "call"]
        res = [s.process_landmarks(_vec(right=_real_hand(shapes[(k // 2) % 6]))) for k in range(36)]
        assert not any(r["commit"] for r in res)

        # A hand sliding out of the bottom of the frame says nothing.
        for _ in range(3):
            s.process_landmarks(empty)
        res = [s.process_landmarks(_vec(right=_real_hand("v", cy=0.55 + k * 0.04))) for k in range(14)]
        assert not any(r["commit"] for r in res)
        s.close()
    finally:
        pipeline.cleanup()


@pytest.mark.models
def test_raised_open_palm_held_still_is_hello(monkeypatch):
    """HELLO as most people make it: an open palm held up.  Said once it has been held a second;
    an open hand lower down is left to the moving-sign model (many signs start with one)."""
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="asl")
        if "hello" not in s._moving_vocab:
            pytest.skip("the ASL moving-sign model doesn't know HELLO")

        def palm(cy):
            vec = _vec(right=_real_hand("open_hand", cx=0.62, cy=cy))
            pose = vec[126:159].reshape(11, 3)
            pose[5] = [0.62, 0.62, 0.0]  # shoulders
            pose[6] = [0.38, 0.62, 0.0]
            return vec

        raised = [s.process_landmarks(palm(0.4)) for _ in range(60)]
        said = [i for i, r in enumerate(raised) if r["commit"]]
        assert [raised[i]["prediction"] for i in said] == ["hello"] and said[0] >= 29

        for _ in range(12):
            s.process_landmarks(np.zeros(189, dtype=np.float32))
        low = [s.process_landmarks(palm(0.8)) for _ in range(60)]
        assert not any(r["commit"] for r in low)
        s.close()
    finally:
        pipeline.cleanup()


def test_simulation_does_not_skew_performance_stats():
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        for _ in range(5):
            pipeline.simulate_prediction()
        stats = pipeline.get_stats()
        assert stats["total_frames"] == 0
        assert stats["fps"] == 0.0 and stats["avg_latency_ms"] == 0.0
    finally:
        pipeline.cleanup()


def test_moving_sign_is_recognised_from_a_live_stream(monkeypatch):
    """A real held-out ISL clip, streamed frame by frame, is said once and correctly."""
    import pytest

    from echo.pipeline.sequence import SequenceModel

    model = SequenceModel.load("models", "isl")
    fixture = Path(__file__).with_name("fixtures") / "isl_clips.npz"
    if model is None or not fixture.exists():
        pytest.skip("ISL moving-sign model not trained")
    clips = np.load(fixture)
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="isl")
        s.update_settings(video_aspect=float(clips["aspect"]))
        empty = np.zeros(189, dtype=np.float32)
        for name in clips.files:
            if name == "aspect":
                continue
            frames = clips[name].astype(np.float32)
            said = []
            for f in list(frames) + [empty] * 6:  # sign, then hands down
                r = s.process_landmarks(f)
                if r["commit"]:
                    said.append(r["prediction"])
            assert said == [name], (name, said)
        s.close()
    finally:
        pipeline.cleanup()


def test_sign_with_a_hold_in_the_middle_is_said_once(monkeypatch):
    """Real signs often pause partway; the two pieces must not become two words."""
    import pytest

    from echo.pipeline.sequence import SequenceModel

    model = SequenceModel.load("models", "isl")
    fixture = Path(__file__).with_name("fixtures") / "isl_clips.npz"
    if model is None or not fixture.exists():
        pytest.skip("ISL moving-sign model not trained")
    clips = np.load(fixture)
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="isl")
        s.update_settings(video_aspect=float(clips["aspect"]))
        empty = np.zeros(189, dtype=np.float32)
        for name in clips.files:
            if name == "aspect":
                continue
            frames = clips[name].astype(np.float32)
            mid = len(frames) // 2
            held = np.concatenate([frames[:mid], np.repeat(frames[mid : mid + 1], 12, axis=0), frames[mid:]])
            said = []
            for f in list(held) + [empty] * 6:
                r = s.process_landmarks(f)
                if r["commit"]:
                    said.append(r["prediction"])
            assert len(said) <= 1, (name, said)  # never two words for one sign
            assert said in ([], [name]), (name, said)
        s.close()
    finally:
        pipeline.cleanup()


def test_tracking_dropout_mid_sign_is_not_a_second_word(monkeypatch):
    """The hand tracker briefly loses fast hands; the sign must still be said once."""
    import pytest

    from echo.pipeline.sequence import SequenceModel

    model = SequenceModel.load("models", "isl")
    fixture = Path(__file__).with_name("fixtures") / "isl_clips.npz"
    if model is None or not fixture.exists():
        pytest.skip("ISL moving-sign model not trained")
    clips = np.load(fixture)
    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(model_path=None, config={}, translate=False)
    try:
        s = pipeline.create_session(language="isl")
        s.update_settings(video_aspect=float(clips["aspect"]))
        empty = np.zeros(189, dtype=np.float32)
        for name in clips.files:
            if name == "aspect":
                continue
            frames = clips[name].astype(np.float32)
            mid = len(frames) // 2
            lost = np.concatenate([frames[:mid], np.repeat(empty[None], 6, axis=0), frames[mid:]])
            said = []
            for f in list(lost) + [empty] * 20:
                r = s.process_landmarks(f)
                if r.get("retract") and said and said[-1] == r["retract"]:
                    said.pop()
                if r["commit"]:
                    said.append(r["prediction"])
            assert said.count(name) <= 1, (name, said)
        s.close()
    finally:
        pipeline.cleanup()
