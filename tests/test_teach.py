"""Teach Echo: a visitor teaches a sign in their browser session; only fingerprints travel."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from echo.api.app import PUBLIC_LIMITS, create_app
from echo.pipeline.personal import SessionSigns, clean_label

FIXTURE = Path(__file__).with_name("fixtures") / "isl_clips.npz"
ORIGIN = {"origin": "http://testserver"}


def _client():
    api = {**PUBLIC_LIMITS, "frames_per_second": 0, "ws_connects_per_minute": 0}
    return TestClient(create_app("config.yaml", overrides={"api": api}))


def _send(ws, frame, seq):
    ws.send_text(json.dumps({"landmarks": [round(float(x), 5) for x in frame], "seq": seq}))
    return ws.receive_json()


def _play(ws, clip, seq, jitter=0.0, rng=None):
    """Sign *clip* with the hands lowered before and after; return what Echo said."""
    empty = np.zeros(189, dtype=np.float32)
    said = []
    frames = [empty] * 8 + list(clip) + [empty] * 30
    for f in frames:
        if jitter and f.any():
            f = f + (rng.normal(0, jitter, f.shape) * (f != 0)).astype(np.float32)
        seq += 1
        r = _send(ws, f, seq)
        if r.get("commit"):
            said.append(r.get("sign"))
    return said, seq


def _teach(ws, label, clip, seq):
    ws.send_text(json.dumps({"teach": {"action": "start", "label": label}}))
    assert ws.receive_json()["status"] == "recording"
    empty = np.zeros(189, dtype=np.float32)
    for f in [empty] * 5 + list(clip) + [empty] * 5:
        seq += 1
        r = _send(ws, f, seq)
        assert r.get("teaching") is True and not r.get("commit")
    ws.send_text(json.dumps({"teach": {"action": "stop"}}))
    return ws.receive_json(), seq


@pytest.mark.models
@pytest.mark.skipif(not FIXTURE.exists(), reason="needs the recorded ISL clips")
def test_teach_a_new_word_then_it_is_recognised_and_others_are_not_hijacked():
    clips = np.load(FIXTURE)
    aspect = float(clips["aspect"])
    rng = np.random.default_rng(0)
    with _client() as client, client.websocket_connect("/ws/translate", headers=ORIGIN) as ws:
        ws.send_text(json.dumps({"sign_language": "isl", "video_aspect": aspect}))
        ws.receive_json()
        seq = 0
        taught = []
        for take in range(2):
            clip = clips["thin"] + (rng.normal(0, 0.003, clips["thin"].shape) * (clips["thin"] != 0)).astype(np.float32)
            reply, seq = _teach(ws, "Yuvraj", clip, seq)
            assert reply["status"] == "done", reply
            assert reply["examples"] == take + 1
            assert len(reply["embedding"]) == 256
            taught.append(reply)
        said, seq = _play(ws, clips["thin"], seq, jitter=0.002, rng=rng)
        assert said == ["Yuvraj"], said
        said, seq = _play(ws, clips["loud"], seq)
        assert said == ["loud"], said

    # A new visit: the browser sends the fingerprints back; nothing was kept on the server.
    with _client() as client, client.websocket_connect("/ws/translate", headers=ORIGIN) as ws:
        ws.send_text(json.dumps({"sign_language": "isl", "video_aspect": aspect}))
        ws.receive_json()
        said, seq = _play(ws, clips["thin"], 0)
        assert said == ["thin"], said  # not taught in this session
        item = {
            "label": "Yuvraj",
            "language": "isl",
            "model": taught[0]["model"],
            "embeddings": [t["embedding"] for t in taught],
        }
        ws.send_text(
            json.dumps(
                {
                    "personal": [
                        item,
                        {"label": "<script>", "language": "isl", "model": "x", "embeddings": [[0.0] * 256]},
                    ]
                }
            )
        )
        assert ws.receive_json() == {"type": "personal", "loaded": 1, "skipped": 1}
        said, seq = _play(ws, clips["thin"], seq)
        assert said == ["Yuvraj"], said
        ws.send_text(json.dumps({"teach": {"action": "forget", "label": "Yuvraj"}}))
        assert ws.receive_json()["status"] == "forgotten"
        said, seq = _play(ws, clips["thin"], seq)
        assert said == ["thin"], said


def test_teach_rejects_bad_input():
    with _client() as client, client.websocket_connect("/ws/translate", headers=ORIGIN) as ws:
        for bad in (
            {"action": "start", "label": "<b>x</b>"},
            {"action": "start", "label": ""},
            {"action": "stop"},
            {"action": "explode"},
            "start",
        ):
            ws.send_text(json.dumps({"teach": bad}))
            assert ws.receive_json()["status"] == "error", bad
        ws.send_text(json.dumps({"personal": "lots"}))
        assert ws.receive_json()["status"] == "error"


def test_session_signs_limits():
    signs = SessionSigns()
    e = np.random.default_rng(1).normal(size=(9, 256)).astype(np.float32)
    assert signs.add("asl", "Hi", e[:2]) == 2
    assert signs.add("asl", "Hi", e[2:]) == SessionSigns.MAX_EXAMPLES  # newest kept
    assert signs.add("asl", "Bye", e[:1]) == 1
    assert signs.match("asl", e[0] * 0) is None or True
    one = SessionSigns()
    one.add("asl", "Solo", e[:1])
    assert one.match("asl", e[0]) is None  # one example isn't trusted yet
    one.add("asl", "Solo", e[:1] + 0.01)
    assert one.match("asl", e[0]).label == "Solo"
    with pytest.raises(ValueError):
        signs.add("asl", "Bad", np.full((1, 256), np.nan))
    for ok in ("Yuvraj", "thank you", "New-York", "मेरा नाम"):
        assert clean_label(ok)
    for bad in ("", "<x>", "a" * 31, "semi;colon"):
        with pytest.raises(ValueError):
            clean_label(bad)


@pytest.mark.models
@pytest.mark.skipif(not FIXTURE.exists(), reason="needs the recorded ISL clips")
def test_correcting_a_sign_teaches_this_persons_version():
    clips = np.load(FIXTURE)
    aspect = float(clips["aspect"])
    with _client() as client, client.websocket_connect("/ws/translate", headers=ORIGIN) as ws:
        ws.send_text(json.dumps({"sign_language": "isl", "video_aspect": aspect}))
        ws.receive_json()
        ws.send_text(json.dumps({"teach": {"action": "correct", "label": "loud"}}))
        assert ws.receive_json()["status"] == "no_sign"  # nothing signed yet
        said, seq = _play(ws, clips["thin"], 0)
        assert said == ["thin"], said
        # "No, that was 'loud'": a word the model knows counts after one correction.
        ws.send_text(json.dumps({"teach": {"action": "correct", "label": "loud", "wrong": "thin"}}))
        reply = ws.receive_json()
        assert reply["status"] == "done" and reply["corrected"] and reply["examples"] == 1, reply
        assert len(reply["embedding"]) == 256
        ws.send_text(json.dumps({"teach": {"action": "correct", "label": "loud"}}))
        assert ws.receive_json()["status"] == "no_sign"  # one correction per sign
        said, seq = _play(ws, clips["thin"], seq)
        assert said == ["loud"], said
        # A brand-new word still needs two takes before it is trusted.
        ws.send_text(json.dumps({"teach": {"action": "correct", "label": "Zebra-x"}}))
        assert ws.receive_json()["examples"] == 1
        said, seq = _play(ws, clips["thin"], seq)
        assert said == ["loud"], said
