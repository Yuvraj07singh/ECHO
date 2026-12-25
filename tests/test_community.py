"""Browser-side landmarks, community contributions, review queue and dataset."""

import io
import json
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from echo.api.app import create_app


def _load_make_hand():
    # Tests run in importlib mode, so load the shared real-hand helpers by path.
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("_echo_test_pipeline", Path(__file__).with_name("test_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_helpers = _load_make_hand()


def _ily_vector() -> list[float]:
    vec = _helpers._vec(right=_helpers._real_hand("ily"))  # a real I-love-you hand
    return [float(v) for v in vec]


def _client(tmp_path, **api):
    overrides = {
        "api": api,
        "paths": {
            "custom_data_dir": str(tmp_path / "custom"),
            "community_pending_dir": str(tmp_path / "pending"),
        },
    }
    return TestClient(create_app("config.yaml", overrides=overrides))


def _record(ws, label, language="isl", frames=12, vector=None, **extra):
    ws.send_json({"command": "start", "label": label, "language": language, **extra})
    first = ws.receive_json()
    if "error" in first:
        return first
    vec = vector if vector is not None else _ily_vector()
    for _ in range(frames):
        ws.send_json({"command": "frame", "landmarks": vec})
    ws.send_json({"command": "stop"})
    while True:
        msg = ws.receive_json()
        if msg.get("status") == "stopped":
            return msg


@pytest.mark.models
def test_browser_landmarks_are_recognised_without_server_tracking(tmp_path, monkeypatch):
    import echo.pipeline.realtime as rt

    monkeypatch.setattr(rt, "_HOLD_SECONDS", 0.0)
    with _client(tmp_path) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"video_aspect": 0.75})
            assert ws.receive_json()["status"] == "settings_updated"
            replies = []
            for i in range(8):
                ws.send_json({"landmarks": _ily_vector(), "seq": i})
                replies.append(ws.receive_json())
            res = replies[-1]
            assert res["sign"] == "i_love_you"
            assert [r["commit"] for r in replies].count(True) == 1  # said once
            assert res["seq"] == 7
            assert "landmarks" not in res  # the browser already has them
            assert client.app.state.pipeline._tracking_in_use == 0

            ws.send_json({"landmarks": [0.1] * 5})
            assert ws.receive_json()["error"] == "invalid_landmarks"
            ws.send_json({"landmarks": [True] * 189})
            assert ws.receive_json()["error"] == "invalid_landmarks"
            ws.send_text('{"landmarks": [' + ",".join(["NaN"] * 189) + "]}")
            assert ws.receive_json()["error"] == "invalid_landmarks"

            # No hands → nothing recognised, never a fake sign.
            ws.send_json({"landmarks": [0.0] * 189})
            res = ws.receive_json()
            assert res["landmarks_found"] is False and res["sign"] == ""


def test_server_tracking_is_capped(tmp_path):
    ok, buf = cv2.imencode(".jpg", np.zeros((60, 80, 3), dtype=np.uint8))
    jpeg = buf.tobytes()
    with _client(tmp_path, max_server_tracking=1) as client:
        with client.websocket_connect("/ws/translate") as a, client.websocket_connect("/ws/translate") as b:
            a.send_bytes(jpeg)
            assert "error" not in a.receive_json()
            b.send_bytes(jpeg)
            assert b.receive_json()["error"] == "server_tracking_busy"
            # The same session can still use browser tracking.
            b.send_json({"landmarks": _ily_vector()})
            assert "error" not in b.receive_json()


def test_local_contribution_shared_and_private(tmp_path):
    with _client(tmp_path) as client:
        with client.websocket_connect("/ws/collect") as ws:
            shared = _record(ws, "चाय", consent=True, contributor="Asha K.")
            assert shared["saved"] is True and shared["pending_review"] is False
            private = _record(ws, "my sign", language="asl", consent=False, contributor="Hidden")
            assert private["saved"] is True
            empty = _record(ws, "nothing", vector=[0.0] * 189)
            assert empty["saved"] is False and empty["reason"] == "no_hands"
            bad = _record(ws, "x", contributor="<script>")
            assert bad["error"] == "invalid_label"

        # Both are usable right away on a personal install.
        assert "चाय" in client.get("/api/signs?lang=isl").json()["signs"]
        assert "my sign" in client.get("/api/signs?lang=asl").json()["signs"]

        # Only the shared one is part of the open dataset.
        stats = client.get("/api/community/stats").json()
        assert stats["total_recordings"] == 1
        assert stats["languages"]["isl"]["signs"][0]["label"] == "चाय"
        assert stats["contributors"] == ["Asha K."]
        assert "asl" not in stats["languages"]

        res = client.get("/api/community/dataset?lang=isl")
        assert res.status_code == 200
        zf = zipfile.ZipFile(io.BytesIO(res.content))
        names = zf.namelist()
        assert "README.md" in names and "metadata.jsonl" in names
        assert any(n.startswith("samples/isl/") and n.endswith(".npy") for n in names)
        meta = [json.loads(line) for line in zf.read("metadata.jsonl").decode().splitlines()]
        assert meta[0]["label"] == "चाय" and meta[0]["contributor"] == "Asha K."
        assert "Asha K." in zf.read("README.md").decode()
        arr = np.load(io.BytesIO(zf.read(meta[0]["file"])))
        assert arr.shape == (12, 189)
        assert client.get("/api/community/dataset?lang=xx").status_code == 400


def test_review_queue(tmp_path):
    with _client(tmp_path, review_required=True, admin_token="s3cret") as client:
        with client.websocket_connect("/ws/collect") as ws:
            assert _record(ws, "namaste2")["error"] == "consent_required"
            res = _record(ws, "namaste2", consent=True)
            assert res["saved"] is True and res["pending_review"] is True

        # Not live and not public until approved.
        assert "namaste2" not in client.get("/api/signs?lang=isl").json()["signs"]
        assert client.get("/api/community/stats").json()["total_recordings"] == 0
        assert client.get("/api/community/stats").json()["pending"] == 1

        assert client.get("/api/review/pending").status_code == 401
        bad = client.get("/api/review/pending", headers={"Authorization": "Bearer nope"})
        assert bad.status_code == 401
        auth = {"Authorization": "Bearer s3cret"}
        items = client.get("/api/review/pending", headers=auth).json()["items"]
        assert len(items) == 1
        sample_id = items[0]["id"]

        preview = client.get(f"/api/review/{sample_id}/preview", headers=auth).json()
        assert preview["label"] == "namaste2" and len(preview["frames"][0]) == 42
        assert client.get("/api/review/..%2F..%2Fconfig/preview", headers=auth).status_code == 404

        assert client.post(f"/api/review/{sample_id}/approve", headers=auth).status_code == 200
        assert "namaste2" in client.get("/api/signs?lang=isl").json()["signs"]
        assert client.get("/api/community/stats").json()["total_recordings"] == 1
        assert client.post(f"/api/review/{sample_id}/approve", headers=auth).status_code == 404

        with client.websocket_connect("/ws/collect") as ws:
            _record(ws, "spam", consent=True)
        sample_id = client.get("/api/review/pending", headers=auth).json()["items"][0]["id"]
        assert client.post(f"/api/review/{sample_id}/reject", headers=auth).status_code == 200
        assert client.get("/api/review/pending", headers=auth).json()["total"] == 0


def test_review_api_disabled_without_token(tmp_path):
    with _client(tmp_path) as client:
        assert client.get("/api/review/pending").status_code == 404


def test_contributions_are_rate_limited(tmp_path):
    with _client(tmp_path, contributions_per_hour=1) as client:
        with client.websocket_connect("/ws/collect") as ws:
            assert _record(ws, "one", consent=True)["saved"] is True
            assert _record(ws, "two", consent=True)["error"] == "rate_limited"


def test_permissions_allow_microphone_for_captions(tmp_path):
    with _client(tmp_path) as client:
        res = client.get("/talk")
        assert "microphone=(self)" in res.headers["permissions-policy"]
        wasm = client.get("/static/vendor/mediapipe/vision_wasm_internal.wasm")
        assert wasm.headers["content-type"] == "application/wasm"
        mjs = client.get("/static/vendor/mediapipe/vision_bundle.mjs")
        assert "javascript" in mjs.headers["content-type"]
