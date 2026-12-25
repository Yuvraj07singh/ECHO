"""Tests for FastAPI REST and WebSocket endpoints."""

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from echo.api.app import create_app


def _client(**api_overrides):
    return TestClient(create_app("config.yaml", overrides={"api": api_overrides}))


def _blank_jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


@pytest.mark.models
def test_http_endpoints_and_pages():
    with _client() as client:
        for route in ("/", "/talk", "/translator", "/contribute", "/status", "/review"):
            res = client.get(route)
            assert res.status_code == 200
            assert res.headers["x-content-type-options"] == "nosniff"

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert health.json()["simulation_enabled"] is False

        ready = client.get("/api/ready")
        assert ready.status_code == 200, ready.json()
        assert ready.json()["checks"]["landmark_extractor"] != "none"

        langs = client.get("/api/languages")
        assert "asl" in langs.json()["sign_languages"]

        signs = client.get("/api/signs")
        assert signs.json()["count"] > 0

        assert client.get("/api/stats").status_code == 200


def test_settings_endpoint_validates_and_does_not_mutate_server():
    with _client() as client:
        ok = client.post("/api/settings", json={"sign_language": "isl", "confidence_threshold": 0.7})
        assert ok.status_code == 200
        assert ok.json()["settings"]["sign_language"] == "isl"
        assert client.app.state.pipeline._default_language == "asl"

        bad = client.post("/api/settings", json={"sign_language": "klingon"})
        assert bad.status_code == 400
        bad = client.post("/api/settings", json={"target_languages": ["<script>"]})
        assert bad.status_code == 400


def test_tts_rejects_oversized_text():
    with _client() as client:
        res = client.post("/api/tts", json={"text": "a" * 501, "lang": "en"})
        assert res.status_code == 400
        res = client.post("/api/tts", json={"text": "hi", "lang": "../etc"})
        assert res.status_code == 400


def test_websocket_frames_binary_and_base64():
    with _client() as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_bytes(_blank_jpeg())
            res = ws.receive_json()
            assert "error" not in res
            assert res["landmarks_found"] is False
            assert res["sign"] == ""

            b64 = base64.b64encode(_blank_jpeg()).decode("ascii")
            ws.send_json({"frame": b64, "sign_language": "isl"})
            res = ws.receive_json()
            assert "fps" in res and "error" not in res


def test_websocket_never_fakes_predictions_on_bad_input():
    with _client() as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"frame": "!!!not-base64!!!"})
            assert ws.receive_json()["error"] == "invalid_base64"

            ws.send_bytes(b"not an image")
            res = ws.receive_json()
            assert res["error"] == "invalid_frame"
            assert "sign" not in res

            ws.send_json({"simulate": True})
            assert ws.receive_json()["error"] == "simulation_disabled"

            ws.send_json({"sign_language": "xx"})
            assert ws.receive_json()["error"] == "invalid_settings"

            ws.send_json({"confidence_threshold": 0.8})
            ack = ws.receive_json()
            assert ack["status"] == "settings_updated"
            assert ack["confidence_threshold"] == 0.8


def test_websocket_frame_size_limit():
    with _client(max_frame_bytes=1024) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_bytes(b"\xff" * 2048)
            assert ws.receive_json()["error"] == "frame_too_large"


def test_websocket_simulation_when_enabled():
    with _client(enable_simulation=True) as client:
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"simulate": True})
            data = ws.receive_json()
            assert data["sign"] and data["simulated"] is True


def test_websocket_session_limit():
    with _client(max_sessions=1) as client:
        with client.websocket_connect("/ws/translate") as ws1:
            ws1.send_bytes(_blank_jpeg())
            ws1.receive_json()
            with client.websocket_connect("/ws/translate") as ws2:
                assert ws2.receive_json()["error"] == "server_busy"
        # Slot is released (asynchronously) after the first client disconnects.
        import time

        deadline = time.monotonic() + 5
        while client.app.state.pipeline.active_sessions and time.monotonic() < deadline:
            time.sleep(0.05)
        with client.websocket_connect("/ws/translate") as ws3:
            ws3.send_bytes(_blank_jpeg())
            assert "error" not in ws3.receive_json()


def test_websocket_rejects_foreign_origin():
    with _client() as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/translate", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_json()
        # Same-host origin is allowed.
        with client.websocket_connect("/ws/translate", headers={"origin": "http://testserver"}) as ws:
            ws.send_bytes(_blank_jpeg())
            assert "error" not in ws.receive_json()


@pytest.mark.parametrize("path", ["/ws/translate", "/ws/collect"])
@pytest.mark.parametrize(
    ("origin", "public", "accepted"),
    [
        (None, False, True),  # a local tool without Origin
        (None, True, False),  # a public server requires Origin on every socket
        ("https://evil.example", False, False),
        ("https://evil.example", True, False),
        ("http://testserver", True, True),  # the server's own pages
    ],
)
def test_every_websocket_applies_the_origin_policy(path, origin, public, accepted):
    with _client(public=public, enable_collector=True) as client:
        headers = {"origin": origin} if origin else {}
        if not accepted:
            with pytest.raises(WebSocketDisconnect) as closed:
                with client.websocket_connect(path, headers=headers) as ws:
                    ws.receive_json()
            assert closed.value.code == 1008
            return
        with client.websocket_connect(path, headers=headers) as ws:
            if path == "/ws/translate":
                ws.send_bytes(_blank_jpeg())
                assert "error" not in ws.receive_json()
            else:
                ws.send_json({"command": "start", "label": "../bad", "language": "asl"})
                assert ws.receive_json()["error"] == "invalid_label"  # accepted, then validated


def test_collector_rejects_path_traversal_label(tmp_path):
    app = create_app("config.yaml", overrides={"paths": {"custom_data_dir": str(tmp_path)}})
    with TestClient(app) as client:
        with client.websocket_connect("/ws/collect") as ws:
            ws.send_json({"command": "start", "label": "../../evil", "language": "asl"})
            assert ws.receive_json()["error"] == "invalid_label"


def test_collector_can_be_disabled():
    with _client(enable_collector=False) as client:
        assert client.get("/contribute").status_code == 404
        assert client.get("/teach").status_code == 404
        assert client.get("/collector").status_code == 404
        assert client.get("/api/collector/samples").status_code == 404
        with client.websocket_connect("/ws/collect") as ws:
            assert ws.receive_json()["error"] == "collector_disabled"


@pytest.mark.models
def test_pages_signs_by_language_and_redirects():
    with _client() as client:
        for route in ("/contribute", "/status", "/signs"):
            assert client.get(route).status_code == 200

        # Sign dictionary: every sign, and a real example to replay.
        d = client.get("/api/dictionary?lang=asl").json()
        names = {e["sign"]: e for e in d["signs"]}
        assert "good" in names and names["good"]["demo"] is True
        demo = client.get("/api/dictionary/demo?lang=asl&sign=good").json()
        assert len(demo["frames"]) >= 1 and len(demo["frames"][0]) == 63
        assert client.get("/api/dictionary/demo?lang=asl&sign=nope").status_code == 404
        assert client.get("/api/dictionary?lang=xx").status_code == 400
        for old in ("/teach", "/collector"):
            res = client.get(old, follow_redirects=False)
            assert res.status_code == 308 and res.headers["location"] == "/contribute"
        res = client.get("/dashboard", follow_redirects=False)
        assert res.status_code == 308 and res.headers["location"] == "/status"

        asl = client.get("/api/signs?lang=asl").json()["signs"]
        isl = client.get("/api/signs?lang=isl").json()["signs"]
        assert "L" in asl and "L" not in isl and "namaste" in isl
        assert client.get("/api/signs?lang=xyz").status_code == 400

        # The hand-shape model is serving: its real test score and curve are reported.
        stats = client.get("/api/stats").json()
        assert stats["handshape_model"]["test_accuracy"] > 0.95
        assert stats["handshape_model"]["test_hands"] > 100_000
        # The training curve comes from a local log (logs/ is not in the repository).
        if Path("logs/training_history.json").exists():
            assert stats["training_history"] is not None

        for asset in ("/static/js/hand.js", "/static/js/site.js", "/static/fonts/geist-latin.woff2"):
            assert client.get(asset).status_code == 200


def test_public_mode_about_page_and_browser_only_tracking():
    """Public server: contributions off, no server-side camera tracking, honest About page."""
    with _client(enable_collector=False, max_server_tracking=0) as client:
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json()["checks"]["landmark_extractor"] == "browser"
        assert client.get("/contribute").status_code == 404
        page = client.get("/about")
        assert page.status_code == 200
        assert "How accurate is it?" in page.text
        assert "Camera pictures are never sent" in page.text
        assert "Contributions are off" in page.text
        # Camera images are refused instead of being tracked on the server.
        img = base64.b64encode(cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()).decode()
        with client.websocket_connect("/ws/translate") as ws:
            ws.send_json({"frame": img})
            assert ws.receive_json().get("error") == "server_tracking_busy"


def test_about_rows_come_from_model_metadata(tmp_path):
    import json

    from echo.api.about import accuracy_rows

    (tmp_path / "isl_signs.json").write_text(
        json.dumps(
            {
                "labels": ["a", "b", "__blank__"],
                "test_top1": 0.985,
                "test_top5": 0.9956,
                "test_clips": 10,
                "test_is_unseen_signers": False,
            }
        ),
        encoding="utf-8",
    )
    rows = accuracy_rows(tmp_path)
    assert rows[0]["task"] == "One sign at a time (2 signs)"
    assert rows[0]["result"] == "98.5% right first guess, 99.6% in its top 5"  # never rounded up to 99/100%
    assert "also in its training data" in rows[0]["test"]


def test_framing_allowed_only_for_listed_sites():
    with _client() as client:
        assert client.get("/about").headers.get("x-frame-options") == "DENY"
    with _client(frame_ancestors=["https://huggingface.co", "http://evil.example"]) as client:
        h = client.get("/about").headers
        assert "x-frame-options" not in h
        assert "frame-ancestors 'self' https://huggingface.co;" in h["content-security-policy"]  # https only
        assert "evil.example" not in h["content-security-policy"]


def test_tts_is_rate_limited_per_visitor():
    with _client(tts_per_minute=2) as client:
        codes = [client.post("/api/tts", json={"text": ""}).status_code for _ in range(3)]
        assert codes[:2] == [400, 400] and codes[2] == 429


def test_installable_app_files_are_served():
    from fastapi.testclient import TestClient

    from echo.api.app import create_app

    with TestClient(create_app("config.yaml")) as client:
        m = client.get("/manifest.webmanifest")
        assert m.status_code == 200 and m.headers["content-type"].startswith("application/manifest+json")
        data = m.json()
        assert data["display"] == "standalone" and any(i.get("purpose") == "maskable" for i in data["icons"])
        for icon in data["icons"]:
            assert client.get(icon["src"]).status_code == 200
        sw = client.get("/sw.js")
        assert sw.status_code == 200 and sw.headers["cache-control"] == "no-cache"
        assert client.get("/static/offline.html").status_code == 200
        assert 'rel="manifest"' in client.get("/talk").text
