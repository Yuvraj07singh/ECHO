"""Abuse protection for a public server: rate limits, size limits, session budgets, headers."""

import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from echo.api.app import PUBLIC_LIMITS, create_app
from echo.api.protection import TokenBucket, Usage, client_ip


def _public(**overrides):
    api = {**PUBLIC_LIMITS, **overrides}
    return TestClient(create_app("config.yaml", overrides={"api": api}))


def _scope(peer="10.0.0.1", forwarded=None):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return {"client": (peer, 1234), "headers": headers}


def test_client_ip_trusts_only_the_proxy_entry():
    # The caller can type anything into X-Forwarded-For; the proxy appends the real address last.
    assert client_ip(_scope(forwarded="6.6.6.6, 203.0.113.9"), proxy_hops=1) == "203.0.113.9"
    assert client_ip(_scope(forwarded="203.0.113.9"), proxy_hops=1) == "203.0.113.9"
    # No proxy configured: the header is ignored entirely.
    assert client_ip(_scope(forwarded="6.6.6.6"), proxy_hops=0) == "10.0.0.1"
    # IPv6: one home connection gets a whole /64, so it counts as one caller.
    a = client_ip(_scope(peer="2001:db8:1:2::1"))
    b = client_ip(_scope(peer="2001:db8:1:2:ffff::9"))
    assert a == b == "2001:db8:1:2::/64"
    assert client_ip(_scope(peer="not-an-ip")) == "invalid"


def test_client_ip_from_edge_header_on_render():
    # Render: Cloudflare sets CF-Connecting-IP; X-Forwarded-For ends with changing proxy addresses.
    scope = _scope(forwarded="6.6.6.6, 203.0.113.9, 172.70.1.2, 10.0.5.7")
    scope["headers"].append((b"cf-connecting-ip", b"203.0.113.9"))
    assert client_ip(scope, proxy_hops=1, header="CF-Connecting-IP") == "203.0.113.9"
    # Header missing (not behind Cloudflare): fall back to X-Forwarded-For.
    assert client_ip(_scope(forwarded="203.0.113.9"), proxy_hops=1, header="cf-connecting-ip") == "203.0.113.9"


def test_client_ip_behind_cloudfront_ignores_a_forged_edge_header():
    # AWS: CloudFront appends the visitor's address to X-Forwarded-For and forwards every other
    # header as sent, so a CF-Connecting-IP here comes from the visitor and must not count.
    scope = _scope(forwarded="6.6.6.6, 203.0.113.9")
    scope["headers"].append((b"cf-connecting-ip", b"1.2.3.4"))
    assert client_ip(scope, proxy_hops=1, header="") == "203.0.113.9"


def test_public_rate_limit_behind_render():
    with _public(http_per_minute=10, client_ip_header="cf-connecting-ip") as client:

        def get(proxy):  # same visitor, a different Render proxy each time
            return client.get(
                "/api/languages",
                headers={
                    "cf-connecting-ip": "203.0.113.9",
                    "x-forwarded-for": f"203.0.113.9, 172.70.0.{proxy}, 10.0.0.{proxy}",
                },
            )

        assert 429 in [get(i).status_code for i in range(15)]
        assert client.get("/api/languages", headers={"cf-connecting-ip": "198.51.100.7"}).status_code == 200


def test_token_bucket_limits_bursts_and_bounds_memory():
    bucket = TokenBucket(per_minute=60, burst=5, max_keys=100)
    assert all(bucket.allow("a") for _ in range(5))
    assert not bucket.allow("a")
    assert bucket.retry_after("a") >= 1
    assert bucket.allow("b")  # other callers unaffected
    for i in range(1000):  # a flood of fresh addresses can't grow memory without bound
        bucket.allow(f"ip{i}")
    assert len(bucket._buckets) <= 100
    assert TokenBucket(0, 0).allow("x")  # 0 = off


def test_usage_limits_sessions_and_daily_minutes():
    usage = Usage(sessions_per_ip=2, daily_minutes_per_ip=1, daily_minutes_total=3)
    assert usage.open("a") is None and usage.open("a") is None
    assert usage.open("a") == "too_many_sessions"
    usage.close("a")
    assert usage.open("a") is None
    assert usage.charge("a", 30) is None
    assert usage.charge("a", 40) == "daily_limit"  # 70 s > 1 minute for this visitor
    usage.close("a")
    usage.close("a")
    assert usage.open("a") == "daily_limit"
    assert usage.open("b") is None  # others still welcome...
    usage.charge("b", 200)
    usage.close("b")
    assert usage.open("c") == "daily_limit"  # ...until the whole day's budget (3 min) is spent


def test_public_http_rate_limit_and_exemptions():
    # As behind Cloud Run: the proxy appends the visitor's real address to X-Forwarded-For.
    real = {"x-forwarded-for": "203.0.113.9"}
    with _public(http_per_minute=10) as client:
        codes = [client.get("/api/languages", headers=real).status_code for _ in range(12)]
        assert codes[:5] == [200] * 5
        assert 429 in codes
        res = client.get("/api/languages", headers=real)
        assert res.status_code == 429 and int(res.headers["retry-after"]) >= 1
        # Health checks have their own allowance: not used up by page requests...
        assert all(client.get("/api/health", headers=real).status_code == 200 for _ in range(20))
        # A visitor faking X-Forwarded-For doesn't get a fresh allowance.
        spoofed = client.get("/api/languages", headers={"x-forwarded-for": "1.2.3.4, 203.0.113.9"})
        assert spoofed.status_code == 429
        # A different visitor is unaffected.
        assert client.get("/api/languages", headers={"x-forwarded-for": "198.51.100.7"}).status_code == 200


def test_health_checks_are_limited_separately():
    from echo.api.protection import PROBES_PER_MINUTE

    caller = {"x-forwarded-for": "203.0.113.20"}
    with _public() as client:
        codes = [client.get("/api/health", headers=caller).status_code for _ in range(PROBES_PER_MINUTE // 3 + 5)]
        assert codes[: PROBES_PER_MINUTE // 3 - 5] == [200] * (PROBES_PER_MINUTE // 3 - 5)
        assert codes[-1] == 429  # ...but not unlimited
        assert client.get("/api/health", headers={"x-forwarded-for": "198.51.100.8"}).status_code == 200


def test_public_request_size_limits():
    with _public() as client:
        big = client.post("/api/tts", content=b"x" * (70 * 1024), headers={"content-type": "application/json"})
        assert big.status_code == 413
        ok = client.post("/api/settings", json={"sign_language": "asl"})
        assert ok.status_code == 200


def test_public_headers_and_no_api_docs():
    with _public() as client:
        res = client.get("/")
        csp = res.headers["content-security-policy"]
        assert "script-src 'self' 'wasm-unsafe-eval'" in csp
        assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
        assert "frame-ancestors 'none'" in csp
        assert res.headers["x-frame-options"] == "DENY"
        assert "max-age" in res.headers["strict-transport-security"]
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(path).status_code == 404
        # A hostile Host header can't inject into the policy.
        evil = client.get("/", headers={"host": "x; script-src *"})
        assert "script-src *" not in evil.headers["content-security-policy"]
        assert (
            client.post(
                "/api/csp-report", content=b"{}", headers={"content-type": "application/csp-report"}
            ).status_code
            == 204
        )


def test_public_ws_needs_origin_and_limits_sessions_per_visitor():
    origin = {"origin": "http://testserver"}
    with _public(sessions_per_ip=1) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/translate") as ws:  # no Origin: not a browser page
                ws.receive_json()
        with client.websocket_connect("/ws/translate", headers=origin) as ws1:
            ws1.send_text(json.dumps({"sign_language": "asl"}))
            assert ws1.receive_json()["status"] == "settings_updated"
            with client.websocket_connect("/ws/translate", headers=origin) as ws2:
                assert ws2.receive_json()["error"] == "too_many_sessions"
        # The first one closed: the slot is free again.
        with client.websocket_connect("/ws/translate", headers=origin) as ws3:
            ws3.send_text(json.dumps({"reset": True}))
            assert ws3.receive_json()["status"] == "settings_updated"


def test_public_ws_flood_is_slowed_then_closed():
    origin = {"origin": "http://testserver"}
    with _public(frames_per_second=5) as client:
        with client.websocket_connect("/ws/translate", headers=origin) as ws:
            replies = []
            for _ in range(15):
                ws.send_text(json.dumps({"reset": True}))
                replies.append(ws.receive_json())
            assert sum(r.get("error") == "slow_down" for r in replies) >= 4


def test_public_ws_connection_rate():
    origin = {"origin": "http://testserver"}
    with _public(ws_connects_per_minute=4) as client:
        errors = []
        for _ in range(6):
            with client.websocket_connect("/ws/translate", headers=origin) as ws:
                ws.send_text(json.dumps({"reset": True}))
                errors.append(ws.receive_json().get("error"))
        assert "too_many_connections" in errors
