"""Keeping a free-plan host awake: which address is requested, and the request loop."""

import asyncio

import pytest

from echo.api.keepawake import keep_awake, keep_awake_url


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),  # not on a host that gives an address: off
        ({"RENDER_EXTERNAL_URL": "https://echo-sign.onrender.com"}, "https://echo-sign.onrender.com/api/health"),
        ({"RENDER_EXTERNAL_URL": "https://echo-sign.onrender.com/"}, "https://echo-sign.onrender.com/api/health"),
        (
            {"RENDER_EXTERNAL_URL": "https://a.onrender.com", "ECHO_KEEP_AWAKE_URL": "https://b.example.org"},
            "https://b.example.org/api/health",
        ),
        ({"RENDER_EXTERNAL_URL": "https://echo-sign.onrender.com", "ECHO_KEEP_AWAKE": "0"}, None),
        ({"RENDER_EXTERNAL_URL": "https://echo-sign.onrender.com", "ECHO_KEEP_AWAKE": "off"}, None),
        ({"ECHO_KEEP_AWAKE_URL": "http://plain.example.org"}, None),  # https only
        ({"ECHO_KEEP_AWAKE_URL": "file:///etc/passwd"}, None),
        ({"ECHO_KEEP_AWAKE_URL": "https://x.org/?a=b"}, None),
    ],
)
def test_keep_awake_url(env, expected):
    assert keep_awake_url(env) == expected


def test_keep_awake_requests_repeatedly_and_survives_failures():
    calls = []

    def ping(url):
        calls.append(url)
        if len(calls) == 2:
            raise OSError("network down")
        return 200

    async def run():
        task = asyncio.create_task(keep_awake("https://h.example/api/health", interval=0.01, first_delay=0, ping=ping))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if len(calls) >= 4:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(calls) >= 4  # kept going after the failed request
    assert set(calls) == {"https://h.example/api/health"}
