"""Keeping a free-plan host awake: which address is requested, and the request loop."""

import asyncio
from datetime import UTC, datetime

import pytest

from echo.api.keepawake import awake_hours, is_awake_time, keep_awake, keep_awake_url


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
        task = asyncio.create_task(
            keep_awake("https://h.example/api/health", interval=0.01, first_delay=0, ping=ping, hours=(0, 24, 0))
        )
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


@pytest.mark.parametrize(
    ("utc", "expected"),
    [
        ("2027-01-01T01:29", False),  # 06:59 in India
        ("2027-01-01T01:30", True),  # 07:00
        ("2027-01-01T12:00", True),  # 17:30
        ("2027-01-01T18:29", True),  # 23:59
        ("2027-01-01T18:30", False),  # midnight
        ("2027-01-01T22:00", False),  # 03:30
    ],
)
def test_awake_only_in_the_daytime_in_india_by_default(utc, expected):
    now = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    assert is_awake_time(now, *awake_hours({})) is expected


def test_awake_hours_settings():
    assert awake_hours({"ECHO_KEEP_AWAKE_HOURS": "0-24"})[:2] == (0.0, 24.0)
    assert awake_hours({"ECHO_KEEP_AWAKE_HOURS": "nonsense", "ECHO_KEEP_AWAKE_UTC_OFFSET": "x"}) == (7.0, 24.0, 5.5)
    assert awake_hours({"ECHO_KEEP_AWAKE_UTC_OFFSET": "-5"})[2] == -5.0
    noon = datetime(2027, 1, 1, 12, tzinfo=UTC)
    assert is_awake_time(noon, 0, 24, 0)  # always
    assert is_awake_time(noon, 22, 6, 0) is False  # a window across midnight
    assert is_awake_time(datetime(2027, 1, 1, 23, tzinfo=UTC), 22, 6, 0)


def test_keep_awake_stays_quiet_at_night():
    calls = []
    night = datetime(2027, 1, 1, 21, tzinfo=UTC)  # 02:30 in India

    async def run():
        task = asyncio.create_task(
            keep_awake(
                "https://h.example/api/health",
                interval=0.01,
                first_delay=0,
                ping=lambda url: calls.append(url) or 200,
                hours=(7.0, 24.0, 5.5),
                clock=lambda: night,
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert calls == []
