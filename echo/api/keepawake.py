"""
echo.api.keepawake — keep a free-plan host from putting the demo to sleep
==========================================================================

Render's free plan stops a service after 15 minutes without an incoming request, and the next
visitor then waits half a minute or more while it starts again.  A scheduled GitHub workflow was
meant to prevent that, but GitHub runs a ten-minute schedule only every few hours.  So the server
asks for its own public health page every ten minutes.  The request leaves the server and comes back
in through the host's front door, so it counts as a visit.

Awake around the clock, one service needs 744 of Render's 750 free instance-hours in a 31-day
month, and deploys (old and new copies run side by side for a while) used up the rest: in December
2026 the hours ran out and Render stopped the site until the month turned.  So the server keeps
itself awake only in the daytime, 07:00 to midnight India time by default (17 hours, about 530 a
month), and sleeps at night; a visitor at night waits for it to start.  The GitHub workflow
``keep-alive.yml`` wakes it in the morning.

On wherever Render gives the service's public address (``RENDER_EXTERNAL_URL``).
``ECHO_KEEP_AWAKE_URL`` names another address (https only); ``ECHO_KEEP_AWAKE=0`` turns it off.
``ECHO_KEEP_AWAKE_HOURS`` ("7-24", local hours; "0-24" = always) and ``ECHO_KEEP_AWAKE_UTC_OFFSET``
(hours, "5.5" = India) set the daytime window.
"""

from __future__ import annotations

import asyncio
import logging
import os
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# Render stops a free service after 15 minutes without a request.
INTERVAL_SECONDS = 10 * 60
FIRST_DELAY_SECONDS = 60
_OFF = {"0", "false", "no", "off"}
# Daytime window, local hours [start, end), and the local time zone as hours from UTC (India).
DEFAULT_HOURS = (7.0, 24.0)
DEFAULT_UTC_OFFSET = 5.5


def keep_awake_url(env: Mapping[str, str] | None = None) -> str | None:
    """The health address to request, or None when keeping awake is off or has no address."""
    env = os.environ if env is None else env
    if env.get("ECHO_KEEP_AWAKE", "").strip().lower() in _OFF:
        return None
    base = (env.get("ECHO_KEEP_AWAKE_URL") or env.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    if not base.startswith("https://") or any(c in base for c in " \t\r\n?#"):
        return None
    return f"{base}/api/health"


def awake_hours(env: Mapping[str, str] | None = None) -> tuple[float, float, float]:
    """(start, end, utc_offset): stay awake from ``start`` to ``end`` o'clock, local time."""
    env = os.environ if env is None else env
    start, end = DEFAULT_HOURS
    offset = DEFAULT_UTC_OFFSET
    try:
        a, b = (float(x) for x in env.get("ECHO_KEEP_AWAKE_HOURS", "").split("-"))
        if 0 <= a <= 24 and 0 <= b <= 24:
            start, end = a, b
    except ValueError:
        pass  # unset or malformed: the default window
    try:
        value = float(env.get("ECHO_KEEP_AWAKE_UTC_OFFSET", ""))
        if -12 <= value <= 14:
            offset = value
    except ValueError:
        pass
    return start, end, offset


def is_awake_time(now: datetime, start: float, end: float, utc_offset: float) -> bool:
    """Whether ``now`` (timezone-aware) falls in the daytime window; a window may wrap past midnight."""
    local = now.astimezone(timezone(timedelta(hours=utc_offset)))
    hour = local.hour + local.minute / 60
    if end - start >= 24 or start == end == 0:
        return True
    if start <= end:
        return start <= hour < end
    return hour >= start or hour < end


def _ping(url: str, timeout: float = 60.0) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": "echo-keep-awake"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (https only, from config)
        response.read(1024)
        return int(response.status)


async def keep_awake(
    url: str,
    interval: float = INTERVAL_SECONDS,
    first_delay: float = FIRST_DELAY_SECONDS,
    ping: Callable[[str], int] = _ping,
    hours: tuple[float, float, float] | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> None:
    """Request ``url`` every ``interval`` seconds in the daytime window (see :func:`awake_hours`)
    until cancelled; failures are logged, not raised."""
    start, end, offset = hours if hours is not None else awake_hours()
    await asyncio.sleep(first_delay)
    failures = 0
    while True:
        if not is_awake_time(clock(), start, end, offset):
            await asyncio.sleep(interval)  # night: let the host put the service to sleep
            continue
        try:
            status = await asyncio.to_thread(ping, url)
            if failures:
                logger.info("Keep-awake request answered again (HTTP %d).", status)
            failures = 0
        except Exception as exc:  # network trouble must never take the server down
            failures += 1
            if failures <= 3 or failures % 12 == 0:
                logger.warning("Keep-awake request to %s failed (%d in a row): %s", url, failures, exc)
        await asyncio.sleep(interval)
