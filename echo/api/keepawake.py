"""
echo.api.keepawake — keep a free-plan host from putting the demo to sleep
==========================================================================

Render's free plan stops a service after 15 minutes without an incoming request, and the next
visitor then waits half a minute or more while it starts again.  A scheduled GitHub workflow was
meant to prevent that, but GitHub runs a ten-minute schedule only every few hours.  So the server
asks for its own public health page every ten minutes.  The request leaves the server and comes back
in through the host's front door, so it counts as a visit.  One always-on service uses at most 744
of Render's 750 free instance-hours in a month.

On wherever Render gives the service's public address (``RENDER_EXTERNAL_URL``).
``ECHO_KEEP_AWAKE_URL`` names another address (https only); ``ECHO_KEEP_AWAKE=0`` turns it off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import urllib.request
from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

# Render stops a free service after 15 minutes without a request.
INTERVAL_SECONDS = 10 * 60
FIRST_DELAY_SECONDS = 60
_OFF = {"0", "false", "no", "off"}


def keep_awake_url(env: Mapping[str, str] | None = None) -> str | None:
    """The health address to request, or None when keeping awake is off or has no address."""
    env = os.environ if env is None else env
    if env.get("ECHO_KEEP_AWAKE", "").strip().lower() in _OFF:
        return None
    base = (env.get("ECHO_KEEP_AWAKE_URL") or env.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    if not base.startswith("https://") or any(c in base for c in " \t\r\n?#"):
        return None
    return f"{base}/api/health"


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
) -> None:
    """Request ``url`` every ``interval`` seconds until cancelled; failures are logged, not raised."""
    await asyncio.sleep(first_delay)
    failures = 0
    while True:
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
