"""
echo.api.protection — abuse protection for a public Echo server
=================================================================

* :func:`client_ip` — who is calling.  Behind a proxy the real address is the
  entry the proxy appended to ``X-Forwarded-For`` (Cloud Run: the last one); the
  entries before it are whatever the caller typed, so they are never trusted.
  Render sits behind Cloudflare and then its own proxies, whose addresses
  change from request to request, so there the address comes from
  ``CF-Connecting-IP``, which Cloudflare sets and refuses to let a caller forge.
  IPv6 addresses are grouped by /64, the block one home connection gets.
* :class:`TokenBucket` — "N per minute, with a burst of B", keyed by caller,
  in bounded memory (old callers are forgotten first).
* :class:`Usage` — live-session time: how many sessions one caller has open,
  and how many minutes one caller, and everyone together, used today.  The
  total is what a cloud host bills for, so capping it caps the bill.
* :class:`Guard` — ASGI middleware: per-caller request rates for pages, API
  and static files, and a size limit on request bodies.

Everything here is in process memory.  A restarted server starts counting
again; the cloud budget off-switch is the backstop for that.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]


def _group(address: str) -> str:
    """One key per caller: the address itself, or its /64 for IPv6."""
    address = address.strip().strip("[]")
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return "invalid"
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def client_ip(scope: Scope, proxy_hops: int = 0, header: str = "") -> str:
    """The caller's address, for rate limits.

    *header*: a header the host's edge sets to the caller's address and callers
    can't forge (``cf-connecting-ip`` on Render).  Used when present.
    *proxy_hops* is how many trusted proxies sit in front of the server, each
    appending one address to ``X-Forwarded-For``.  0 = no proxy: use the TCP peer.
    """
    if header:
        wanted = header.lower().encode("latin-1")
        for name, value in scope.get("headers") or []:
            if name == wanted:
                return _group(value.decode("latin-1"))
    if proxy_hops > 0:
        forwarded = b""
        for name, value in scope.get("headers") or []:
            if name == b"x-forwarded-for":
                # Several headers count as one comma-separated list, in order.
                forwarded = forwarded + b"," + value if forwarded else value
        hops = [h.strip() for h in forwarded.decode("latin-1").split(",") if h.strip()]
        if len(hops) >= proxy_hops:
            return _group(hops[-proxy_hops])
    client = scope.get("client")
    return _group(client[0]) if client else "unknown"


class TokenBucket:
    """*per_minute* events per caller on average, at most *burst* at once."""

    def __init__(self, per_minute: float, burst: float, max_keys: int = 50_000) -> None:
        self.rate = per_minute / 60.0
        self.burst = float(burst)
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate > 0 and self.burst > 0

    def allow(self, key: str, cost: float = 1.0) -> bool:
        if not self.enabled:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.pop(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            ok = tokens >= cost
            if ok:
                tokens -= cost
            self._buckets[key] = (tokens, now)  # most recent last
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
            return ok

    def retry_after(self, key: str, cost: float = 1.0) -> int:
        """Whole seconds until *key* may try again."""
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, time.monotonic()))
        if not self.enabled or tokens >= cost:
            return 0
        return max(1, int((cost - tokens) / self.rate + 0.999))


class Usage:
    """Live-session limits per caller and for the whole server, per UTC day."""

    def __init__(
        self, sessions_per_ip: int = 0, daily_minutes_per_ip: float = 0, daily_minutes_total: float = 0
    ) -> None:
        self.sessions_per_ip = int(sessions_per_ip)
        self.per_ip_seconds = float(daily_minutes_per_ip) * 60
        self.total_seconds = float(daily_minutes_total) * 60
        self._open: dict[str, int] = {}
        self._used: dict[str, float] = {}
        self._total = 0.0
        self._day = self._today()
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _roll(self) -> None:
        day = self._today()
        if day != self._day:
            self._day, self._used, self._total = day, {}, 0.0

    def _over(self, key: str) -> str | None:
        if self.total_seconds and self._total >= self.total_seconds:
            return "daily_limit"
        if self.per_ip_seconds and self._used.get(key, 0.0) >= self.per_ip_seconds:
            return "daily_limit"
        return None

    def open(self, key: str) -> str | None:
        """Start a session for *key*, or say why not ("too_many_sessions" / "daily_limit")."""
        with self._lock:
            self._roll()
            reason = self._over(key)
            if reason:
                return reason
            if self.sessions_per_ip and self._open.get(key, 0) >= self.sessions_per_ip:
                return "too_many_sessions"
            self._open[key] = self._open.get(key, 0) + 1
            return None

    def charge(self, key: str, seconds: float) -> str | None:
        """Count *seconds* of session time; returns "daily_limit" once a budget is spent."""
        with self._lock:
            self._roll()
            seconds = max(0.0, float(seconds))
            self._used[key] = self._used.get(key, 0.0) + seconds
            self._total += seconds
            if len(self._used) > 50_000:  # bound memory: forget the lightest users
                for k in sorted(self._used, key=self._used.get)[:25_000]:
                    self._used.pop(k, None)
            return self._over(key)

    def close(self, key: str) -> None:
        with self._lock:
            n = self._open.get(key, 0) - 1
            if n > 0:
                self._open[key] = n
            else:
                self._open.pop(key, None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._roll()
            return {
                "minutes_today": round(self._total / 60, 1),
                "daily_minutes_total": round(self.total_seconds / 60) or None,
            }


# The host's health checks and every page's feature check: their own, generous allowance,
# so they never compete with a visitor's page requests but can't be called without limit.
_PROBES = {"/api/health", "/api/ready"}
PROBES_PER_MINUTE = 300
_HEAVY = {"/api/community/dataset", "/api/collector/export", "/api/csp-report"}


class Guard:
    """Per-caller request rates and a body-size limit, for every HTTP request."""

    def __init__(
        self,
        app: Callable,
        *,
        proxy_hops: int,
        per_minute: int,
        static_per_minute: int,
        heavy_per_minute: int,
        max_body_bytes: int,
        ip_header: str = "",
    ) -> None:
        self.app = app
        self.proxy_hops = proxy_hops
        self.ip_header = ip_header
        self.max_body = max_body_bytes
        self.pages = TokenBucket(per_minute, max(10, per_minute // 2))
        self.static = TokenBucket(static_per_minute, max(40, static_per_minute // 2))
        self.heavy = TokenBucket(heavy_per_minute, max(1, heavy_per_minute))
        self.probes = TokenBucket(PROBES_PER_MINUTE, PROBES_PER_MINUTE // 3)

    def _bucket(self, path: str) -> TokenBucket | None:
        if path in _PROBES:
            return self.probes if self.pages.enabled else None
        if path in _HEAVY:
            return self.heavy
        if path.startswith("/static/"):
            return self.static
        return self.pages

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        bucket = self._bucket(path)
        key = client_ip(scope, self.proxy_hops, self.ip_header)
        if bucket is not None and not bucket.allow(key):
            wait = bucket.retry_after(key)
            await _reply(
                send, 429, {"error": "too many requests, slow down"}, path, [(b"retry-after", str(wait).encode())]
            )
            return

        if scope.get("method") in {"POST", "PUT", "PATCH", "DELETE"}:
            length = None
            for name, value in scope.get("headers") or []:
                if name == b"content-length":
                    try:
                        length = int(value)
                    except ValueError:
                        length = -1
            if length is None or length < 0:
                await _reply(send, 411, {"error": "content-length required"}, path)
                return
            if length > self.max_body:
                await _reply(send, 413, {"error": f"request too large (max {self.max_body} bytes)"}, path)
                return
        await self.app(scope, receive, send)


async def _reply(
    send: Send, status: int, body: dict[str, Any], path: str, extra: list[tuple[bytes, bytes]] | None = None
) -> None:
    if path.startswith("/api/"):
        data, ctype = json.dumps(body).encode(), b"application/json"
    else:
        data, ctype = (body.get("error", "error").capitalize() + ".").encode(), b"text/plain; charset=utf-8"
    headers = [
        (b"content-type", ctype),
        (b"content-length", str(len(data)).encode()),
        (b"cache-control", b"no-store"),
    ] + (extra or [])
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": data})


_INLINE_SCRIPT = re.compile(r"<script>(.*?)</script>", re.S)


def inline_script_hashes(web_dir: Path) -> list[str]:
    """CSP hashes of the pages' own inline scripts (the "open me through the server" notes).

    Allowing exactly these, by content, keeps every other inline script blocked.
    """
    hashes: set[str] = set()
    for page in sorted(Path(web_dir).glob("*.html")):
        for body in _INLINE_SCRIPT.findall(page.read_text(encoding="utf-8")):
            digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
            hashes.add(f"'sha256-{digest}'")
    return sorted(hashes)


def content_security_policy(
    host: str, secure: bool, frame_ancestors: list[str], script_hashes: list[str] | None = None
) -> str:
    """Only Echo's own files may run; the camera stream stays in the page."""
    ws = f"wss://{host}" if secure else f"ws://{host} wss://{host}"
    ancestors = " ".join(["'self'", *frame_ancestors]) if frame_ancestors else "'none'"
    return "; ".join(
        [
            "default-src 'self'",
            # MediaPipe hand tracking compiles WebAssembly.
            " ".join(["script-src 'self' 'wasm-unsafe-eval'", *(script_hashes or [])]),
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:",
            "media-src 'self' blob:",
            "font-src 'self' data:",
            # blob: the tracker's WebAssembly, unpacked from the on-device cache (web/js/asset-cache.js).
            f"connect-src 'self' blob: {ws}",
            "worker-src 'self' blob:",
            "object-src 'none'",
            "base-uri 'self'",
            "form-action 'self'",
            f"frame-ancestors {ancestors}",
            "report-uri /api/csp-report",
        ]
    )
