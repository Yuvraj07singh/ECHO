"""Check a running Echo server's security controls from the outside.

    python scripts/check_live.py https://echo-sign.onrender.com
    python scripts/check_live.py https://example.cloudfront.net --skip-rate-limit

Read-only and bounded: about 300 HTTP requests over a few connections and a few short
WebSocket connections. Run it only against deployments you operate. The rate-limit check leaves
your address limited for about a minute.

Checks: HTTPS and the HTTP-to-HTTPS redirect, security headers, API documentation switched off,
admin and contribution endpoints closed, the request-size limit, the WebSocket Origin policy and
message-size limit, and that forged client-address headers don't escape the rate limit.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import socket
import ssl
import sys
from dataclasses import dataclass
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import connect

FORGED_HEADERS = ("x-forwarded-for", "cf-connecting-ip", "true-client-ip", "x-real-ip", "forwarded")


@dataclass
class Result:
    name: str
    outcome: str  # PASS, FAIL or INFO
    detail: str


class Site:
    def __init__(self, base: str) -> None:
        parts = urlsplit(base)
        if parts.scheme != "https" or not parts.hostname:
            sys.exit("Give the site's https:// address.")
        self.host = parts.hostname
        self.port = parts.port or 443
        self.origin = f"https://{parts.netloc}"
        self.ws_base = f"wss://{parts.netloc}"
        self.conn = self._new()

    def _new(self) -> http.client.HTTPSConnection:
        return http.client.HTTPSConnection(self.host, self.port, timeout=60, context=ssl.create_default_context())

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        """One request on the shared connection (reconnecting if the server closed it)."""
        for attempt in (1, 2):
            try:
                self.conn.request(method, path, body=body, headers={"user-agent": "echo-check-live", **(headers or {})})
                resp = self.conn.getresponse()
                data = resp.read()
                return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
            except (http.client.HTTPException, OSError):
                self.conn.close()
                self.conn = self._new()
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")


def check_https(site: Site) -> list[Result]:
    out = []
    status, _, _ = site.request("GET", "/")
    out.append(Result("HTTPS with a valid certificate", "PASS" if status == 200 else "FAIL", f"GET / -> {status}"))
    plain = http.client.HTTPConnection(site.host, 80, timeout=30)
    try:
        plain.request("GET", "/", headers={"user-agent": "echo-check-live"})
        resp = plain.getresponse()
        location = resp.getheader("location") or ""
        ok = resp.status in (301, 302, 307, 308) and location.startswith("https://")
        out.append(Result("HTTP redirects to HTTPS", "PASS" if ok else "FAIL", f"{resp.status} -> {location or '-'}"))
    except OSError as exc:
        out.append(Result("HTTP redirects to HTTPS", "INFO", f"port 80 not reachable ({exc.__class__.__name__})"))
    finally:
        plain.close()
    return out


def check_headers(site: Site) -> list[Result]:
    _, headers, _ = site.request("GET", "/")
    csp = headers.get("content-security-policy", "")
    hsts = headers.get("strict-transport-security", "")
    max_age = int(hsts.split("max-age=")[1].split(";")[0]) if "max-age=" in hsts else 0
    wanted = {
        "Content-Security-Policy allows only Echo's scripts": "default-src 'self'" in csp
        and "script-src 'self'" in csp
        and "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0],
        "HSTS for at least 180 days": max_age >= 180 * 86400,
        "X-Content-Type-Options: nosniff": headers.get("x-content-type-options") == "nosniff",
        "Framing blocked": headers.get("x-frame-options") == "DENY" or "frame-ancestors 'none'" in csp,
        "Referrer-Policy set": bool(headers.get("referrer-policy")),
        "Permissions-Policy limits camera and microphone to the site": "camera=(self)"
        in headers.get("permissions-policy", ""),
    }
    return [Result(name, "PASS" if ok else "FAIL", "") for name, ok in wanted.items()]


def check_closed_endpoints(site: Site) -> list[Result]:
    out = []
    for path in ("/docs", "/redoc", "/openapi.json"):
        status, _, _ = site.request("GET", path)
        out.append(Result(f"API documentation off: {path}", "PASS" if status == 404 else "FAIL", str(status)))
    status, _, body = site.request("GET", "/api/health")
    health = json.loads(body or b"{}") if status == 200 else {}
    out.append(Result("Health endpoint answers", "PASS" if status == 200 else "FAIL", str(status)))
    for label, headers in (("no token", {}), ("wrong token", {"authorization": "Bearer not-the-token"})):
        status, _, _ = site.request("GET", "/api/review/pending", headers=headers)
        out.append(Result(f"Review queue refuses {label}", "PASS" if status in (401, 404) else "FAIL", str(status)))
    if health.get("collector_enabled") is False:
        status, _, _ = site.request("GET", "/api/collector/samples")
        out.append(Result("Contributions closed", "PASS" if status == 404 else "FAIL", str(status)))
    body = json.dumps({"text": "x" * (256 * 1024), "lang": "en"}).encode()
    status, _, _ = site.request("POST", "/api/tts", body=body, headers={"content-type": "application/json"})
    out.append(Result("Large request bodies refused", "PASS" if status == 413 else "FAIL", f"256 KB -> {status}"))
    return out


def _ws(site: Site, origin: str | None, action) -> str:
    """Open /ws/translate with *origin*; returns what happened."""
    try:
        with connect(f"{site.ws_base}/ws/translate", origin=origin, open_timeout=30, max_size=2**20) as ws:
            return action(ws)
    except InvalidHandshake as exc:
        return f"refused ({exc})"
    except ConnectionClosed as exc:
        return f"closed {exc.rcvd.code if exc.rcvd else '?'}"


def _probe(ws) -> str:
    ws.send("[]")  # well-formed JSON of the wrong shape: an accepted socket answers with an error
    reply = json.loads(ws.recv(timeout=20))
    return f"accepted ({reply.get('error') or 'reply'})"


def _oversize(ws) -> str:
    ws.send("x" * (512 * 1024))
    try:
        ws.recv(timeout=20)
    except ConnectionClosed as exc:
        return f"closed {exc.rcvd.code if exc.rcvd else '?'}"
    return "still open"


def check_websocket(site: Site) -> list[Result]:
    hostile = _ws(site, "https://evil.example", _probe)
    missing = _ws(site, None, _probe)
    own = _ws(site, site.origin, _probe)
    big = _ws(site, site.origin, _oversize)
    return [
        Result("WebSocket refuses other websites", "FAIL" if hostile.startswith("accepted") else "PASS", hostile),
        Result("WebSocket refuses a missing Origin", "FAIL" if missing.startswith("accepted") else "PASS", missing),
        Result("WebSocket accepts the site's own pages", "PASS" if own.startswith("accepted") else "FAIL", own),
        Result("WebSocket refuses oversized messages", "PASS" if big.startswith("closed") else "FAIL", big),
    ]


class _NoClose:
    """A shared response stream that one HTTPResponse can't close for the next."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def __getattr__(self, name: str):
        return getattr(self._stream, name)

    def close(self) -> None:
        pass


class _Pipe:
    def __init__(self, stream) -> None:
        self.stream = stream

    def makefile(self, *args, **kwargs):
        return self.stream


def _burst(site: Site, extra_headers: list[dict[str, str]]) -> list[int]:
    """Send GET /api/languages once per entry, pipelined on one connection; returns the statuses."""
    raw = socket.create_connection((site.host, site.port), timeout=60)
    sock = ssl.create_default_context().wrap_socket(raw, server_hostname=site.host)
    try:
        lines = []
        for headers in extra_headers:
            fields = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            lines.append(
                f"GET /api/languages HTTP/1.1\r\nHost: {site.host}\r\nUser-Agent: echo-check-live\r\n{fields}\r\n"
            )
        sock.sendall("".join(lines).encode("latin-1"))
        pipe = _Pipe(_NoClose(sock.makefile("rb")))
        statuses = []
        for _ in extra_headers:
            resp = http.client.HTTPResponse(pipe, method="GET")  # type: ignore[arg-type]
            resp.begin()
            resp.read()
            statuses.append(resp.status)
            if resp.will_close:
                break
        return statuses
    finally:
        sock.close()


def _fake_address() -> str:
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def check_rate_limit(site: Site) -> list[Result]:
    """Use up this address's allowance, then alternate forged and plain requests.

    If a forged header were trusted, the forged requests would count as new visitors and
    succeed while the plain ones are refused.
    """
    drain = _burst(site, [{}] * 150)
    if 429 not in drain:
        return [Result("Rate limit applies", "FAIL", f"no 429 in {len(drain)} rapid requests")]
    out = [Result("Rate limit applies", "PASS", f"429 after {drain.index(429) + 1} rapid requests")]
    for header in FORGED_HEADERS:
        mixed = []
        for i in range(20):
            if i % 2:
                mixed.append({})
            else:
                fake = _fake_address()
                mixed.append({header: f"for={fake}" if header == "forwarded" else fake})
        statuses = _burst(site, mixed)
        forged, plain = statuses[0::2], statuses[1::2]
        name = f"Forged {header} doesn't escape the limit"
        if all(code in (400, 403) for code in forged):
            out.append(Result(name, "PASS", f"the edge refuses requests that set it ({forged[0]})"))
        elif forged.count(200) >= len(forged) - 1 and plain.count(429) >= 2:
            out.append(
                Result(name, "FAIL", f"forged: {forged.count(200)} succeeded; plain: {plain.count(429)} limited")
            )
        else:
            detail = f"forged {forged.count(200)}/{len(forged)} ok, plain {plain.count(200)}/{len(plain)} ok"
            out.append(Result(name, "PASS", detail))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="the deployment's https:// address")
    ap.add_argument("--skip-rate-limit", action="store_true", help="skip the forged-address rate-limit check")
    args = ap.parse_args()
    site = Site(args.url.rstrip("/"))
    results: list[Result] = []
    for check in (check_https, check_headers, check_closed_endpoints, check_websocket):
        results += check(site)
    if not args.skip_rate_limit:
        results += check_rate_limit(site)
    width = max(len(r.name) for r in results)
    for r in results:
        print(f"{r.outcome:5} {r.name:{width}}  {r.detail}")
    failed = [r for r in results if r.outcome == "FAIL"]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed for {site.origin}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
