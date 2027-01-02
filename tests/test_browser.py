"""Every page loads in a real browser without script errors, and fits a phone screen.

Starts the server on a free port and drives headless Chrome over the DevTools protocol. Skipped
when Chrome isn't installed (set ECHO_CHROME to its path if it isn't found automatically).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

PAGES = ["/", "/about", "/talk", "/translator", "/signs", "/status"]
VIEWPORTS = {"phone": (360, 780, True), "laptop": (1366, 768, False)}


def _chrome() -> str | None:
    candidates = [
        os.environ.get("ECHO_CHROME"),
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


CHROME = _chrome()
# Locally a missing browser skips these tests; in CI it is an error, so they can't silently not run.
pytestmark = pytest.mark.skipif(CHROME is None and not os.environ.get("CI"), reason="needs Google Chrome or Chromium")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _DevTools:
    """A minimal DevTools-protocol client for one page."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.next_id = 0
        self.events: list[dict] = []

    def call(self, method: str, **params) -> dict:
        self.next_id += 1
        my_id = self.next_id
        self.ws.send(json.dumps({"id": my_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=60))
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def wait_for(self, method: str, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if any(e.get("method") == method for e in self.events):
                return True
            try:
                self.events.append(json.loads(self.ws.recv(timeout=0.2)))
            except TimeoutError:
                continue
        return False

    def drain(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                self.events.append(json.loads(self.ws.recv(timeout=0.2)))
            except TimeoutError:
                continue


@pytest.fixture(scope="module")
def server():
    import uvicorn

    from echo.api.app import create_app

    port = _free_port()
    config = uvicorn.Config(create_app("config.yaml"), host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 120
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.1)
    assert srv.started, "server did not start"
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    assert CHROME, "CI needs Google Chrome or Chromium for the browser tests"
    profile = tempfile.mkdtemp(prefix="echo-chrome-")
    args = [
        CHROME,
        "--headless=new",
        "--remote-debugging-port=0",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "about:blank",
    ]
    if os.environ.get("CI"):
        args.insert(1, "--no-sandbox")  # CI runners don't allow Chrome's user-namespace sandbox
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = Path(profile) / "DevToolsActivePort"
        deadline = time.monotonic() + 90  # slow to start while the laptop trains
        while not port_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        port = int(port_file.read_text().splitlines()[0])
        targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=10))
        page = next(t for t in targets if t["type"] == "page")
        from websockets.sync.client import connect

        with connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=30) as ws:
            tools = _DevTools(ws)
            for domain in ("Page", "Runtime", "Log"):
                tools.call(f"{domain}.enable")
            yield tools
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def _problems(events: list[dict]) -> list[str]:
    found = []
    for event in events:
        method, params = event.get("method"), event.get("params", {})
        if method == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            found.append("exception: " + details.get("exception", {}).get("description", details.get("text", "")))
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            found.append(
                "console.error: " + " ".join(str(a.get("value", a.get("description", ""))) for a in params["args"])
            )
        elif method == "Log.entryAdded" and params["entry"]["level"] == "error":
            found.append(f"log: {params['entry']['text']} {params['entry'].get('url', '')}")
    return found


@pytest.mark.parametrize("viewport", list(VIEWPORTS))
@pytest.mark.parametrize("path", PAGES)
def test_page_loads_cleanly(server, browser, path, viewport):
    width, height, mobile = VIEWPORTS[viewport]
    browser.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=mobile)
    browser.events.clear()
    browser.call("Page.navigate", url=server + path)
    assert browser.wait_for("Page.loadEventFired", timeout=30), f"{path} did not finish loading"
    browser.drain(1.5)  # scripts that run after load (health check, vocabulary, scrollspy)
    assert _problems(browser.events) == [], f"{path} at {viewport} size"
    overflow = browser.call(
        "Runtime.evaluate",
        expression="document.documentElement.scrollWidth - window.innerWidth",
        returnByValue=True,
    )["result"]["value"]
    assert overflow <= 1, f"{path} is {overflow}px wider than a {width}px screen"


def _value(browser, expression):
    return browser.call("Runtime.evaluate", expression=expression, returnByValue=True)["result"].get("value")


# Pixels between the last thing on the page and the navigation bar.
_ROOM_AT_END = """(() => {
  const inFlow = [...document.querySelector('main').children].filter(
    (e) => e.offsetHeight && !['fixed', 'absolute'].includes(getComputedStyle(e).position));
  const end = Math.max(...inFlow.map((e) => e.getBoundingClientRect().bottom));
  return Math.round(document.querySelector('.tabbar').getBoundingClientRect().top - end);
})()"""


@pytest.mark.parametrize("path", ["/talk", "/translator", "/signs", "/status"])
def test_phone_page_scrolls_and_its_end_clears_the_navigation_bar(server, browser, path):
    """A page locked to the screen's height hides its end for good when the browser's bars cover it."""
    browser.call("Emulation.setDeviceMetricsOverride", width=393, height=640, deviceScaleFactor=1, mobile=True)
    browser.events.clear()
    browser.call("Page.navigate", url=server + path)
    assert browser.wait_for("Page.loadEventFired", timeout=30)
    browser.drain(1.5)
    assert _value(browser, "document.documentElement.scrollHeight - innerHeight") > 20, "the page must scroll"
    assert _value(browser, "getComputedStyle(document.body).overflowY") != "hidden"
    free = None
    for _ in range(12):  # lists that load late make the page longer
        _value(browser, "scrollTo({top: 1e6, behavior: 'instant'})")
        browser.drain(0.5)
        last, free = free, _value(browser, _ROOM_AT_END)
        if last == free and free >= 0:
            break
    assert free >= 0, f"the end of {path} is {-free:.0f}px under the navigation bar"


def _until(browser, expression, seconds=20.0):
    """Wait for something to become true on the page (a busy machine can take a while)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if _value(browser, expression) is True:
            return
        browser.drain(0.2)
    raise AssertionError(f"still not true after {seconds:.0f}s: {expression}")


def test_phone_menu_left_open_does_not_freeze_the_page(server, browser):
    browser.call("Emulation.setDeviceMetricsOverride", width=393, height=640, deviceScaleFactor=1, mobile=True)
    browser.call("Page.navigate", url=server + "/signs")
    button = "document.querySelector('[data-sheet-open=more-sheet]')"
    _until(browser, f"location.pathname === '/signs' && document.readyState === 'complete' && !!{button}")
    _value(browser, f"{button}.click()")
    _until(browser, "document.body.classList.contains('sheet-open')")
    _value(browser, "document.querySelector('.more-sheet a[href=\"/about\"]').click()")
    _until(browser, "location.pathname === '/about' && document.readyState === 'complete'")
    _value(browser, "history.back()")
    _until(browser, "location.pathname === '/signs' && document.readyState === 'complete'")
    _until(browser, "!document.body.classList.contains('sheet-open')")
    # A phone short of memory loads the page again instead: that must not open a sign nobody picked.
    _until(browser, "!!document.querySelector('.sign-chip[aria-pressed=true]')")
    _value(browser, "location.reload()")
    browser.drain(0.5)
    _until(browser, "document.readyState === 'complete' && !!document.querySelector('.sign-chip[aria-pressed=true]')")
    assert _value(browser, "document.body.classList.contains('sheet-open')") is False
