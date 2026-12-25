#!/usr/bin/env python
"""Load Echo's in-browser tracker in Chrome (fake camera) and time it.

Starts Chrome headless with Chrome's built-in test camera, opens the running
Echo server's /talk page, loads the tracker and measures how long tracking one
frame takes.  Catches JavaScript errors in the tracker before a person sees
them.

    python scripts/browser_tracker_check.py            (Echo must be running)
    python scripts/browser_tracker_check.py --pages    (also check /contribute and /signs)
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333

JS = r"""
(async () => {
  const errors = [];
  window.addEventListener('error', (e) => errors.push(String(e.message)));
  const t0 = performance.now();
  const t = await window.Echo.loadTracker();
  const loadMs = performance.now() - t0;
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true;
  v.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  await v.play();
  await new Promise((r) => setTimeout(r, 800));
  const times = [];
  let last = null;
  for (let i = 0; i < 90; i += 1) {
    await new Promise((r) => requestAnimationFrame(r));
    const a = performance.now();
    last = t.detect(v);
    times.push(performance.now() - a);
  }
  times.sort((a, b) => a - b);
  return JSON.stringify({
    delegate: t.delegate, handTracker: t.handTracker, loadMs: Math.round(loadMs),
    medianMs: +times[45].toFixed(1), p90Ms: +times[81].toFixed(1),
    vectorLength: last.vector.length, finite: last.vector.every(Number.isFinite), errors,
  });
})()
"""


PAGE_JS = r"""
(async () => {
  await new Promise((r) => setTimeout(r, 2500));
  const lit = (id) => {
    const c = document.getElementById(id);
    if (!c) return null;
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i]) n += 1;
    return n;
  };
  const text = (id) => (document.getElementById(id) || {}).textContent || null;
  return JSON.stringify({
    errors: window.__errs,
    copySign: text('copy-sign'), copySub: text('copy-sub'),
    label: (document.getElementById('sign-label-input') || {}).value,
    playerSign: text('player-sign'),
    copyPixels: lit('copy-canvas'), playerPixels: lit('player-canvas'),
  });
})()
"""

CATCH_ERRORS = (
    "window.__errs = []; window.addEventListener('error', (e) => window.__errs.push("
    "String(e.message) + ' @ ' + String(e.error && e.error.stack || e.filename + ':' + e.lineno)));"
)


async def check_pages(call) -> int:
    await call("Page.addScriptToEvaluateOnNewDocument", {"source": CATCH_ERRORS})
    bad = 0
    for path in ("/contribute", "/signs"):
        await call("Page.navigate", {"url": f"http://localhost:8000{path}"})
        await asyncio.sleep(2)
        r = await call("Runtime.evaluate", {"expression": PAGE_JS, "awaitPromise": True, "returnByValue": True})
        value = json.loads(r.get("result", {}).get("result", {}).get("value") or "{}")
        print(path, json.dumps(value))
        bad += bool(value.get("errors"))
    return 1 if bad else 0


async def run() -> int:
    import websockets

    tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json").read())
    page = next(t for t in tabs if t.get("type") == "page")
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**24) as ws:
        n = 0

        async def call(method, params=None):
            nonlocal n
            n += 1
            await ws.send(json.dumps({"id": n, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == n:
                    return msg

        await call("Page.enable")
        if "--pages" in sys.argv and await check_pages(call):
            return 1
        await call("Page.navigate", {"url": "http://localhost:8000/talk"})
        await asyncio.sleep(4)
        r = await call(
            "Runtime.evaluate", {"expression": JS, "awaitPromise": True, "returnByValue": True, "timeout": 120000}
        )
        res = r.get("result", {})
        if "exceptionDetails" in res:
            print("JS error:", json.dumps(res["exceptionDetails"], indent=1)[:1500])
            return 1
        print(res.get("result", {}).get("value"))
    return 0


def main() -> int:
    profile = tempfile.mkdtemp(prefix="echo-chrome-")
    args = [
        CHROME,
        "--headless=new",
        f"--remote-debugging-port={PORT}",
        f"--user-data-dir={profile}",
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        "--enable-unsafe-swiftshader",
        "--no-first-run",
        "--no-default-browser-check",
        "about:blank",
    ]
    if "--gpu" in sys.argv:
        args.insert(2, "--enable-gpu")
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=1)
                break
            except Exception:
                time.sleep(0.2)
        return asyncio.run(run())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if os.name == "nt":
            subprocess.call(
                ["cmd", "/c", "rmdir", "/s", "/q", profile], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )


if __name__ == "__main__":
    sys.exit(main())
