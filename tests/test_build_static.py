"""The static build's helpers: pages get static mode and a matching CSP; weights round-trip."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def build_static():
    spec = importlib.util.spec_from_file_location("build_static", ROOT / "scripts" / "build_static.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pages_load_static_mode_first_with_a_csp_for_their_inline_scripts(build_static):
    inline = "console.log('hi')"
    html = (
        '<html><head><meta charset="UTF-8" /><title>x</title>'
        f'<script src="/static/js/core.js?v=1"></script></head><body><script>{inline}</script>'
        '<a href="/api/community/dataset?lang=isl">data</a></body></html>'
    )
    out = build_static.static_page(html, "9.9")
    head = out[: out.index("</head>")]
    assert head.index("/static/js/static-mode.js?v=9.9") < head.index("/static/js/core.js")
    digest = base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
    assert f"'sha256-{digest}'" in head
    assert "https://api.mymemory.translated.net" in head and "https://*.hf.co" in head
    assert "'wasm-unsafe-eval'" in head
    # Downloads that need the server point at it.
    assert f'href="{build_static.SERVER_URL}/api/community/dataset?lang=isl"' in out


def test_a_page_without_a_charset_is_refused(build_static):
    with pytest.raises(SystemExit):
        build_static.static_page("<html><head></head></html>", "1")


def test_weights_npz_becomes_json_and_float32_bin(build_static, tmp_path):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([0.5, -1.5, 2.0], dtype=np.float32)
    np.savez(tmp_path / "m.npz", W0=w, b0=b, labels=np.array(["a", "b", "c"]))
    build_static.npz_to_arrays(tmp_path / "m.npz", tmp_path / "out" / "m", {"note": 1})
    meta = json.loads((tmp_path / "out" / "m.json").read_text(encoding="utf-8"))
    blob = (tmp_path / "out" / "m.bin").read_bytes()
    assert meta["labels"] == ["a", "b", "c"] and meta["meta"] == {"note": 1}
    for name, want in (("W0", w), ("b0", b)):
        a = meta["arrays"][name]
        got = np.frombuffer(blob, dtype="<f4", count=a["size"], offset=a["offset"]).reshape(a["shape"])
        np.testing.assert_array_equal(got, want)


def test_the_engine_ships_every_file_the_worker_imports():
    worker = (ROOT / "web" / "js" / "engine" / "engine-worker.js").read_text(encoding="utf-8")
    for name in ("features.js", "handshape.js", "gesture.js", "language.js", "readers.js", "personal.js", "session.js"):
        assert f"withV('{name}')" in worker
        assert (ROOT / "web" / "js" / "engine" / name).exists()
    for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs", "NOTICE.txt"):
        assert (ROOT / "web" / "vendor" / "ort" / name).exists()
