#!/usr/bin/env python
"""Build Echo as a static website that needs no server: ``deploy/static/``.

Recognition runs in the visitor's browser (``web/js/engine/``, ONNX Runtime Web), so the site can
be hosted for free on any static host, such as a Hugging Face static Space or GitHub Pages.
The pages are the server's own: the real app is started in-process and every page and API answer
the site needs is saved as a file.  ``web/js/static-mode.js`` then answers the pages' requests:

    /ws/translate            -> the recognition engine in a Web Worker
    /api/health, /api/config -> static/api/*.json (saved from the real endpoints)
    /api/dictionary/demo     -> static/api/demos/<lang>/<n>.bin (float16 frames)

Only what the public server already serves goes in: pages, scripts, installed models and the
dictionary demos.  Nothing from ``data/`` is copied.

    python scripts/build_static.py            # build deploy/static/
    python scripts/build_static.py --check    # build, then list what's inside

Downloads are kept small, since visitors wait for them: the models get 8-bit weights
(``scripts/quantize_model.py``; ``--full-precision`` keeps float32) and the big files get a
gzip-compressed copy next to them (name + ``.gz``), which ``web/js/asset-cache.js`` fetches and
unpacks.  The uncompressed files stay too, for browsers that can't unpack.

Publishing (Hugging Face static Space, free; needs `hf auth login` with write access):
    python scripts/build_static.py --publish <user>/<space>
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "deploy" / "static"
MARKER = ".echo-static-build"
SOURCE_URL = "https://github.com/Yuvraj07singh/ECHO"
SERVER_URL = "https://echo-sign.onrender.com"

# Pages a static site can offer (contributions and review need a server).
PAGES = {
    "/": "index.html",
    "/talk": "talk.html",
    "/translator": "translator.html",
    "/signs": "signs.html",
    "/about": "about.html",
    "/status": "status.html",
}
REDIRECTS = {"dashboard.html": "/status"}
# Raw page templates stay out of /static (the rendered pages are at the site root).
TEMPLATE_PAGES = {
    "index.html",
    "talk.html",
    "translator.html",
    "signs.html",
    "about.html",
    "status.html",
    "teach.html",
    "review.html",
}
LANGS = ("asl", "isl")
# Big files that get a .gz copy (when it saves at least GZ_MIN_SAVING).  The host serves files as
# they are, uncompressed: the runtimes (.wasm) shrink to about a quarter.
GZ_SUFFIXES = {".wasm", ".task", ".onnx"}
GZ_MIN_SAVING = 0.05

SPACE_README = """---
title: Echo
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
pinned: true
license: mit
short_description: Sign language to speech, in the browser (ASL and ISL)
---

# Echo

Real-time sign language translation (ASL and ISL) that runs entirely in the browser:
hand tracking (MediaPipe) and sign recognition (ONNX Runtime Web) happen on the visitor's
device, so video never leaves it.

Source code: {source}

This Space is a build of the project (`scripts/build_static.py`); it needs no server.
"""


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def gzip_copies(folder: Path) -> tuple[int, int]:
    """name.gz next to every big file it shrinks.  → (files, bytes saved)."""
    count = saved = 0
    for f in sorted(folder.rglob("*")):
        if not f.is_file() or f.suffix not in GZ_SUFFIXES:
            continue
        raw = f.read_bytes()
        packed = gzip.compress(raw, compresslevel=9, mtime=0)  # mtime 0: the same bytes every build
        if len(packed) <= (1 - GZ_MIN_SAVING) * len(raw):
            f.with_name(f.name + ".gz").write_bytes(packed)
            count += 1
            saved += len(raw) - len(packed)
    return count, saved


def clean_out() -> None:
    """Empty deploy/static, but only if it is a folder this script made (or an empty one)."""
    if OUT.exists():
        if any(OUT.iterdir()) and not (OUT / MARKER).exists() and not (OUT / ".git").exists():
            sys.exit(f"{OUT} exists and was not made by this script; not touching it.")
        for old in OUT.iterdir():
            if old.name in (".git", ".cache"):
                continue
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / MARKER).write_text("Made by scripts/build_static.py; emptied on every build.\n", encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def npz_to_arrays(npz: Path, out_base: Path, meta: dict | None) -> None:
    """A weights .npz -> <base>.json (names, offsets, labels, meta) + <base>.bin (float32)."""
    z = np.load(npz, allow_pickle=False)
    arrays: dict[str, dict] = {}
    labels: list[str] = []
    blob = bytearray()
    for name in z.files:
        a = z[name]
        if a.dtype.kind in "US":
            labels = [str(x) for x in a.tolist()]
            continue
        data = np.ascontiguousarray(a, dtype="<f4").tobytes()
        arrays[name] = {"offset": len(blob), "size": int(a.size), "shape": list(a.shape)}
        blob += data
    write_json(out_base.with_suffix(".json"), {"arrays": arrays, "labels": labels, "meta": meta or {}})
    out_base.with_suffix(".bin").write_bytes(bytes(blob))


def asset_version() -> str:
    m = re.search(r"/static/js/core\.js\?v=([\w.]+)", (ROOT / "web" / "talk.html").read_text(encoding="utf-8"))
    return m.group(1) if m else "1"


def csp(script_hashes: list[str]) -> str:
    """The server's policy, for a host that can't send headers (frame-ancestors can't be set here)."""
    return "; ".join(
        [
            "default-src 'self'",
            " ".join(["script-src 'self' 'wasm-unsafe-eval'", *script_hashes]),
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:",
            "media-src 'self' blob:",
            "font-src 'self' data:",
            # Large files on a Hugging Face Space are redirected to its file storage (*.hf.co).
            # blob: the tracker's WebAssembly, unpacked from Echo's on-device cache (asset-cache.js).
            "connect-src 'self' blob: https://*.hf.co https://*.huggingface.co https://api.mymemory.translated.net",
            "worker-src 'self' blob:",
            "object-src 'none'",
            "base-uri 'self'",
            "form-action 'self'",
        ]
    )


def static_page(html: str, version: str) -> str:
    """A page as the server renders it -> the same page for a static host."""
    from echo.api.protection import _INLINE_SCRIPT

    hashes = sorted(
        {
            "'sha256-" + base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode() + "'"
            for body in _INLINE_SCRIPT.findall(html)
        }
    )
    head = (
        f'\n  <meta http-equiv="Content-Security-Policy" content="{csp(hashes)}" />'
        f'\n  <script src="/static/js/static-mode.js?v={version}"></script>'
    )
    html, n = re.subn(r"(<meta charset=\"[^\"]*\"\s*/?>)", lambda m: m.group(1) + head, html, count=1)
    if not n:
        raise SystemExit("a page has no <meta charset>: can't add static mode to it")
    # The community dataset download needs the server.
    html = html.replace('href="/api/community/dataset', f'href="{SERVER_URL}/api/community/dataset')
    return html


def redirect_page(to: str) -> str:
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" />'
        f'<meta http-equiv="refresh" content="0; url={to}" /><title>Echo</title></head>'
        f'<body><a href="{to}">Continue to Echo</a></body></html>\n'
    )


def build(full_precision: bool = False) -> Path:
    os.environ.setdefault("ECHO_LOG_LEVEL", "WARNING")
    from fastapi.testclient import TestClient
    from quantize_model import quantize_for_browser

    from echo.api.app import create_app
    from echo.pipeline.personal import model_key
    from echo.translation.translator import _LANGUAGE_NAMES, _OFFLINE_PHRASES, MultilingualTranslator

    clean_out()
    version = asset_version()
    static = OUT / "static"
    api_dir = static / "api"

    # 1. The web folder (scripts, styles, fonts, vendor files, the engine) under /static.
    def ignore(folder: str, names: list[str]) -> set[str]:
        skip = {n for n in names if n in ("__pycache__",) or n.endswith(".pyc")}
        if Path(folder).resolve() == (ROOT / "web").resolve():
            skip |= {n for n in names if n in TEMPLATE_PAGES}
        return skip

    shutil.copytree(ROOT / "web", static, ignore=ignore)
    for name in ("manifest.webmanifest", "sw.js"):
        shutil.copy2(ROOT / "web" / name, OUT / name)

    # 2. The models, named by content so browsers can keep them for good.
    models_dir = ROOT / "models"
    model_out = static / "models"
    model_out.mkdir(parents=True)

    shrink_dir = Path(tempfile.mkdtemp(prefix="echo-int8-"))

    def model_file(name: str) -> str:
        src = models_dir / name
        if src.suffix == ".onnx" and not full_precision:
            small = shrink_dir / name
            info = quantize_for_browser(src, small)
            print(f"  {name}: {info['bytes_in'] / 1e6:.1f} MB -> {info['bytes_out'] / 1e6:.1f} MB (8-bit weights)")
            src = small
        dst = f"{src.stem}.{file_hash(src)}{src.suffix}"
        shutil.copy2(src, model_out / dst)
        return f"../models/{dst}"  # relative to static/engine/manifest.json

    engine = static / "engine"
    engine.mkdir(parents=True)
    manifest: dict[str, Any] = {"version": version, "languages": {}}
    if (models_dir / "handshape.npz").exists():
        meta = json.loads((models_dir / "handshape.json").read_text(encoding="utf-8"))
        npz_to_arrays(models_dir / "handshape.npz", engine / "handshape", meta)
        manifest["handshape"] = "handshape"

    # Like the public server, the build sees no data/: recordings, custom signs and training logs stay
    # private.  Every data folder points at an empty temporary one; only models/ is real.
    empty = Path(tempfile.mkdtemp(prefix="echo-static-"))
    paths = {
        key: str(empty / key)
        for key in (
            "data_dir",
            "raw_data_dir",
            "processed_data_dir",
            "custom_data_dir",
            "checkpoint_dir",
            "log_dir",
            "community_pending_dir",
        )
    }
    paths["model_dir"] = str(models_dir)
    with TestClient(
        create_app(
            ROOT / "config.yaml",
            overrides={
                "api": {
                    "enable_collector": False,
                    "max_server_tracking": 0,
                    "enable_simulation": False,
                    "review_required": False,
                },
                "paths": paths,
            },
        )
    ) as client:
        pipeline = client.app.state.pipeline
        if pipeline is None:
            sys.exit("the recognition pipeline did not start; see the log above")

        if (models_dir / "word_prior.json").exists():
            manifest["word_prior"] = model_file("word_prior.json")
        for lang in LANGS:
            entry: dict[str, Any] = {}
            seq = pipeline._sequence_models.get(lang)
            if seq is not None:
                entry["signs"] = {
                    "onnx": model_file(f"{lang}_signs.onnx"),
                    "meta": model_file(f"{lang}_signs.json"),
                    "key": model_key(seq),
                }
            if pipeline._spelling_models.get(lang) is not None:
                entry["spelling"] = {
                    "onnx": model_file(f"{lang}_spelling.onnx"),
                    "meta": model_file(f"{lang}_spelling.json"),
                }
                if (models_dir / f"{lang}_spelling_lm.json").exists():
                    entry["spelling"]["lm"] = model_file(f"{lang}_spelling_lm.json")
            if pipeline._letters_models.get(lang) is not None:
                meta = json.loads((models_dir / f"{lang}_letters.json").read_text(encoding="utf-8"))
                npz_to_arrays(models_dir / f"{lang}_letters.npz", engine / f"{lang}_letters", meta)
                entry["letters"] = f"{lang}_letters"
            if pipeline._continuous_models.get(lang) is not None:
                entry["continuous"] = {
                    "onnx": model_file(f"{lang}_continuous.onnx"),
                    "meta": model_file(f"{lang}_continuous.json"),
                }
            manifest["languages"][lang] = entry

        # 3. Translation: the offline phrases, and MyMemory's code for every language.
        translator = MultilingualTranslator()
        codes = {lang: code for lang in _LANGUAGE_NAMES if (code := translator._mymemory_code(lang))}
        write_json(engine / "translate.json", {"offline": _OFFLINE_PHRASES, "mymemory_codes": codes})
        manifest["translate"] = "translate.json"
        write_json(engine / "manifest.json", manifest)

        # 4. API answers, saved from the real endpoints.
        def get(path: str) -> Any:
            res = client.get(path)
            if res.status_code not in (200, 503):
                sys.exit(f"{path}: HTTP {res.status_code}")
            return res.json()

        health = get("/api/health")
        health.update(
            uptime_seconds=0, collector_enabled=False, review_required=False, simulation_enabled=False, static=True
        )
        write_json(api_dir / "health.json", health)
        ready = get("/api/ready")
        ready.update(status="ready", at_capacity=False)
        ready["checks"].update(landmark_extractor="browser", active_sessions=0, max_sessions=0)
        write_json(api_dir / "ready.json", ready)
        config = get("/api/config")
        config["server_tracking"] = False
        write_json(api_dir / "config.json", config)
        write_json(api_dir / "languages.json", get("/api/languages"))
        stats = get("/api/stats")
        stats.update(
            total_predictions=0,
            total_connections=0,
            active_connections=0,
            max_sessions=0,
            server_tracking_sessions=0,
            max_server_tracking=0,
            rejected_connections=0,
            uptime_seconds=0,
            fps=0.0,
            avg_latency_ms=0.0,
            device="Your device (runs in the browser)",
            static=True,
        )
        write_json(api_dir / "stats.json", stats)
        write_json(api_dir / "community-stats.json", get("/api/community/stats"))

        demo_count = 0
        for lang in LANGS:
            write_json(api_dir / f"signs-{lang}.json", get(f"/api/signs?lang={lang}"))
            dictionary = get(f"/api/dictionary?lang={lang}")
            write_json(api_dir / f"dictionary-{lang}.json", dictionary)
            index: dict[str, list[int]] = {}
            demo_dir = api_dir / "demos" / lang
            demo_dir.mkdir(parents=True)
            for entry in dictionary.get("signs", []):
                if not entry.get("demo"):
                    continue
                pts = pipeline.sign_demo(lang, entry["sign"])
                if pts is None:
                    continue
                pts = np.asarray(pts, dtype=np.float32)
                n = len(index)
                (demo_dir / f"{n}.bin").write_bytes(np.ascontiguousarray(pts, dtype="<f2").tobytes())
                index[entry["sign"]] = [n, int(pts.shape[0])]
            write_json(demo_dir / "index.json", index)
            demo_count += len(index)

        # 5. The pages, exactly as the server renders them, plus static mode.
        for route, name in PAGES.items():
            res = client.get(route)
            if res.status_code != 200:
                sys.exit(f"{route}: HTTP {res.status_code}")
            (OUT / name).write_text(static_page(res.text, version), encoding="utf-8")
    shutil.rmtree(empty, ignore_errors=True)
    shutil.rmtree(shrink_dir, ignore_errors=True)
    packed, saved = gzip_copies(static)
    print(f"  {packed} compressed copies (.gz), {saved / 1e6:.1f} MB less to download")
    for name, to in REDIRECTS.items():
        (OUT / name).write_text(redirect_page(to), encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", OUT / "LICENSE")
    (OUT / "README.md").write_text(SPACE_README.format(source=SOURCE_URL), encoding="utf-8")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and ".git" not in f.parts)
    files = sum(1 for f in OUT.rglob("*") if f.is_file() and ".git" not in f.parts)
    print(f"Built {OUT.relative_to(ROOT)}: {files} files, {size / 1e6:.1f} MB ({demo_count} sign demos)")
    return OUT


def publish(out: Path, space: str) -> None:
    """Upload the build to a Hugging Face static Space (created if needed; free for everyone)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=str(out),
        ignore_patterns=[MARKER, ".git/*", ".cache/*"],
        delete_patterns=["*"],  # files a new build no longer has (old model versions) are removed
        commit_message="Update Echo",
    )
    user, name = space.split("/", 1)
    print(f"Published: https://{user.lower()}-{name.lower().replace('_', '-')}.static.hf.space")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="list the biggest files after building")
    parser.add_argument("--publish", metavar="USER/SPACE", help="upload the build to this Hugging Face Space")
    parser.add_argument("--full-precision", action="store_true", help="float32 models (no 8-bit weights)")
    args = parser.parse_args()
    out = build(full_precision=args.full_precision)
    if args.check:
        files = sorted((f for f in out.rglob("*") if f.is_file()), key=lambda f: f.stat().st_size, reverse=True)
        for f in files[:25]:
            print(f"{f.stat().st_size / 1e6:8.2f} MB  {f.relative_to(out)}")
    if args.publish:
        publish(out, args.publish)


if __name__ == "__main__":
    main()
