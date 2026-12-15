#!/usr/bin/env python
"""Assemble the public Hugging Face Space for Echo in ``deploy/hf-space/``.

Only what the public server needs goes in: the ``echo`` package, the web
pages, the installed models (ONNX + their .json/.npz), the server launcher and
a slim Dockerfile. Nothing from ``data/`` (recordings, custom signs, training
sets, checkpoints) is copied, so no personal or dataset files can leak.

    python scripts/build_space.py            # build deploy/hf-space/
    python scripts/build_space.py --check    # build, then list what's inside

Deploying (only after the owner says go):
    hf upload <user>/echo deploy/hf-space . --repo-type space
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "hf-space"

# Runtime only: no torch, no training libraries, no MediaPipe/OpenCV (the browser tracks hands;
# server-side tracking and contributions are switched off on the public server).
REQUIREMENTS = """\
# Echo public server (Hugging Face Space). Pinned to the versions the test suite passes with.
fastapi==0.165.0
uvicorn[standard]==0.55.0
websockets==17.4
jinja2==3.1.6
python-multipart==0.0.34
aiofiles==25.1.0
pyyaml==6.0.4
numpy==2.5.5
onnxruntime==1.32.0
deep-translator==1.11.4
gtts==2.5.4
"""

DOCKERFILE = """\
# Echo on Hugging Face Spaces (Docker SDK, free CPU: 2 vCPU, 16 GB RAM)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Spaces run the container as uid 1000
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY --chown=user . .
RUN mkdir -p /app/data /app/logs && chown -R user:user /app/data /app/logs
USER user

# Public-server settings. Contributions, server-side camera tracking, session recording and
# AI sentence rewriting are off; every camera frame stays in the visitor's browser.
ENV ECHO_PUBLIC=1 \\
    ECHO_CONFIG=/app/config.yaml \\
    ECHO_DATA_DIR=/app/data \\
    ECHO_ENABLE_COLLECTOR=false \\
    ECHO_REVIEW_REQUIRED=true \\
    ECHO_ENABLE_SIMULATION=false \\
    ECHO_MAX_SERVER_TRACKING=0 \\
    ECHO_MAX_SESSIONS=6 \\
    ECHO_RECORD_SESSIONS=0 \\
    ECHO_AI_SENTENCES=0 \\
    ECHO_LOG_LEVEL=warning \\
    ECHO_FRAME_ANCESTORS=https://huggingface.co \\
    ECHO_SOURCE_URL=https://github.com/Yuvraj07singh/echo \\
    FORWARDED_ALLOW_IPS=*

EXPOSE 7860
CMD ["python", "scripts/run_server.py", "--host", "0.0.0.0", "--port", "7860", "--no-reload"]
"""

CARD = """\
---
title: Echo — Sign Language to Speech
emoji: 🤟
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Experimental ASL and ISL to speech, in the browser
---

# Echo

Echo turns **American and Indian Sign Language** into speech and text, and speech into captions,
right in the browser. Hand tracking runs on your device; only hand positions reach the server.

**Experimental student project.** It makes mistakes and is not a substitute for a qualified
interpreter. See the **About** page inside the app for honest accuracy numbers, privacy details and
dataset credits.

Some models learned from datasets licensed for **non-commercial use only** (ASL Citizen, WLASL);
Echo is free and non-commercial. Code: MIT.

*The Space sleeps when nobody uses it; the first visit can take about a minute to wake up.*
"""

MODEL_SUFFIXES = {".onnx", ".json", ".npz"}


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)  # only ever our own build folder
    OUT.mkdir(parents=True)
    copy_tree(ROOT / "echo", OUT / "echo")
    copy_tree(ROOT / "web", OUT / "web")
    (OUT / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "run_server.py", OUT / "scripts" / "run_server.py")
    shutil.copy2(ROOT / "config.yaml", OUT / "config.yaml")
    shutil.copy2(ROOT / "LICENSE", OUT / "LICENSE")
    (OUT / "models").mkdir()
    for f in sorted((ROOT / "models").iterdir()):
        if f.is_file() and f.suffix in MODEL_SUFFIXES:
            shutil.copy2(f, OUT / "models" / f.name)
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (OUT / "README.md").write_text(CARD, encoding="utf-8")
    (OUT / ".dockerignore").write_text("**/__pycache__\n**/*.pyc\n", encoding="utf-8")
    return OUT


def check(out: Path) -> int:
    files = [p for p in out.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB in {out}")
    bad = [p for p in files if p.relative_to(out).parts[0] in {"data", "logs"}  # echo/data is code, fine
           or any(part in {"checkpoints", "custom", "community"} for part in p.relative_to(out).parts[:-1])
           or p.suffix in {".pt", ".pth", ".pkl", ".env", ".key"} or p.name in {"kaggle.json", "token"}]
    for p in bad:
        print("  NOT ALLOWED:", p.relative_to(out))
    nc = [p.name for p in (out / "models").glob("*.json")
          if json.loads(p.read_text(encoding="utf-8")).get("non_commercial")]
    print("non-commercial models (credited on /about):", ", ".join(nc) or "none")
    for p in sorted(out.iterdir()):
        print(" ", p.name + ("/" if p.is_dir() else ""))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = build()
    print(f"built {out}")
    return check(out) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
