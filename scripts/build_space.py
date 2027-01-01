#!/usr/bin/env python
"""Assemble Echo's public server: ``deploy/render/`` (default) or ``deploy/hf-space/``.

Only what the public server needs goes in: the ``echo`` package, the web
pages, the installed models (ONNX + their .json/.npz), the server launcher and
a slim Dockerfile. Nothing from ``data/`` (recordings, custom signs, training
sets, checkpoints) is copied, so no personal or dataset files can leak.

    python scripts/build_space.py                 # build deploy/render/ (Render free web service)
    python scripts/build_space.py --target hf     # build deploy/hf-space/ (needs Hugging Face PRO)
    python scripts/build_space.py --check         # build, then list what's inside

Deploying (only after the owner says go):
    Render: deploy/render/ is a git checkout of the repo's ``deploy`` branch (kept across builds);
            commit and push there, and Render rebuilds (render.yaml).
    Hugging Face: hf upload <user>/echo deploy/hf-space . --repo-type space
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://github.com/Yuvraj07singh/ECHO"

# Runtime only: no torch, no training libraries, no MediaPipe/OpenCV (the browser tracks hands;
# server-side tracking and contributions are switched off on the public server). The versions
# come from requirements.txt, the one place Echo's pins live.
SERVER_PACKAGES = (
    "fastapi",
    "uvicorn",
    "websockets",
    "jinja2",
    "python-multipart",
    "aiofiles",
    "pyyaml",
    "numpy",
    "onnxruntime",
    "deep-translator",
    "gtts",
)


def server_requirements() -> str:
    """The public server's packages, pinned exactly as in requirements.txt."""
    pins: dict[str, str] = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            pins[re.split(r"[\[=<>~!]", line, maxsplit=1)[0].strip().lower()] = line
    missing = [name for name in SERVER_PACKAGES if name not in pins]
    if missing:
        sys.exit(f"requirements.txt has no exact pin for: {', '.join(missing)}")
    header = "# Echo public server. Generated from requirements.txt by scripts/build_space.py."
    return "\n".join([header, *(pins[name] for name in SERVER_PACKAGES)]) + "\n"


# Public-server settings. Contributions, server-side camera tracking, session recording and
# AI sentence rewriting are off; every camera frame stays in the visitor's browser.
PUBLIC_ENV = {
    "ECHO_PUBLIC": "1",
    "ECHO_CONFIG": "/app/config.yaml",
    "ECHO_DATA_DIR": "/app/data",
    "ECHO_ENABLE_COLLECTOR": "false",
    "ECHO_REVIEW_REQUIRED": "true",
    "ECHO_ENABLE_SIMULATION": "false",
    "ECHO_MAX_SERVER_TRACKING": "0",
    "ECHO_RECORD_SESSIONS": "0",
    "ECHO_AI_SENTENCES": "0",
    "ECHO_LOG_LEVEL": "warning",
    "ECHO_SOURCE_URL": SOURCE_URL,
    "FORWARDED_ALLOW_IPS": "*",
    # one maths thread: numpy's busy-waiting thread pool costs ~7x more CPU per frame
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

TARGETS = {
    # Render free web service: 512 MB RAM, 0.1 CPU; the port comes from $PORT.
    "render": {
        "out": "render",
        "header": "# Echo on Render (free web service, Docker)",
        # Render: Cloudflare, then Render's proxies (changing addresses): trust only CF-Connecting-IP.
        "env": {"ECHO_HOSTING": "Render", "ECHO_MAX_SESSIONS": "4", "ECHO_CLIENT_IP_HEADER": "cf-connecting-ip"},
        "port": "${PORT:-10000}",
    },
    # Hugging Face Docker Space (cpu-basic now needs a PRO subscription); runs as uid 1000 on port 7860.
    "hf": {
        "out": "hf-space",
        "header": "# Echo on Hugging Face Spaces (Docker SDK)",
        "env": {
            "ECHO_HOSTING": "Hugging Face Spaces",
            "ECHO_MAX_SESSIONS": "6",
            "ECHO_FRAME_ANCESTORS": "https://huggingface.co",
        },
        "port": "7860",
    },
}


def dockerfile(target: dict) -> str:
    env = {**PUBLIC_ENV, **target["env"]}
    env_lines = " \\\n    ".join(f"{k}={v}" for k, v in env.items())
    return f"""{target["header"]}
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY --chown=user . .
# Compile Echo's code once here, so each cold start doesn't recompile it (PYTHONDONTWRITEBYTECODE stops caching).
RUN python -m compileall -q -j 0 echo scripts \\
    && mkdir -p /app/data /app/logs && chown -R user:user /app/data /app/logs
USER user

# Public-server settings: contributions, server-side camera tracking, recording and AI rewriting off.
ENV {env_lines}

EXPOSE {target["port"].split(":-")[-1].rstrip("}")}
CMD ["sh", "-c", "exec python scripts/run_server.py --host 0.0.0.0 --port {target["port"]} --no-reload"]
"""


RENDER_YAML = """\
# Render Blueprint: one free Docker web service built from this branch.
services:
  - type: web
    name: echo-sign
    runtime: docker
    plan: free
    dockerfilePath: ./Dockerfile
    healthCheckPath: /api/health
    autoDeploy: true
"""

DEPLOY_README = (
    """\
# Echo: deploy build

This branch is **generated** by `scripts/build_space.py` from the `main` branch: the server code,
web pages and trained models, with a Dockerfile for Render's free web service (`render.yaml`).
Don't edit it by hand; change `main` and rebuild.

Source code and documentation: """
    + SOURCE_URL
    + """

Some models learned from datasets licensed for **non-commercial use only** (ASL Citizen, WLASL);
Echo is free and non-commercial. Code: MIT.
"""
)

CARD = """\
---
title: Echo — Sign Language to Speech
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


# The in-browser engine is for the static build (scripts/build_static.py); the server recognises signs itself.
STATIC_ONLY = {ROOT / "web" / "js" / "engine", ROOT / "web" / "vendor" / "ort", ROOT / "web" / "js" / "static-mode.js"}


def copy_web(src: Path, dst: Path) -> None:
    def ignore(folder: str, names: list[str]) -> set[str]:
        skip = set(shutil.ignore_patterns("__pycache__", "*.pyc")(folder, names))
        return skip | {n for n in names if (Path(folder) / n).resolve() in STATIC_ONLY}

    shutil.copytree(src, dst, ignore=ignore)


def build(name: str = "render") -> Path:
    target = TARGETS[name]
    OUT = ROOT / "deploy" / target["out"]
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():  # only ever our own build folder; its .git (the deploy branch) is kept
        if old.name == ".git":
            continue
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()
    copy_tree(ROOT / "echo", OUT / "echo")
    copy_web(ROOT / "web", OUT / "web")
    (OUT / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "run_server.py", OUT / "scripts" / "run_server.py")
    shutil.copy2(ROOT / "config.yaml", OUT / "config.yaml")
    shutil.copy2(ROOT / "LICENSE", OUT / "LICENSE")
    (OUT / "models").mkdir()
    for f in sorted((ROOT / "models").iterdir()):
        if f.is_file() and f.suffix in MODEL_SUFFIXES:
            shutil.copy2(f, OUT / "models" / f.name)
    (OUT / "requirements.txt").write_text(server_requirements(), encoding="utf-8")
    (OUT / "Dockerfile").write_text(dockerfile(target), encoding="utf-8", newline="\n")
    if name == "render":
        (OUT / "render.yaml").write_text(RENDER_YAML, encoding="utf-8", newline="\n")
        (OUT / "README.md").write_text(DEPLOY_README, encoding="utf-8")
    else:
        (OUT / "README.md").write_text(CARD, encoding="utf-8")
    (OUT / ".dockerignore").write_text("**/__pycache__\n**/*.pyc\n", encoding="utf-8")
    return OUT


def check(out: Path) -> int:
    files = [p for p in out.rglob("*") if p.is_file() and ".git" not in p.relative_to(out).parts]
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB in {out}")
    bad = [
        p
        for p in files
        if p.relative_to(out).parts[0] in {"data", "logs"}  # echo/data is code, fine
        or any(part in {"checkpoints", "custom", "community"} for part in p.relative_to(out).parts[:-1])
        or p.suffix in {".pt", ".pth", ".pkl", ".env", ".key"}
        or p.name in {"kaggle.json", "token"}
    ]
    for p in bad:
        print("  NOT ALLOWED:", p.relative_to(out))
    nc = [
        p.name
        for p in (out / "models").glob("*.json")
        if json.loads(p.read_text(encoding="utf-8")).get("non_commercial")
    ]
    print("non-commercial models (credited on /about):", ", ".join(nc) or "none")
    for p in sorted(out.iterdir()):
        if p.name != ".git":
            print(" ", p.name + ("/" if p.is_dir() else ""))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(TARGETS), default="render")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = build(args.target)
    print(f"built {out}")
    return check(out) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
