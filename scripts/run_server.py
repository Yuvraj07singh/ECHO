#!/usr/bin/env python3
"""Launch script for the ECHO FastAPI + WebSocket server.

Usage::

    python scripts/run_server.py
    python scripts/run_server.py --host 127.0.0.1 --port 8080 --no-reload
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# One maths thread per process, set before numpy loads.  The models work on small matrices, and numpy's
# default thread pool busy-waits between them: 20 ms of CPU per frame instead of 3 ms, for the same results.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BANNER = r"""
  ███████╗ ██████╗██╗  ██╗ ██████╗
  ██╔════╝██╔════╝██║  ██║██╔═══██╗
  █████╗  ██║     ███████║██║   ██║
  ██╔══╝  ██║     ██╔══██║██║   ██║
  ███████╗╚██████╗██║  ██║╚██████╔╝
  ╚══════╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝
  Real-Time Multilingual Sign Language Translator
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ECHO web server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument(
        "--reload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable auto-reload (development only).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=os.environ.get("ECHO_LOG_LEVEL", "info").lower(),
        help="Uvicorn log level.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to ECHO YAML configuration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["ECHO_CONFIG"] = str(args.config)

    # Don't crash on consoles / redirected logs that aren't UTF-8 (e.g. Windows services).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    print(BANNER)
    print(f"  Server URL : http://localhost:{args.port}")
    print(f"  Talk       : http://localhost:{args.port}/talk")
    print(f"  Translator : http://localhost:{args.port}/translator")
    print(f"  Contribute : http://localhost:{args.port}/contribute")
    print(f"  Status     : http://localhost:{args.port}/status")
    print(f"  API Docs   : http://localhost:{args.port}/docs\n")

    import uvicorn

    uvicorn.run(
        "echo.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        # Sessions live in process memory: run ONE worker per process and
        # scale horizontally with sticky WebSocket routing.
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"),
        # A public server takes only hand points (a few KB) over the live connection, never images.
        ws_max_size=(96 if os.environ.get("ECHO_PUBLIC") == "1" else 2048) * 1024,
        server_header=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
