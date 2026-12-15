"""
echo.api.app — FastAPI application factory
============================================

Creates and configures the FastAPI app with CORS, static files,
Jinja2 templates, security headers, and lifespan management for the
shared :class:`~echo.pipeline.RealtimePipeline`.

Environment overrides (take precedence over ``config.yaml``)::

    ECHO_CONFIG               path to the YAML config
    ECHO_LOG_LEVEL            DEBUG | INFO | WARNING | ...
    ECHO_CORS_ORIGINS         comma-separated allowed origins ("*" = any)
    ECHO_MAX_SESSIONS         max concurrent translation streams
    ECHO_MAX_FRAME_BYTES      max decoded frame size per message
    ECHO_ENABLE_SIMULATION    "true" to allow fake predictions (UI testing only)
    ECHO_ENABLE_COLLECTOR     "false" to disable data-collection endpoints
    ECHO_MODEL_PATH           explicit .onnx / .pt model to load
    ECHO_MAX_SERVER_TRACKING  max sessions using server-side hand tracking
    ECHO_REVIEW_REQUIRED      "true" on public servers: contributions wait for review
    ECHO_ADMIN_TOKEN          secret that unlocks the /review page
    ECHO_DATA_DIR             where recordings are stored (mount a volume here)
"""

from __future__ import annotations

import logging
import mimetypes
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from echo.api.routes import register_routes
from echo.api.websocket_handler import register_websockets

logger = logging.getLogger(__name__)

# Windows' registry can map these wrongly; the in-browser tracker needs both.
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WEB_DIR = _PROJECT_ROOT / "web"

API_DEFAULTS: dict[str, Any] = {
    "host": "0.0.0.0",
    "port": 8000,
    "reload": False,
    "cors_origins": [],  # empty = same-origin only
    # Sites allowed to show Echo in a frame (e.g. https://huggingface.co for a Space). Empty = none.
    "frame_ancestors": [],
    # Spoken-audio requests (/api/tts, a free Google service) per visitor per minute.
    "tts_per_minute": 40,
    "max_sessions": 8,
    "max_frame_bytes": 512 * 1024,
    "enable_simulation": False,
    "enable_collector": True,
    "idle_timeout_seconds": 60,
    # Sessions whose browser can't track hands fall back to server tracking.
    "max_server_tracking": 4,
    # Public servers: contributions wait in a queue until approved on /review.
    "review_required": False,
    "admin_token": "",
    "contributions_per_hour": 40,
    "max_pending": 5000,
}


def _env_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration, falling back to empty dict."""
    path = Path(config_path)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    logger.warning("Config file %s not found — using defaults.", path)
    return {}


def build_config(
    config_path: str | Path = "config.yaml",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load YAML, apply API defaults, environment overrides, then *overrides*."""
    config = _load_config(config_path)
    api = {**API_DEFAULTS, **(config.get("api") or {})}

    env = os.environ
    if "ECHO_CORS_ORIGINS" in env:
        api["cors_origins"] = [o.strip() for o in env["ECHO_CORS_ORIGINS"].split(",") if o.strip()]
    if "ECHO_FRAME_ANCESTORS" in env:
        api["frame_ancestors"] = [o.strip() for o in env["ECHO_FRAME_ANCESTORS"].split(",") if o.strip()]
    if "ECHO_MAX_SESSIONS" in env:
        api["max_sessions"] = int(env["ECHO_MAX_SESSIONS"])
    if "ECHO_MAX_FRAME_BYTES" in env:
        api["max_frame_bytes"] = int(env["ECHO_MAX_FRAME_BYTES"])
    if "ECHO_ENABLE_SIMULATION" in env:
        api["enable_simulation"] = _env_bool(env["ECHO_ENABLE_SIMULATION"])
    if "ECHO_ENABLE_COLLECTOR" in env:
        api["enable_collector"] = _env_bool(env["ECHO_ENABLE_COLLECTOR"])
    if "ECHO_MAX_SERVER_TRACKING" in env:
        api["max_server_tracking"] = int(env["ECHO_MAX_SERVER_TRACKING"])
    if "ECHO_REVIEW_REQUIRED" in env:
        api["review_required"] = _env_bool(env["ECHO_REVIEW_REQUIRED"])
    if "ECHO_ADMIN_TOKEN" in env:
        api["admin_token"] = env["ECHO_ADMIN_TOKEN"].strip()
    config["api"] = api

    if "ECHO_LOG_LEVEL" in env:
        config.setdefault("logging", {})["level"] = env["ECHO_LOG_LEVEL"]
    if "ECHO_MODEL_PATH" in env:
        config.setdefault("paths", {})["model_path"] = env["ECHO_MODEL_PATH"]

    for section, values in (overrides or {}).items():
        if isinstance(values, dict):
            config.setdefault(section, {}).update(values)
        else:
            config[section] = values

    paths = config.setdefault("paths", {})
    if "ECHO_DATA_DIR" in env:
        data_dir = Path(env["ECHO_DATA_DIR"])
        paths["custom_data_dir"] = str(data_dir / "custom")
        paths["community_pending_dir"] = str(data_dir / "community" / "pending")
    paths.setdefault("community_pending_dir", "data/community/pending")

    # Resolve relative paths against the project root so the server works
    # regardless of the current working directory.
    for key, value in list(paths.items()):
        if isinstance(value, str) and not Path(value).is_absolute():
            paths[key] = str(_PROJECT_ROOT / value)
    return config


def _configure_logging(config: dict[str, Any]) -> None:
    log_cfg = config.get("logging", {})
    level = str(log_cfg.get("level", "INFO")).upper()
    fmt = log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format=fmt)
    logging.getLogger("echo").setLevel(level)


def _find_model(config: dict[str, Any]) -> Path | None:
    paths = config.get("paths", {})
    explicit = paths.get("model_path")
    if explicit:
        p = Path(explicit)
        if not p.exists():
            logger.error("Configured model_path %s does not exist", p)
            return None
        return p
    model_dir = Path(paths.get("model_dir", _PROJECT_ROOT / "models"))
    ckpt_dir = Path(paths.get("checkpoint_dir", _PROJECT_ROOT / "data" / "checkpoints"))
    for candidate in (model_dir / "echo_model.onnx", ckpt_dir / "best_model.pt"):
        if candidate.exists():
            return candidate
    return None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hook."""
    import asyncio

    config = app.state.config
    logger.info("ECHO server starting up …")

    pipeline = None
    app.state.startup_error = None
    try:
        from echo.pipeline import RealtimePipeline

        model_path = _find_model(config)
        pipeline = await asyncio.to_thread(
            RealtimePipeline,
            model_path=model_path,
            config=config,
            max_sessions=config["api"]["max_sessions"],
        )
        logger.info(
            "RealtimePipeline ready (trained_model=%s, extractor=%s, max_sessions=%d)",
            not pipeline.demo_mode,
            pipeline.extractor_backend,
            pipeline.max_sessions,
        )
        if pipeline.demo_mode and pipeline.handshape_model_info is None:
            logger.warning(
                "No hand-shape model in models/ — only custom signs will be recognised. "
                "Run scripts/download_hagrid.py then scripts/train_handshape.py."
            )
        if not pipeline.ready:
            logger.error("Landmark extractor unavailable: %s", pipeline.extractor_error)
        api = config["api"]
        if api.get("enable_collector", True) and api.get("review_required") and not api.get("admin_token"):
            logger.warning(
                "Review is required but ECHO_ADMIN_TOKEN is not set — "
                "contributions will wait in the queue with no way to approve them."
            )
    except Exception as exc:
        logger.exception("Could not initialise RealtimePipeline")
        app.state.startup_error = str(exc)

    tts_engine = None
    try:
        from echo.translation import TTSEngine

        tts_engine = TTSEngine(engine="gtts")
    except Exception as exc:
        logger.warning("Could not initialise TTSEngine (%s).", exc)

    app.state.pipeline = pipeline
    app.state.tts_engine = tts_engine
    app.state.stats = {
        "total_predictions": 0,
        "total_connections": 0,
        "active_connections": 0,
        "rejected_connections": 0,
        "start_time": time.time(),
    }

    yield

    if pipeline is not None:
        try:
            pipeline.cleanup()
        except Exception:
            logger.exception("Error during pipeline cleanup")
    logger.info("ECHO server shut down.")


def create_app(
    config_path: str | Path = "config.yaml",
    overrides: dict[str, Any] | None = None,
) -> FastAPI:
    """Build and return the fully-configured FastAPI application."""
    config = build_config(config_path, overrides)
    _configure_logging(config)

    app = FastAPI(
        title="ECHO — Sign Language Translator",
        description="Real-time sign-language recognition & translation API",
        version="0.2.0",
        lifespan=_lifespan,
    )
    app.state.config = config
    # Defaults so routes work even before/without lifespan (e.g. import-time tools).
    app.state.pipeline = None
    app.state.tts_engine = None
    app.state.startup_error = None
    app.state.stats = {"start_time": time.time()}

    from echo.data.community import CommunityStore, RateLimiter

    paths = config["paths"]
    app.state.community = CommunityStore(
        approved_dir=paths.get("custom_data_dir", str(_PROJECT_ROOT / "data" / "custom")),
        pending_dir=paths["community_pending_dir"],
    )
    app.state.contribution_limiter = RateLimiter(
        int(config["api"]["contributions_per_hour"]), 3600.0
    )
    app.state.tts_limiter = RateLimiter(int(config["api"].get("tts_per_minute", 40)), 60.0)

    origins = list(config["api"]["cors_origins"])
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    frame_ancestors = [o for o in config["api"].get("frame_ancestors", []) if o.startswith("https://")]

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if frame_ancestors:
            # A Space is shown inside huggingface.co: allow exactly those sites to frame it.
            response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self' " + " ".join(frame_ancestors))
        else:
            response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # Microphone: live captions in conversation mode.
        response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self)")
        path = request.url.path
        if path.startswith("/static/vendor/") or path.startswith("/static/fonts/"):
            # Large, versioned third-party files (hand-tracking runtime, fonts).
            response.headers.setdefault("Cache-Control", "public, max-age=2592000")
        return response

    app.state.templates = Jinja2Templates(directory=str(_WEB_DIR))
    if _WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")

    register_routes(app)
    register_websockets(app)
    return app


# Importable application instance for ``uvicorn echo.api.app:app``
app = create_app(os.environ.get("ECHO_CONFIG", "config.yaml"))
