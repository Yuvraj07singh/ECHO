"""
echo.api.routes — REST endpoints
==================================

All HTTP routes for pages and API endpoints.
"""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from echo.api.protection import TokenBucket, client_ip

logger = logging.getLogger(__name__)

_MAX_TTS_CHARS = 500
_LANG_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z]{2,4})?$")

# ---------------------------------------------------------------------------
# Supported languages
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ar": "Arabic",
    "zh-CN": "Chinese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
}

SIGN_LANGUAGES = {
    "asl": "American Sign Language",
    "isl": "Indian Sign Language",
}


_DIAG_START = time.time()


def register_routes(app: FastAPI) -> None:
    """Attach all HTTP routes to *app*."""

    def _collector_enabled() -> None:
        if not app.state.config["api"].get("enable_collector", True):
            raise HTTPException(status_code=404, detail="collector disabled")

    def _custom_dir() -> Path:
        return Path(app.state.config.get("paths", {}).get("custom_data_dir", "data/custom"))

    # ------------------------------------------------------------------ #
    # Page routes
    # ------------------------------------------------------------------ #
    @app.get("/", response_class=HTMLResponse)
    async def landing_page(request: Request):
        return app.state.templates.TemplateResponse(request, "index.html")

    @app.get("/translator", response_class=HTMLResponse)
    async def translator_page(request: Request):
        return app.state.templates.TemplateResponse(request, "translator.html")

    @app.get("/talk", response_class=HTMLResponse)
    async def talk_page(request: Request):
        return app.state.templates.TemplateResponse(request, "talk.html")

    @app.get("/contribute", response_class=HTMLResponse)
    async def contribute_page(request: Request):
        _collector_enabled()
        return app.state.templates.TemplateResponse(request, "teach.html")

    @app.get("/review", response_class=HTMLResponse)
    async def review_page(request: Request):
        return app.state.templates.TemplateResponse(request, "review.html")

    @app.get("/status", response_class=HTMLResponse)
    async def status_page(request: Request):
        return app.state.templates.TemplateResponse(request, "status.html")

    @app.get("/about", response_class=HTMLResponse)
    async def about_page(request: Request):
        from echo.api.about import page_context

        return app.state.templates.TemplateResponse(request, "about.html", page_context(app.state.config))

    @app.get("/signs", response_class=HTMLResponse)
    async def signs_page(request: Request):
        return app.state.templates.TemplateResponse(request, "signs.html")

    # Installable app (web/manifest.webmanifest, web/sw.js): both must live at the site root.
    web_dir = Path(__file__).resolve().parents[2] / "web"

    @app.get("/manifest.webmanifest", include_in_schema=False)
    async def web_manifest():
        return FileResponse(web_dir / "manifest.webmanifest", media_type="application/manifest+json",
                            headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/sw.js", include_in_schema=False)
    async def service_worker():
        # Never cached: a new release must reach installed apps straight away.
        return FileResponse(web_dir / "sw.js", media_type="text/javascript",
                            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})

    # Old URLs
    @app.get("/teach", include_in_schema=False)
    async def teach_redirect():
        _collector_enabled()
        return RedirectResponse("/contribute", status_code=308)

    @app.get("/collector", include_in_schema=False)
    async def collector_redirect():
        _collector_enabled()
        return RedirectResponse("/contribute", status_code=308)

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard_redirect():
        return RedirectResponse("/status", status_code=308)

    # ------------------------------------------------------------------ #
    # Health
    # ------------------------------------------------------------------ #
    @app.get("/api/health")
    async def health_check():
        """Liveness: the process is up and serving requests."""
        pipeline = getattr(app.state, "pipeline", None)
        pipeline_ok = pipeline is not None
        return {
            "status": "healthy",
            "pipeline_loaded": pipeline_ok,
            "demo_mode": pipeline.demo_mode if pipeline_ok else True,
            # Signs each language's sequence model knows (what visitors can actually sign).
            "sign_models": {
                lang: len(model.meta.get("labels") or [])
                for lang, model in (getattr(pipeline, "_sequence_models", None) or {}).items()
            } if pipeline_ok else {},
            "simulation_enabled": bool(app.state.config["api"].get("enable_simulation")),
            "collector_enabled": bool(app.state.config["api"].get("enable_collector", True)),
            "review_required": bool(app.state.config["api"].get("review_required")),
            "uptime_seconds": round(time.time() - app.state.stats["start_time"], 1),
        }

    @app.get("/api/ready")
    async def readiness_check():
        """Readiness: can accept translation streams right now (503 if not)."""
        pipeline = getattr(app.state, "pipeline", None)
        checks: dict[str, Any] = {
            "pipeline_loaded": pipeline is not None,
            "landmark_extractor": pipeline.extractor_backend if pipeline else "none",
            "trained_model": (not pipeline.demo_mode) if pipeline else False,
            "active_sessions": pipeline.active_sessions if pipeline else 0,
            "max_sessions": pipeline.max_sessions if pipeline else 0,
        }
        ready = bool(pipeline is not None and pipeline.ready)
        at_capacity = bool(pipeline and pipeline.active_sessions >= pipeline.max_sessions)
        body: dict[str, Any] = {
            "status": "ready" if ready and not at_capacity else "not_ready",
            "at_capacity": at_capacity,
            "checks": checks,
        }
        if pipeline is None and app.state.startup_error:
            body["error"] = "pipeline failed to start"
        return JSONResponse(body, status_code=200 if ready else 503)

    # ------------------------------------------------------------------ #
    # Info
    # ------------------------------------------------------------------ #
    # TEMPORARY diagnostic (remove after checking the visitor key on Render):
    # shows a caller only their own request's forwarding headers.
    @app.get("/api/diag-visitor", include_in_schema=False)
    async def diag_visitor(request: Request):
        api_cfg = app.state.config["api"]
        wanted = {"cf-connecting-ip", "true-client-ip", "x-forwarded-for", "x-real-ip", "cf-ray", "x-forwarded-proto"}
        return {
            "key": client_ip(request.scope, int(api_cfg.get("proxy_hops", 0)), str(api_cfg.get("client_ip_header") or "")),
            "header_setting": api_cfg.get("client_ip_header"),
            "proxy_hops": api_cfg.get("proxy_hops"),
            "headers": {k: v for k, v in request.headers.items() if k.lower() in wanted},
            "peer": request.client.host if request.client else None,
            "instance": f"{__import__('socket').gethostname()}:{__import__('os').getpid()}:{_DIAG_START}",
        }

    @app.get("/api/config")
    async def get_config():
        cfg: dict[str, Any] = getattr(app.state, "config", {})
        # Safe subset — omit paths / server internals
        return {
            "model": cfg.get("model", {}),
            "camera": cfg.get("camera", {}),
            "translation": cfg.get("translation", {}),
            "landmarks": cfg.get("landmarks", {}),
            # Whether camera images may be sent here when a browser can't track hands itself.
            "server_tracking": int(cfg.get("api", {}).get("max_server_tracking", 0)) > 0,
        }

    @app.get("/api/languages")
    async def get_languages():
        return {
            "sign_languages": SIGN_LANGUAGES,
            "target_languages": SUPPORTED_LANGUAGES,
        }

    @app.get("/api/stats")
    async def get_stats():
        stats: dict[str, Any] = getattr(app.state, "stats", {})
        uptime = time.time() - stats.get("start_time", time.time())
        pipeline = getattr(app.state, "pipeline", None)
        pipe_stats = pipeline.get_stats() if pipeline else {}

        device_label = "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                device_label = f"CUDA ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass

        # Only show training curves for a model that is actually serving;
        # a stale log from an experiment would misrepresent accuracy.
        training_history = None
        handshape = pipeline.handshape_model_info if pipeline is not None else None
        serving_trained_model = bool(pipeline is not None and pipeline.has_frame_classifier)
        hist_path = Path(app.state.config.get("paths", {}).get("log_dir", "logs")) / "training_history.json"
        if (serving_trained_model or handshape) and hist_path.exists():
            try:
                raw_hist = json.loads(hist_path.read_text(encoding="utf-8"))
                n = len(raw_hist.get("train_acc", []))
                # The hand-shape model's log only counts while that model is serving.
                is_handshape_log = raw_hist.get("model") == "handshape"
                if n > 0 and (is_handshape_log == (not serving_trained_model)):
                    training_history = {
                        "epochs": [f"E{i+1}" for i in range(n)],
                        "train_acc": raw_hist.get("train_acc", []),
                        "val_acc": raw_hist.get("val_acc", []),
                    }
            except Exception:
                pass

        return {
            "total_predictions": max(
                stats.get("total_predictions", 0),
                pipe_stats.get("prediction_count", 0),
            ),
            "total_connections": stats.get("total_connections", 0),
            "active_connections": pipe_stats.get("active_sessions", 0),
            "max_sessions": pipe_stats.get("max_sessions", 0),
            "server_tracking_sessions": pipe_stats.get("server_tracking_sessions", 0),
            "max_server_tracking": pipe_stats.get("max_server_tracking", 0),
            "rejected_connections": stats.get("rejected_connections", 0),
            "uptime_seconds": round(uptime, 1),
            "pipeline_loaded": pipeline is not None,
            "fps": pipe_stats.get("fps", 0.0),
            "avg_latency_ms": pipe_stats.get("avg_latency_ms", 0.0),
            "demo_mode": pipe_stats.get("demo_mode", True),
            "device": device_label,
            "training_history": training_history,
            "handshape_model": handshape,
            "sequence_models": pipeline.sequence_model_info if pipeline is not None else {},
            "spelling_models": pipeline.spelling_model_info if pipeline is not None else {},
        }

    @app.get("/api/signs")
    async def get_signs(lang: str | None = None):
        if lang is not None and lang.lower() not in SIGN_LANGUAGES:
            return JSONResponse({"error": "unknown sign language"}, status_code=400)
        pipeline = getattr(app.state, "pipeline", None)
        signs = pipeline.get_sign_labels(lang.lower() if lang else None) if pipeline else []
        return {"language": (lang or "asl").lower(), "signs": signs, "count": len(signs)}

    @app.get("/api/dictionary")
    async def dictionary(lang: str = "asl"):
        """Every sign Echo knows, with how it's recognised and dataset credit."""
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            return JSONResponse({"error": "not ready"}, status_code=503)
        try:
            return pipeline.dictionary(lang)
        except ValueError:
            return JSONResponse({"error": "unknown sign language"}, status_code=400)

    @app.get("/api/dictionary/demo")
    async def dictionary_demo(lang: str, sign: str):
        """A real signer making *sign*: frames of 63 [x, y] points (zeros = not seen)."""
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            return JSONResponse({"error": "not ready"}, status_code=503)
        try:
            pts = pipeline.sign_demo(lang, sign[:80])
        except ValueError:
            return JSONResponse({"error": "unknown sign language"}, status_code=400)
        if pts is None:
            return JSONResponse({"error": "no demo for this sign"}, status_code=404)
        frames = np.round(pts.astype(np.float32), 4).tolist()
        return JSONResponse(
            {"sign": sign, "language": lang.lower(), "frames": frames},
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post("/api/settings")
    async def update_settings(request: Request):
        """Validate settings.

        Settings are per-user: the browser applies them to its own stream
        over the WebSocket.  This endpoint only validates and echoes them —
        it intentionally does not change server-wide state, so one client
        can't alter another's translation.
        """
        from echo.pipeline.realtime import (
            _validate_sign_language,
            _validate_target_languages,
            _validate_threshold,
        )

        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            settings: dict[str, Any] = {}
            for key in ("target_language", "target_languages"):
                if key in body:
                    settings["target_languages"] = _validate_target_languages(body[key])
            if "confidence_threshold" in body:
                settings["confidence_threshold"] = _validate_threshold(body["confidence_threshold"])
            if "sign_language" in body:
                settings["sign_language"] = _validate_sign_language(body["sign_language"])
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {"status": "validated", "settings": settings}

    tts_all = TokenBucket(per_minute=300, burst=60)

    @app.post("/api/csp-report", include_in_schema=False)
    async def csp_report(request: Request):
        """The browser reports anything the Content-Security-Policy blocked (rate-limited by Guard)."""
        body = (await request.body())[:4096]
        logger.warning("Content-Security-Policy blocked: %s", body.decode("utf-8", "replace")[:600])
        return Response(status_code=204)

    @app.post("/api/tts")
    async def synthesize_speech(request: Request):
        limiter = getattr(app.state, "tts_limiter", None)
        api = app.state.config["api"]
        who = client_ip(request.scope, int(api.get("proxy_hops", 0)), str(api.get("client_ip_header") or ""))
        # Per visitor, and for everyone together: speech comes from a free Google service.
        if (limiter is not None and not limiter.allow(who)) or not tts_all.allow("all"):
            return JSONResponse({"error": "too many requests, try again in a minute"}, status_code=429)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        text = str(body.get("text", "")).strip()
        lang = str(body.get("lang", "en")).strip() or "en"
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        if len(text) > _MAX_TTS_CHARS:
            return JSONResponse(
                {"error": f"text exceeds {_MAX_TTS_CHARS} characters"}, status_code=400
            )
        if not _LANG_RE.match(lang):
            return JSONResponse({"error": "invalid lang"}, status_code=400)

        tts_engine = getattr(app.state, "tts_engine", None)
        if tts_engine is None:
            return JSONResponse({"error": "tts unavailable"}, status_code=503)

        # gTTS does network I/O — keep it off the event loop.
        audio_bytes = await asyncio.to_thread(tts_engine.generate_audio, text, lang=lang)
        if audio_bytes:
            return Response(content=audio_bytes, media_type="audio/mpeg")

        def _offline() -> bytes | None:
            from echo.translation import TTSEngine

            return TTSEngine(engine="pyttsx3").generate_audio(text, lang=lang)

        try:
            audio_bytes = await asyncio.to_thread(_offline)
            if audio_bytes:
                return Response(content=audio_bytes, media_type="audio/wav")
        except Exception:
            pass
        return JSONResponse({"error": "could not synthesize audio"}, status_code=503)

    # ------------------------------------------------------------------ #
    # Collector (disable in production with ECHO_ENABLE_COLLECTOR=false)
    # ------------------------------------------------------------------ #
    @app.get("/api/collector/samples")
    async def list_collected_samples():
        _collector_enabled()
        custom_dir = _custom_dir()
        samples: list[dict[str, Any]] = []
        label_counts: dict[str, int] = {}

        if custom_dir.exists():
            for meta_file in sorted(custom_dir.glob("*.json"), reverse=True):
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    samples.append(meta)
                    lbl = meta.get("label", "unknown")
                    label_counts[lbl] = label_counts.get(lbl, 0) + 1
                except Exception:
                    continue

        return {
            "samples": samples[:50],
            "label_counts": label_counts,
            "total": len(samples),
            "pending": await asyncio.to_thread(app.state.community.pending_count),
        }

    @app.post("/api/collector/reload")
    async def reload_custom_signs():
        _collector_enabled()
        pipeline = getattr(app.state, "pipeline", None)
        count = 0
        if pipeline is not None:
            count = await asyncio.to_thread(pipeline.reload_custom_signs)
        return {"status": "reloaded", "custom_signs": count}

    @app.get("/api/collector/export")
    async def export_collected_samples():
        _collector_enabled()
        custom_dir = _custom_dir()

        def _build_zip() -> io.BytesIO:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                if custom_dir.exists():
                    for file_path in custom_dir.iterdir():
                        if file_path.is_file() and file_path.suffix in {".npy", ".json"}:
                            zf.write(file_path, arcname=file_path.name)
            buf.seek(0)
            return buf

        buf = await asyncio.to_thread(_build_zip)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=echo_custom_dataset.zip"},
        )

    # ------------------------------------------------------------------ #
    # Community dataset (public, read-only)
    # ------------------------------------------------------------------ #
    @app.get("/api/community/stats")
    async def community_stats():
        return await asyncio.to_thread(app.state.community.stats)

    @app.get("/api/community/dataset")
    async def community_dataset(lang: str | None = None):
        if lang is not None and lang.lower() not in SIGN_LANGUAGES:
            return JSONResponse({"error": "unknown sign language"}, status_code=400)
        language = lang.lower() if lang else None
        reviewed = bool(app.state.config["api"].get("review_required"))
        buf = await asyncio.to_thread(app.state.community.build_export_zip, language, reviewed)
        name = f"echo-community-{language or 'all'}-signs.zip"
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename={name}"},
        )

    # ------------------------------------------------------------------ #
    # Review queue (requires ECHO_ADMIN_TOKEN)
    # ------------------------------------------------------------------ #
    def _require_admin(request: Request) -> None:
        token = str(app.state.config["api"].get("admin_token") or "")
        if not token:
            raise HTTPException(status_code=404, detail="review is not enabled on this server")
        supplied = request.headers.get("authorization", "")
        if supplied.lower().startswith("bearer "):
            supplied = supplied[7:].strip()
        if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="invalid admin token")

    # ------------------------------------------------------------------ #
    # Personal adaptation: teach the fluent reader this person's signing
    # (scripts/adapt_continuous.py).  On a public server only the admin may.
    # ------------------------------------------------------------------ #
    adapt: dict[str, Any] = {"proc": None, "language": None, "started": None, "log": None, "code": None}

    def _personal_allowed(request: Request) -> None:
        if app.state.config["api"].get("review_required"):
            _require_admin(request)

    def _watch(proc: Any, language: str) -> None:
        code = proc.wait()
        adapt["code"] = code
        pipeline = getattr(app.state, "pipeline", None)
        if code == 0 and pipeline is not None:
            pipeline.reload_continuous(language)

    @app.post("/api/personal/adapt")
    async def personal_adapt(request: Request):
        _personal_allowed(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        language = str((body or {}).get("language", "asl")).lower()
        if language not in {"asl", "isl"}:
            raise HTTPException(status_code=400, detail="language must be 'asl' or 'isl'")
        if adapt["proc"] is not None and adapt["proc"].poll() is None:
            raise HTTPException(status_code=409, detail="already learning")
        import subprocess
        import sys
        import threading

        root = Path(__file__).resolve().parents[2]
        gpu = root / ".venv-gpu" / "Scripts" / "python.exe"
        python = str(gpu) if gpu.exists() else sys.executable
        log_path = root / "logs" / f"adapt_{language}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [python, "-u", str(root / "scripts" / "adapt_continuous.py"), "--language", language,
             "--custom", str(_custom_dir().resolve())],
            cwd=str(root), stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        log.close()
        adapt.update(proc=proc, language=language, started=time.time(), log=log_path, code=None)
        threading.Thread(target=_watch, args=(proc, language), daemon=True).start()
        return {"status": "started", "language": language}

    @app.get("/api/personal/adapt")
    async def personal_adapt_status(request: Request):
        _personal_allowed(request)
        proc = adapt["proc"]
        out: dict[str, Any] = {"running": bool(proc is not None and proc.poll() is None),
                               "language": adapt["language"], "code": adapt["code"]}
        if adapt["started"]:
            out["seconds"] = round(time.time() - adapt["started"])
        if adapt["log"] is not None and Path(adapt["log"]).exists():
            lines = Path(adapt["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
            lines = [ln for ln in lines if ln.strip() and not ln.startswith(("W0000", "I0000"))]
            out["progress"] = lines[-1][:200] if lines else ""
            for ln in reversed(lines):
                if ln.startswith("{"):
                    try:
                        out["report"] = json.loads(ln)
                    except ValueError:
                        pass
                    break
        return out

    @app.get("/api/review/pending")
    async def review_pending(request: Request):
        _require_admin(request)
        items = await asyncio.to_thread(app.state.community.list, "pending")
        return {"items": items[:100], "total": len(items)}

    @app.get("/api/review/{sample_id}/preview")
    async def review_preview(sample_id: str, request: Request, status: str = "pending"):
        _require_admin(request)
        if status not in {"pending", "approved"}:
            raise HTTPException(status_code=400, detail="bad status")
        data = await asyncio.to_thread(app.state.community.preview, status, sample_id)
        if data is None:
            raise HTTPException(status_code=404, detail="not found")
        return data

    @app.post("/api/review/{sample_id}/approve")
    async def review_approve(sample_id: str, request: Request):
        _require_admin(request)
        meta = await asyncio.to_thread(app.state.community.approve, sample_id)
        if meta is None:
            raise HTTPException(status_code=404, detail="not found")
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is not None:
            await asyncio.to_thread(pipeline.reload_custom_signs)
        return {"status": "approved", "id": sample_id}

    @app.post("/api/review/{sample_id}/reject")
    async def review_reject(sample_id: str, request: Request):
        _require_admin(request)
        ok = await asyncio.to_thread(app.state.community.reject, sample_id, "pending")
        if not ok:
            raise HTTPException(status_code=404, detail="not found")
        return {"status": "rejected", "id": sample_id}
