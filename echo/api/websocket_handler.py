"""
echo.api.websocket_handler — WebSocket handlers
==================================================

``/ws/translate`` — real-time recognition.  One isolated
:class:`~echo.pipeline.TranslationSession` per connection.

Client → server messages
    * **text JSON** ``{"landmarks": [189 numbers]}`` — preferred.  Hands are
      tracked in the browser, so video never leaves the device.
    * **binary**: one JPEG/PNG frame — fallback for browsers that can't run
      the tracker; the server tracks hands instead (limited capacity).
    * **text JSON**: ``{"frame": "<base64 jpeg>"}`` (legacy),
      ``{"sign_language": "asl"|"isl", "target_languages": [...],
      "confidence_threshold": 0.8, "video_aspect": 0.75}`` (settings; may be
      combined with a frame; video_aspect = camera height / width),
      ``{"simulate": true}`` (only when simulation is enabled),
      ``{"reset": true}``

Server → client: exactly one JSON reply per frame/landmarks/simulate
message — either a prediction payload or ``{"error": "<code>", ...}``.
Messages that only change settings receive ``{"status": "settings_updated"}``.
A payload that finishes a sentence (``"sentence": {...}``) is later followed
by one extra, unsolicited ``{"type": "sentence_final", "id": n, "text": ...,
"source": "rules"|"ai", "translation": {lang: text}}`` — the sentence
translated as a whole and, when AI sentences are switched on
(``ECHO_AI_SENTENCES=1``), rewritten as natural English first.

``/ws/collect`` — contribute recordings of a sign (can be disabled).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from echo.api.protection import TokenBucket, client_ip

logger = logging.getLogger(__name__)

# WebSocket close codes
_CLOSE_POLICY = 1008
_CLOSE_INTERNAL = 1011
_CLOSE_TRY_AGAIN = 1013


def origin_allowed(ws: WebSocket, allowed: list[str], require: bool = False) -> bool:
    """Protect against cross-site WebSocket hijacking.

    Browsers always send ``Origin``; non-browser clients may omit it, which
    is accepted only when *require* is false (a public server requires it on
    every socket).  Same-host origins are always allowed.  Origin is not
    authentication: it only stops other websites from using a visitor's browser.
    """
    origin = ws.headers.get("origin")
    if not origin:
        return not require
    if "*" in allowed or origin in allowed:
        return True
    host = ws.headers.get("host", "")
    return urlsplit(origin).netloc.lower() == host.lower()


def client_key(ws: WebSocket, proxy_hops: int = 0, header: str = "") -> str:
    """Who is calling (see echo.api.protection.client_ip): the key for per-visitor limits."""
    return client_ip(ws.scope, proxy_hops, header)


def _quality_checker(pipeline: Any, language: str, label: str, sentence: bool = False):
    """Automatic checks for one recording (see echo.data.quality)."""
    from echo.data.quality import assess

    model = getattr(pipeline, "_sequence_models", {}).get(language) if pipeline is not None else None

    def check(frames: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        return assess(frames, float(meta.get("video_aspect") or 0.75), model=model, label=label, sentence=sentence)

    return check


def _aspect_or_none(value: Any) -> float | None:
    """A camera height/width ratio from the browser, or None if implausible."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, 4) if 0.3 <= v <= 3.5 else None


class _SessionRecorder:
    """Debugging aid, off by default (``ECHO_RECORD_SESSIONS=1``).

    Keeps the landmark numbers this session received (never video) and what
    Echo said, and writes them to ``logs/sessions/`` when the session ends, so
    a real camera session can be replayed offline exactly.  Meant for the
    owner's own machine only.
    """

    MAX_FRAMES = 30 * 60 * 10  # 10 minutes at 30 fps

    def __init__(self) -> None:
        import os

        self.enabled = os.environ.get("ECHO_RECORD_SESSIONS", "").strip() == "1"
        self.t: list[float] = []
        self.landmarks: list[list[float]] = []
        self.face: list[list[float]] = []
        self.aspect: list[float] = []
        self.events: list[dict[str, Any]] = []
        self.language = ""

    def add(self, landmarks: Any, face: Any, session: Any, response: dict[str, Any]) -> None:
        if not self.enabled or len(self.t) >= self.MAX_FRAMES:
            return
        try:
            vec = [float(x) for x in landmarks]
        except (TypeError, ValueError):
            return
        if len(vec) != 189:
            return
        n = len(self.t)
        self.t.append(time.monotonic())
        self.landmarks.append(vec)
        f = face if isinstance(face, list) and len(face) == 18 else [0.0] * 18
        self.face.append([float(x) for x in f])
        self.aspect.append(float(session.video_aspect or 0.0))
        self.language = session.language
        if response.get("commit") or response.get("retract") or response.get("sentence"):
            self.events.append(
                {
                    "frame": n,
                    "said": (response.get("sign") or response.get("prediction")) if response.get("commit") else None,
                    "confidence": response.get("confidence"),
                    "kind": response.get("kind"),
                    "retract": response.get("retract"),
                    "sentence": (response.get("sentence") or {}).get("text"),
                    "top": response.get("clip_top_k", [])[:3],
                }
            )

    def save(self) -> None:
        if not self.enabled or len(self.t) < 30:
            return
        from pathlib import Path

        out = Path("logs") / "sessions"
        try:
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.language}.npz"
            np.savez_compressed(
                path,
                t=np.array(self.t) - self.t[0],
                landmarks=np.array(self.landmarks, dtype=np.float32),
                face=np.array(self.face, dtype=np.float32),
                aspect=np.array(self.aspect, dtype=np.float32),
                language=self.language,
                events=json.dumps(self.events),
            )
            logger.info("Session recorded to %s (%d frames)", path, len(self.t))
        except Exception:
            logger.exception("Could not save the session recording")


async def _safe_close(ws: WebSocket, code: int, reason: str = "") -> None:
    if ws.application_state != WebSocketState.DISCONNECTED:
        try:
            await ws.close(code=code, reason=reason[:120])
        except Exception:
            pass


def _error(code: str, detail: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"error": code}
    if detail:
        payload["detail"] = detail
    return payload


def register_websockets(app: FastAPI) -> None:
    """Attach WebSocket endpoints to *app*."""

    api_cfg: dict[str, Any] = app.state.config["api"]
    allowed_origins: list[str] = list(api_cfg["cors_origins"])
    max_frame_bytes = int(api_cfg["max_frame_bytes"])
    # base64 inflates by 4/3; allow some room for JSON settings.
    max_text_chars = max_frame_bytes * 4 // 3 + 4096
    idle_timeout = float(api_cfg["idle_timeout_seconds"])
    simulation_enabled = bool(api_cfg["enable_simulation"])
    public = bool(api_cfg.get("public"))
    proxy_hops = int(api_cfg.get("proxy_hops", 0))
    ip_header = str(api_cfg.get("client_ip_header") or "")
    frames_per_second = int(api_cfg.get("frames_per_second", 0))
    connects = TokenBucket(
        int(api_cfg.get("ws_connects_per_minute", 0)), max(1, int(api_cfg.get("ws_connects_per_minute", 0)) // 2)
    )

    def _stats() -> dict[str, Any]:
        return app.state.stats

    from echo.pipeline.sentences import SentenceRewriter

    rewriter = SentenceRewriter()
    if rewriter.enabled:
        logger.info("AI sentences on: recognised words are sent to Anthropic for rewriting")

    # ------------------------------------------------------------------ #
    # /ws/translate
    # ------------------------------------------------------------------ #
    @app.websocket("/ws/translate")
    async def ws_translate(ws: WebSocket):
        # A public server only talks to its own pages (browsers always send Origin).
        if not origin_allowed(ws, allowed_origins, require=public):
            logger.warning("Rejected WS from origin %s", ws.headers.get("origin"))
            await ws.close(code=_CLOSE_POLICY)
            return

        await ws.accept()
        stats = _stats()
        who = client_key(ws, proxy_hops, ip_header)
        if not connects.allow(who):
            await ws.send_json(_error("too_many_connections"))
            await _safe_close(ws, _CLOSE_TRY_AGAIN, "too many connections")
            return
        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            await ws.send_json(_error("service_unavailable", "recognition pipeline not loaded"))
            await _safe_close(ws, _CLOSE_INTERNAL, "pipeline unavailable")
            return

        usage = app.state.usage
        refused = usage.open(who)
        if refused:
            stats["rejected_connections"] = stats.get("rejected_connections", 0) + 1
            await ws.send_json(_error(refused))
            await _safe_close(ws, _CLOSE_TRY_AGAIN, refused)
            return

        from echo.pipeline import SessionLimitError, TrackingBusyError

        try:
            session = await asyncio.to_thread(pipeline.create_session)
        except SessionLimitError as exc:
            usage.close(who)
            stats["rejected_connections"] = stats.get("rejected_connections", 0) + 1
            await ws.send_json(_error("server_busy", str(exc)))
            await _safe_close(ws, _CLOSE_TRY_AGAIN, "server busy")
            return
        except Exception:
            usage.close(who)
            logger.exception("Could not create translation session")
            await ws.send_json(_error("service_unavailable"))
            await _safe_close(ws, _CLOSE_INTERNAL)
            return

        stats["total_connections"] = stats.get("total_connections", 0) + 1
        stats["active_connections"] = pipeline.active_sessions
        logger.info("Translation session opened — %d active", pipeline.active_sessions)

        settings_keys = {"sign_language", "target_languages", "confidence_threshold", "video_aspect", "fluent", "spell"}
        rewrites: set[asyncio.Task] = set()
        recorder = _SessionRecorder()
        # Messages per second for this connection: a camera sends at most 60.
        frames = TokenBucket(frames_per_second * 60, frames_per_second * 2)
        too_fast = 0
        charged_at = time.monotonic()

        async def _finish_sentence(sentence: dict[str, Any], language: str, targets: list[str]) -> None:
            text, source = sentence.get("text", ""), "rules"
            ai = await rewriter.rewrite(sentence, language)
            if ai:
                text, source = ai, "ai"
            translation: dict[str, str] = {}
            translator = getattr(pipeline, "_translator", None)
            if translator and targets and text:
                try:
                    translation = await asyncio.to_thread(translator.translate, text, "en", False, targets)
                    # Untranslated languages come back empty; an echo of the English isn't a translation either.
                    translation = {
                        k: v for k, v in translation.items() if v and v.strip().lower() != text.strip().lower()
                    }
                except Exception:
                    logger.debug("Sentence translation failed", exc_info=True)
            if ws.application_state == WebSocketState.CONNECTED:
                try:
                    await ws.send_json(
                        {
                            "type": "sentence_final",
                            "id": sentence["id"],
                            "text": text,
                            "source": source,
                            "translation": translation,
                        }
                    )
                except Exception:
                    pass

        def _maybe_rewrite(response: dict[str, Any]) -> None:
            sentence = response.get("sentence")
            if sentence:
                task = asyncio.create_task(_finish_sentence(sentence, session.language, list(session.target_languages)))
                rewrites.add(task)
                task.add_done_callback(rewrites.discard)

        try:
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=idle_timeout)
                except TimeoutError:
                    await _safe_close(ws, 1000, "idle timeout")
                    break
                if msg["type"] == "websocket.disconnect":
                    break

                now = time.monotonic()
                if now - charged_at >= 10:
                    spent = usage.charge(who, now - charged_at)
                    charged_at = now
                    if spent:
                        await ws.send_json(_error(spent))
                        await _safe_close(ws, _CLOSE_POLICY, spent)
                        break
                if not frames.allow("c"):
                    too_fast += 1
                    if too_fast > 300:
                        await _safe_close(ws, _CLOSE_POLICY, "too many messages")
                        break
                    await ws.send_json(_error("slow_down"))
                    continue

                frame_bytes: bytes | None = None
                message: dict[str, Any] = {}

                if msg.get("bytes") is not None:
                    frame_bytes = msg["bytes"]
                    if len(frame_bytes) > max_frame_bytes:
                        await ws.send_json(_error("frame_too_large"))
                        continue
                elif msg.get("text") is not None:
                    text = msg["text"]
                    if len(text) > max_text_chars:
                        await ws.send_json(_error("message_too_large"))
                        continue
                    try:
                        parsed = json.loads(text)
                    except json.JSONDecodeError:
                        parsed = {"frame": text}
                    if not isinstance(parsed, dict):
                        await ws.send_json(_error("invalid_message"))
                        continue
                    message = parsed
                else:
                    continue

                # --- settings (validated) ---
                if settings_keys & message.keys():
                    try:
                        session.update_settings(
                            sign_language=message.get("sign_language"),
                            target_languages=message.get("target_languages"),
                            confidence_threshold=message.get("confidence_threshold"),
                            video_aspect=message.get("video_aspect"),
                            fluent=message.get("fluent"),
                            spell=message.get("spell"),
                        )
                    except ValueError as exc:
                        await ws.send_json(_error("invalid_settings", str(exc)))
                        continue

                if message.get("reset"):
                    session.reset()

                # --- Teach Echo: record a sign / load signs taught on earlier visits ---
                if "teach" in message:
                    try:
                        reply = await asyncio.to_thread(session.teach, message["teach"])
                    except ValueError as exc:
                        reply = {"type": "teach", "status": "error", "detail": str(exc)}
                    await ws.send_json(reply)
                    continue
                if "personal" in message:
                    try:
                        reply = await asyncio.to_thread(session.load_personal, message["personal"])
                    except ValueError as exc:
                        reply = {"type": "personal", "status": "error", "detail": str(exc)}
                    await ws.send_json(reply)
                    continue

                # --- simulation ---
                if message.get("simulate"):
                    if not simulation_enabled:
                        await ws.send_json(_error("simulation_disabled"))
                        continue
                    response = await asyncio.to_thread(pipeline.simulate_prediction)
                    stats["total_predictions"] = stats.get("total_predictions", 0) + 1
                    await ws.send_json(response)
                    continue

                # --- landmarks tracked in the browser (preferred) ---
                if "landmarks" in message:
                    try:
                        # The sign models run here: keep the event loop free for other visitors.
                        response = await asyncio.to_thread(
                            session.process_landmarks_payload, message["landmarks"], message.get("face")
                        )
                    except ValueError as exc:
                        await ws.send_json(_error("invalid_landmarks", str(exc)))
                        continue
                    except Exception:
                        logger.exception("Landmark processing failed")
                        await ws.send_json(_error("processing_failed"))
                        continue
                    if response.get("commit"):
                        stats["total_predictions"] = stats.get("total_predictions", 0) + 1
                    if "seq" in message and isinstance(message["seq"], int):
                        response["seq"] = message["seq"]
                    if response.get("sentence"):
                        response["sentence"]["ai"] = rewriter.enabled
                    recorder.add(message["landmarks"], message.get("face"), session, response)
                    await ws.send_json(response)
                    _maybe_rewrite(response)
                    continue

                # --- camera image (fallback: server-side tracking) ---
                if frame_bytes is None:
                    frame_b64 = message.get("frame")
                    if not frame_b64:
                        if settings_keys & message.keys() or message.get("reset"):
                            await ws.send_json(
                                {
                                    "status": "settings_updated",
                                    "sign_language": session.language,
                                    "target_languages": session.target_languages,
                                    "confidence_threshold": session.confidence_threshold,
                                }
                            )
                        else:
                            await ws.send_json(_error("no_frame"))
                        continue
                    if not isinstance(frame_b64, str):
                        await ws.send_json(_error("invalid_frame"))
                        continue
                    if frame_b64.startswith("data:"):
                        frame_b64 = frame_b64.split(",", 1)[-1]
                    try:
                        frame_bytes = base64.b64decode(frame_b64, validate=True)
                    except (binascii.Error, ValueError):
                        await ws.send_json(_error("invalid_base64"))
                        continue
                    if len(frame_bytes) > max_frame_bytes:
                        await ws.send_json(_error("frame_too_large"))
                        continue

                try:
                    response = await asyncio.to_thread(session.process_frame_bytes, frame_bytes)
                except TrackingBusyError as exc:
                    await ws.send_json(_error("server_tracking_busy", str(exc)))
                    continue
                except ValueError as exc:
                    await ws.send_json(_error("invalid_frame", str(exc)))
                    continue
                except Exception:
                    # Never substitute a fake prediction — report the failure.
                    logger.exception("Frame processing failed")
                    await ws.send_json(_error("processing_failed"))
                    continue

                if response.get("commit"):
                    stats["total_predictions"] = stats.get("total_predictions", 0) + 1
                await ws.send_json(response)
                _maybe_rewrite(response)

        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Translation WS error")
            await _safe_close(ws, _CLOSE_INTERNAL)
        finally:
            # Synchronous on purpose: an `await` here can be skipped if the task
            # is being cancelled, which would leak the session slot.  close() is
            # fast (it returns the extractor to the pool).
            for task in list(rewrites):
                task.cancel()
            recorder.save()
            session.close()
            usage.charge(who, time.monotonic() - charged_at)
            usage.close(who)
            stats["active_connections"] = pipeline.active_sessions
            logger.info("Translation session closed — %d active", pipeline.active_sessions)

    # ------------------------------------------------------------------ #
    # /ws/collect — contribute a sign
    # ------------------------------------------------------------------ #
    @app.websocket("/ws/collect")
    async def ws_collect(ws: WebSocket):
        if not origin_allowed(ws, allowed_origins, require=public):
            logger.warning("Rejected WS from origin %s", ws.headers.get("origin"))
            await ws.close(code=_CLOSE_POLICY)
            return
        await ws.accept()
        if not app.state.config["api"].get("enable_collector", True):
            await ws.send_json(_error("collector_disabled"))
            await _safe_close(ws, _CLOSE_POLICY, "collector disabled")
            return

        pipeline = getattr(app.state, "pipeline", None)
        community = app.state.community
        review_required = bool(app.state.config["api"].get("review_required"))
        max_pending = int(app.state.config["api"].get("max_pending", 5000))
        limiter = app.state.contribution_limiter
        feature_dim = pipeline._feature_dim if pipeline is not None else 189

        from echo.data.collector import DataCollector, normalise_label
        from echo.data.community import CONSENT_VERSION, DATASET_LICENSE, normalise_contributor
        from echo.pipeline import parse_landmark_vector

        extractor = None
        collector: DataCollector | None = None
        recording = False
        label = ""
        captured_frames = 0
        record_start = 0.0
        to_review = False

        async def _ensure_extractor() -> Any:
            nonlocal extractor
            if extractor is None:
                if pipeline is not None:
                    extractor = await asyncio.to_thread(pipeline._acquire_extractor)
                else:
                    from echo.core.landmark_extractor import LandmarkExtractor

                    extractor = await asyncio.to_thread(LandmarkExtractor)
                if collector is not None:
                    collector.landmark_extractor = extractor
            return extractor

        logger.info("Collection WS connected")
        try:
            while True:
                try:
                    data = await asyncio.wait_for(ws.receive_text(), timeout=idle_timeout)
                except TimeoutError:
                    break
                if len(data) > max_text_chars:
                    await ws.send_json(_error("message_too_large"))
                    continue
                try:
                    message = json.loads(data)
                    if not isinstance(message, dict):
                        raise ValueError
                except ValueError:
                    await ws.send_json(_error("invalid_message"))
                    continue
                cmd = message.get("command", "frame")

                if cmd == "start":
                    try:
                        label = normalise_label(message.get("label"))
                        language = str(message.get("language", "asl")).lower()
                        if language not in {"asl", "isl"}:
                            raise ValueError("language must be 'asl' or 'isl'")
                        contributor = normalise_contributor(message.get("contributor"))
                    except ValueError as exc:
                        await ws.send_json(_error("invalid_label", str(exc)))
                        continue
                    shared = message.get("consent") is True
                    if review_required and not shared:
                        # Public servers only keep recordings people agreed to share.
                        await ws.send_json(_error("consent_required"))
                        continue
                    if not limiter.allow(client_key(ws, proxy_hops, ip_header)):
                        await ws.send_json(_error("rate_limited", "Too many recordings — try again later."))
                        continue
                    to_review = review_required and shared
                    if to_review and await asyncio.to_thread(community.pending_count) >= max_pending:
                        await ws.send_json(_error("review_queue_full"))
                        continue

                    out_dir = community.pending_dir if to_review else community.approved_dir
                    if collector is not None and collector.is_recording:
                        collector._recording = False
                    collector = DataCollector(output_dir=out_dir, landmark_extractor=extractor, language=language)
                    # A whole sentence ("my name Y-U-V-R-A-J") teaches the fluent reader
                    # (scripts/adapt_continuous.py); a single sign is the default.
                    kind = "sentence" if message.get("kind") == "sentence" else "sign"
                    collector.quality_check = _quality_checker(pipeline, language, label, kind == "sentence")
                    collector.start_recording(
                        label,
                        extra_meta={
                            "kind": kind,
                            "contributor": contributor if shared else None,
                            "shared": shared,
                            "consent": ({"version": CONSENT_VERSION, "license": DATASET_LICENSE} if shared else None),
                            "status": "pending" if to_review else "approved",
                            "contributor_id": "community" if shared else "local",
                            # Camera shape, so the sign can be read the same way live.
                            "video_aspect": _aspect_or_none(message.get("video_aspect")),
                        },
                    )
                    recording = True
                    captured_frames = 0
                    record_start = time.time()
                    await ws.send_json(
                        {
                            "status": "recording",
                            "label": label,
                            "language": language,
                            "review": to_review,
                        }
                    )

                elif cmd == "stop":
                    recording = False
                    duration = round(time.time() - record_start, 1)
                    meta = None
                    reason = None
                    if collector is not None and collector.is_recording:
                        try:
                            meta = await asyncio.to_thread(collector.stop_recording)
                            reason = collector.last_error
                            if meta is not None:
                                community.invalidate()
                                if not to_review and pipeline is not None:
                                    await asyncio.to_thread(pipeline.reload_custom_signs)
                        except Exception:
                            logger.exception("Failed to save recording")
                            reason = "save_failed"
                    reply: dict[str, Any] = {
                        "status": "stopped",
                        "label": label,
                        "frame_count": meta.get("num_frames", captured_frames) if meta else captured_frames,
                        "duration_seconds": duration,
                        "saved": meta is not None,
                        "pending_review": bool(meta is not None and to_review),
                    }
                    if meta is not None and meta.get("quality"):
                        reply["quality"] = meta["quality"]
                    if reason:
                        reply["reason"] = reason
                    await ws.send_json(reply)
                    captured_frames = 0

                elif cmd == "frame":
                    if not recording or collector is None:
                        continue
                    added = False
                    if "landmarks" in message:
                        try:
                            vec = parse_landmark_vector(message["landmarks"], feature_dim)
                        except ValueError:
                            continue
                        added = collector.add_landmarks(vec)
                    else:
                        frame_b64 = message.get("frame", "")
                        if not isinstance(frame_b64, str) or not frame_b64:
                            continue
                        try:
                            import cv2

                            raw_bytes = base64.b64decode(frame_b64, validate=True)
                            if len(raw_bytes) > max_frame_bytes:
                                continue
                            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                            frame_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        except (binascii.Error, ValueError):
                            continue
                        if frame_img is None:
                            continue
                        await _ensure_extractor()
                        added = await asyncio.to_thread(collector.add_frame, frame_img)
                    if added:
                        captured_frames += 1
                    if captured_frames > 0 and captured_frames % 5 == 0:
                        await ws.send_json(
                            {
                                "status": "recording",
                                "frames_captured": captured_frames,
                                "elapsed": round(time.time() - record_start, 1),
                            }
                        )

        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Collection WS error")
            await _safe_close(ws, _CLOSE_INTERNAL)
        finally:
            if collector is not None and collector.is_recording:
                # Discard partial recordings from dropped connections.
                collector._recording = False
            if extractor is not None:
                if pipeline is not None:
                    pipeline._release_extractor(extractor)
                elif hasattr(extractor, "close"):
                    extractor.close()
            logger.info("Collection WS disconnected")
