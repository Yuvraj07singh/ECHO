"""
echo.translation.tts_engine — Text-to-Speech engine
=====================================================

Wraps **pyttsx3** (offline) and **gTTS** (online) behind a single
interface with blocking, async, and byte-stream generation modes.
"""

from __future__ import annotations

import io
import logging
import tempfile
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["TTSEngine"]


class TTSEngine:
    """Unified text-to-speech engine.

    Parameters
    ----------
    engine : str
        ``"pyttsx3"`` for offline synthesis or ``"gtts"`` for Google TTS.
    rate : int
        Speech rate in words-per-minute (pyttsx3 only).
    volume : float
        Volume level 0.0 – 1.0 (pyttsx3 only).
    """

    def __init__(
        self,
        engine: str = "pyttsx3",
        rate: int = 150,
        volume: float = 1.0,
    ) -> None:
        self._engine_name = engine.lower()
        self._rate = rate
        self._volume = volume
        self._pyttsx3_engine = None
        self._lock = threading.Lock()

        if self._engine_name == "pyttsx3":
            self._init_pyttsx3()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_pyttsx3(self) -> None:
        """Lazily initialise the pyttsx3 engine."""
        try:
            import pyttsx3

            self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.setProperty("rate", self._rate)
            self._pyttsx3_engine.setProperty("volume", self._volume)
        except Exception as exc:
            logger.warning("pyttsx3 init failed: %s", exc)
            self._pyttsx3_engine = None

    # ------------------------------------------------------------------
    # Property setters
    # ------------------------------------------------------------------

    def set_rate(self, rate: int) -> None:
        """Set speech rate (pyttsx3 only)."""
        self._rate = rate
        if self._pyttsx3_engine is not None:
            with self._lock:
                self._pyttsx3_engine.setProperty("rate", rate)

    def set_volume(self, volume: float) -> None:
        """Set volume 0.0 – 1.0 (pyttsx3 only)."""
        self._volume = max(0.0, min(1.0, volume))
        if self._pyttsx3_engine is not None:
            with self._lock:
                self._pyttsx3_engine.setProperty("volume", self._volume)

    # ------------------------------------------------------------------
    # speak (blocking)
    # ------------------------------------------------------------------

    def speak(self, text: str, lang: str = "en") -> bool:
        """Speak *text* synchronously.  Returns ``True`` on success."""
        if not text or not text.strip():
            return False

        if self._engine_name == "gtts":
            return self._speak_gtts(text, lang)
        return self._speak_pyttsx3(text)

    def _speak_pyttsx3(self, text: str) -> bool:
        if self._pyttsx3_engine is None:
            logger.error("pyttsx3 engine not available")
            return False
        try:
            with self._lock:
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()
            return True
        except Exception as exc:
            logger.error("pyttsx3 speak error: %s", exc)
            return False

    def _speak_gtts(self, text: str, lang: str) -> bool:
        try:
            from gtts import gTTS

            tts = gTTS(text=text, lang=lang)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = tmp.name
            tts.save(tmp_path)
            self._play_audio_file(tmp_path)
            return True
        except Exception as exc:
            logger.error("gTTS speak error: %s", exc)
            return False

    # ------------------------------------------------------------------
    # speak_async (non-blocking)
    # ------------------------------------------------------------------

    def speak_async(self, text: str, lang: str = "en") -> threading.Thread:
        """Speak *text* in a background thread.  Returns the thread."""
        t = threading.Thread(
            target=self.speak,
            args=(text, lang),
            daemon=True,
            name="tts-async",
        )
        t.start()
        return t

    # ------------------------------------------------------------------
    # generate_audio → bytes (for WebSocket streaming)
    # ------------------------------------------------------------------

    def generate_audio(self, text: str, lang: str = "en") -> Optional[bytes]:
        """Generate audio bytes without playing.

        Returns
        -------
        bytes or None
            MP3 (gTTS) or WAV (pyttsx3) bytes, or ``None`` on failure.
        """
        if not text or not text.strip():
            return None

        if self._engine_name == "gtts":
            return self._generate_gtts(text, lang)
        return self._generate_pyttsx3(text)

    def _generate_gtts(self, text: str, lang: str) -> Optional[bytes]:
        try:
            from gtts import gTTS

            tts = gTTS(text=text, lang=lang)
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            return buf.getvalue()
        except Exception as exc:
            logger.error("gTTS generate error: %s", exc)
            return None

    def _generate_pyttsx3(self, text: str) -> Optional[bytes]:
        if self._pyttsx3_engine is None:
            logger.error("pyttsx3 engine not available")
            return None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            with self._lock:
                self._pyttsx3_engine.save_to_file(text, tmp_path)
                self._pyttsx3_engine.runAndWait()
            data = Path(tmp_path).read_bytes()
            Path(tmp_path).unlink(missing_ok=True)
            return data if data else None
        except Exception as exc:
            logger.error("pyttsx3 generate error: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Audio playback helper
    # ------------------------------------------------------------------

    @staticmethod
    def _play_audio_file(path: str) -> None:
        """Best-effort audio playback across platforms."""
        import platform
        import subprocess

        system = platform.system()
        try:
            if system == "Windows":
                # Use the built-in Windows Media Player COM or powershell
                subprocess.Popen(
                    ["powershell", "-c",
                     f"(New-Object Media.SoundPlayer '{path}').PlaySync()"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif system == "Darwin":
                subprocess.Popen(
                    ["afplay", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                # Linux — try common players
                for player in ("mpg123", "ffplay", "aplay"):
                    try:
                        subprocess.Popen(
                            [player, path],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        break
                    except FileNotFoundError:
                        continue
        except Exception as exc:
            logger.warning("Could not play audio file %s: %s", path, exc)
