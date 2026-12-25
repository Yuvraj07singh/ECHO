"""
echo.translation.translator — Multilingual translation layer
==============================================================

Provides instant offline dictionary translations for core sign vocabularies
and non-blocking background translation via :pypi:`deep-translator` with
LRU caching so real-time video inference never stalls on network requests.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

__all__ = ["MultilingualTranslator"]


class _LRUCache:
    """Thread-safe minimal ordered-dict LRU cache."""

    def __init__(self, maxsize: int = 1000) -> None:
        self._maxsize = maxsize
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, value: str) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            while len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


_LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "gu": "Gujarati",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ml": "Malayalam",
    "mr": "Marathi",
    "nl": "Dutch",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh-CN": "Chinese (Simplified)",
    "zh-TW": "Chinese (Traditional)",
}

# Instant zero-latency offline phrase dictionary for core signs
_OFFLINE_PHRASES: dict[str, dict[str, str]] = {
    "hello": {
        "en": "Hello",
        "hi": "नमस्ते",
        "es": "Hola",
        "fr": "Bonjour",
        "de": "Hallo",
        "ja": "こんにちは",
        "ar": "مرحبا",
        "zh-CN": "你好",
    },
    "thank you": {
        "en": "Thank you",
        "hi": "धन्यवाद",
        "es": "Gracias",
        "fr": "Merci",
        "de": "Danke",
        "ja": "ありがとう",
        "ar": "شكراً",
        "zh-CN": "谢谢",
    },
    "i love you": {
        "en": "I love you",
        "hi": "मैं तुमसे प्यार करता हूँ",
        "es": "Te quiero",
        "fr": "Je t'aime",
        "de": "Ich liebe dich",
        "ja": "愛してる",
        "ar": "أحبك",
        "zh-CN": "我爱你",
    },
    "please": {
        "en": "Please",
        "hi": "कृपया",
        "es": "Por favor",
        "fr": "S'il vous plaît",
        "de": "Bitte",
        "ja": "お願いします",
        "ar": "من فضلك",
        "zh-CN": "请",
    },
    "sorry": {
        "en": "Sorry",
        "hi": "माफ़ कीजिए",
        "es": "Lo siento",
        "fr": "Désolé",
        "de": "Entschuldigung",
        "ja": "ごめんなさい",
        "ar": "آسف",
        "zh-CN": "对不起",
    },
    "yes": {"en": "Yes", "hi": "हाँ", "es": "Sí", "fr": "Oui", "de": "Ja", "ja": "はい", "ar": "نعم", "zh-CN": "是的"},
    "no": {"en": "No", "hi": "नहीं", "es": "No", "fr": "Non", "de": "Nein", "ja": "いいえ", "ar": "لا", "zh-CN": "不"},
    "ok": {
        "en": "OK",
        "hi": "ठीक है",
        "es": "Está bien",
        "fr": "D'accord",
        "de": "In Ordnung",
        "ja": "オッケー",
        "ar": "حسناً",
        "zh-CN": "好的",
    },
    "good": {
        "en": "Good",
        "hi": "अच्छा",
        "es": "Bueno",
        "fr": "Bien",
        "de": "Gut",
        "ja": "良い",
        "ar": "جيد",
        "zh-CN": "好",
    },
    "bad": {
        "en": "Bad",
        "hi": "बुरा",
        "es": "Malo",
        "fr": "Mauvais",
        "de": "Schlecht",
        "ja": "悪い",
        "ar": "سيئ",
        "zh-CN": "坏",
    },
    "peace": {
        "en": "Peace",
        "hi": "शांति",
        "es": "Paz",
        "fr": "Paix",
        "de": "Frieden",
        "ja": "平和",
        "ar": "سلام",
        "zh-CN": "和平",
    },
    "stop": {
        "en": "Stop",
        "hi": "रुको",
        "es": "Detener",
        "fr": "Arrêter",
        "de": "Stopp",
        "ja": "止まれ",
        "ar": "توقف",
        "zh-CN": "停止",
    },
    "help": {
        "en": "Help",
        "hi": "मदद",
        "es": "Ayuda",
        "fr": "Aide",
        "de": "Hilfe",
        "ja": "助けて",
        "ar": "مساعدة",
        "zh-CN": "帮助",
    },
    "namaste": {
        "en": "Namaste",
        "hi": "नमस्ते",
        "es": "Namasté",
        "fr": "Namasté",
        "de": "Namaste",
        "ja": "ナマステ",
        "ar": "ناماستي",
        "zh-CN": "合十礼",
    },
    "call me": {
        "en": "Call me",
        "hi": "मुझे कॉल करें",
        "es": "Llámame",
        "fr": "Appelle-moi",
        "de": "Ruf mich an",
        "ja": "電話して",
        "ar": "اتصل بي",
        "zh-CN": "打给我",
    },
    "one": {"en": "One", "hi": "एक", "es": "Uno", "fr": "Un", "de": "Eins", "ja": "一", "ar": "واحد", "zh-CN": "一"},
    "three": {
        "en": "Three",
        "hi": "तीन",
        "es": "Tres",
        "fr": "Trois",
        "de": "Drei",
        "ja": "三",
        "ar": "ثلاثة",
        "zh-CN": "三",
    },
    "four": {
        "en": "Four",
        "hi": "चार",
        "es": "Cuatro",
        "fr": "Quatre",
        "de": "Vier",
        "ja": "四",
        "ar": "أربعة",
        "zh-CN": "四",
    },
    "five": {
        "en": "Five",
        "hi": "पाँच",
        "es": "Cinco",
        "fr": "Cinq",
        "de": "Fünf",
        "ja": "五",
        "ar": "خمسة",
        "zh-CN": "五",
    },
    "goodbye": {
        "en": "Goodbye",
        "hi": "अलविदा",
        "es": "Adiós",
        "fr": "Au revoir",
        "de": "Auf Wiedersehen",
        "ja": "さようなら",
        "ar": "مع السلامة",
        "zh-CN": "再见",
    },
    "water": {
        "en": "Water",
        "hi": "पानी",
        "es": "Agua",
        "fr": "Eau",
        "de": "Wasser",
        "ja": "水",
        "ar": "ماء",
        "zh-CN": "水",
    },
    "food": {
        "en": "Food",
        "hi": "खाना",
        "es": "Comida",
        "fr": "Nourriture",
        "de": "Essen",
        "ja": "食べ物",
        "ar": "طعام",
        "zh-CN": "食物",
    },
    "friend": {
        "en": "Friend",
        "hi": "दोस्त",
        "es": "Amigo",
        "fr": "Ami",
        "de": "Freund",
        "ja": "友達",
        "ar": "صديق",
        "zh-CN": "朋友",
    },
    "family": {
        "en": "Family",
        "hi": "परिवार",
        "es": "Familia",
        "fr": "Famille",
        "de": "Familie",
        "ja": "家族",
        "ar": "عائلة",
        "zh-CN": "家庭",
    },
    "home": {
        "en": "Home",
        "hi": "घर",
        "es": "Casa",
        "fr": "Maison",
        "de": "Zuhause",
        "ja": "家",
        "ar": "منزل",
        "zh-CN": "家",
    },
    "work": {
        "en": "Work",
        "hi": "काम",
        "es": "Trabajo",
        "fr": "Travail",
        "de": "Arbeit",
        "ja": "仕事",
        "ar": "عمل",
        "zh-CN": "工作",
    },
    "happy": {
        "en": "Happy",
        "hi": "खुश",
        "es": "Feliz",
        "fr": "Heureux",
        "de": "Glücklich",
        "ja": "幸せ",
        "ar": "سعيد",
        "zh-CN": "开心",
    },
    "sad": {
        "en": "Sad",
        "hi": "उदास",
        "es": "Triste",
        "fr": "Triste",
        "de": "Traurig",
        "ja": "悲しい",
        "ar": "حزين",
        "zh-CN": "难过",
    },
    "more": {
        "en": "More",
        "hi": "और",
        "es": "Más",
        "fr": "Plus",
        "de": "Mehr",
        "ja": "もっと",
        "ar": "المزيد",
        "zh-CN": "更多",
    },
}


class MultilingualTranslator:
    """Translate text into multiple languages with zero-latency offline phrases + async web fallback."""

    COOLDOWN_SECONDS = 60

    def __init__(
        self,
        target_languages: list[str] | None = None,
        cache_maxsize: int = 1000,
    ) -> None:
        self.target_languages: list[str] = target_languages or [
            "hi",
            "es",
            "fr",
            "de",
            "ja",
            "ar",
        ]
        self._cache = _LRUCache(maxsize=cache_maxsize)
        self._pending: set[str] = set()
        self._pending_lock = threading.Lock()
        self._translator_available = True
        # After a failure (e.g. a free service rate-limits us), stop asking that
        # service for a while instead of hammering it; the next one is tried.
        self._cooldown: dict[str, float] = {"google": 0.0, "mymemory": 0.0}
        # Bounded pool so a burst of new words can't spawn unbounded threads.
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="echo-translate")

        try:
            from deep_translator import GoogleTranslator  # noqa: F401
        except ImportError:
            logger.warning("deep_translator is not installed. Only the offline phrases will be translated.")
            self._translator_available = False

    def translate(
        self,
        text: str,
        source: str = "en",
        non_blocking: bool = True,
        target_languages: list[str] | None = None,
    ) -> dict[str, str]:
        """Translate *text* to *target_languages* (default: the configured list).

        When ``non_blocking=True`` (default for real-time video), uncached
        online lookups are dispatched asynchronously so the frame loop
        never stalls.

        A language whose translation isn't available (still being fetched,
        or every service failed) maps to ``""``: callers show that it is
        untranslated rather than passing the English off as a translation.
        """
        targets = list(target_languages) if target_languages else list(self.target_languages)
        if not text or not text.strip():
            return {lang: "" for lang in targets}

        norm = text.strip().lower().replace("_", " ")
        offline_entry = _OFFLINE_PHRASES.get(norm)

        results: dict[str, str] = {}
        for lang in targets:
            if offline_entry and lang in offline_entry:
                results[lang] = offline_entry[lang]
            elif lang == source:
                results[lang] = text
            else:
                results[lang] = self._translate_single(text, source, lang, non_blocking=non_blocking)
        return results

    def translate_batch(
        self,
        texts: list[str],
        source: str = "en",
        non_blocking: bool = False,
    ) -> list[dict[str, str]]:
        return [self.translate(t, source=source, non_blocking=non_blocking) for t in texts]

    @staticmethod
    def get_supported_languages() -> list[dict[str, str]]:
        try:
            from deep_translator import GoogleTranslator

            langs = GoogleTranslator().get_supported_languages(as_dict=True)
            return [{"code": code, "name": name} for name, code in langs.items()]
        except Exception:
            return [{"code": code, "name": name} for code, name in _LANGUAGE_NAMES.items()]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _translate_single(
        self,
        text: str,
        source: str,
        target: str,
        *,
        non_blocking: bool = True,
    ) -> str:
        cache_key = f"{source}:{target}:{text}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        if not self._translator_available or not self._providers_ready():
            return ""

        if non_blocking:
            self._warm_async(text, source, target, cache_key)
            return ""

        return self._fetch_and_cache(text, source, target, cache_key)

    def _warm_async(self, text: str, source: str, target: str, cache_key: str) -> None:
        with self._pending_lock:
            if cache_key in self._pending:
                return
            self._pending.add(cache_key)

        def _worker() -> None:
            try:
                self._fetch_and_cache(text, source, target, cache_key)
            finally:
                with self._pending_lock:
                    self._pending.discard(cache_key)

        self._executor.submit(_worker)

    # Free online services, tried in order. Google's free endpoint rate-limits
    # shared server IPs (e.g. Hugging Face Spaces), so MyMemory backs it up.
    _MYMEMORY_CODES = {
        "ar": "ar-SA",
        "de": "de-DE",
        "en": "en-GB",
        "es": "es-ES",
        "fr": "fr-FR",
        "it": "it-IT",
        "nl": "nl-NL",
        "pt": "pt-PT",
        "ta": "ta-IN",
        "zh-CN": "zh-CN",
        "zh-TW": "zh-TW",
    }

    def _providers_ready(self) -> bool:
        now = time.monotonic()
        return any(now >= until for until in self._cooldown.values())

    def _mymemory_code(self, lang: str) -> str | None:
        if lang in self._MYMEMORY_CODES:
            return self._MYMEMORY_CODES[lang]
        try:
            from deep_translator.constants import MY_MEMORY_LANGUAGES_TO_CODES
        except ImportError:
            return None
        return next((c for c in MY_MEMORY_LANGUAGES_TO_CODES.values() if c.split("-")[0].lower() == lang), None)

    def _online(self, provider: str, text: str, source: str, target: str) -> str | None:
        if provider == "google":
            from deep_translator import GoogleTranslator

            return GoogleTranslator(source=source, target=target).translate(text)
        src, dst = self._mymemory_code(source), self._mymemory_code(target)
        if not src or not dst:
            return None
        return self._mymemory(text, src, dst)

    @staticmethod
    def _mymemory(text: str, src: str, dst: str) -> str | None:
        """MyMemory, keeping only translations of exactly this sentence.

        Its top answer can be a crowd translation of a *different* sentence
        ("Where is market?" -> "I want to go to the market"), so: its machine
        translation of this exact sentence, else a human one of this exact sentence.
        """
        import re

        import requests

        r = requests.get(
            "https://api.mymemory.translated.net/get", params={"q": text, "langpair": f"{src}|{dst}"}, timeout=8
        )
        r.raise_for_status()
        data = r.json()
        if str(data.get("responseStatus")) not in ("200", "None"):
            raise RuntimeError(f"MyMemory status {data.get('responseStatus')}")

        def norm(t: str) -> str:
            return re.sub(r"[^\w\s]", "", str(t).lower()).split().__str__()

        want = norm(text)
        matches = data.get("matches") or []
        exact = [
            m
            for m in matches
            if norm(m.get("segment", "")) == want
            and m.get("created-by") != "MT!"
            and float(m.get("match") or 0) >= 0.98
        ]
        machine = [m for m in matches if m.get("created-by") == "MT!" and norm(m.get("segment", "")) == want]
        # Crowd answers for the same sentence sometimes add words ("Pero, ..." = "But, ..."): take the shortest.
        exact.sort(key=lambda m: len(str(m.get("translation", "")).split()))
        best = (machine or exact or [None])[0]
        return str(best["translation"]).strip() if best and best.get("translation") else None

    def _fetch_and_cache(self, text: str, source: str, target: str, cache_key: str) -> str:
        for provider in ("google", "mymemory"):
            if time.monotonic() < self._cooldown[provider]:
                continue
            try:
                translated = self._online(provider, text, source, target)
            except Exception as exc:
                self._cooldown[provider] = time.monotonic() + self.COOLDOWN_SECONDS
                logger.warning(
                    "Online translation via %s unavailable for %ds (%s→%s): %s",
                    provider,
                    self.COOLDOWN_SECONDS,
                    source,
                    target,
                    type(exc).__name__,
                )
                continue
            if translated and translated.strip() and translated.strip() != text.strip():
                self._cache.put(cache_key, translated)
                return translated
        return ""
