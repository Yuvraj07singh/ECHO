"""
echo.pipeline.sentences — from single signs to sentences
========================================================

Sign languages don't follow English word order: ASL ``YOUR NAME WHAT``
means "What is your name?", and the question itself is often only on the
face.  Echo collects the signs a person makes into one utterance (it ends
when they pause), then writes it as an English sentence:

* :func:`compose` — built-in rules: joins the words, merges fingerspelled
  letters into names, moves a wh-sign to the front, adds "?" when the face
  asked a question.  Always available, runs locally.
* :class:`SentenceRewriter` — optional: Claude rewrites the signed words as
  natural English.  It sends the *recognised words* (never video or
  landmarks) to Anthropic, so it is off unless the operator turns it on
  (``ECHO_AI_SENTENCES=1`` and Anthropic credentials).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

from echo.pipeline.expression import WH_SIGNS

__all__ = ["SentenceBuilder", "compose", "SentenceRewriter"]

logger = logging.getLogger(__name__)

# A pause this long (no new sign, hands not mid-sign) ends the sentence.
SENTENCE_PAUSE_SECONDS = 1.6
MAX_WORDS = 24

_PRONOUNS = {"i": "I", "me": "I", "my": "my", "you": "you", "your": "your"}
_POSSESSIVES = {"my", "your", "his", "her", "our", "their"}


def _word(sign: str) -> str:
    return sign.replace("_", " ").strip()


def _is_letter(sign: str) -> bool:
    return len(sign) == 1 and sign.isalpha()


def compose(words: list[dict[str, Any]], tail: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Rule-based English for a list of ``{"sign", "expression"}`` entries.

    ``tail`` is the face while the signer kept signing after their last
    recognised word (a sign Echo didn't catch can still carry the question).
    """
    tokens: list[str] = []
    spelled = ""
    for w in words:
        s = str(w.get("sign", ""))
        if w.get("kind") == "spelled":  # a fingerspelled name / word
            if spelled:
                tokens.append(spelled.capitalize() if len(spelled) > 1 else spelled)
                spelled = ""
            tokens.append(s.title() if re.fullmatch(r"[a-z ]+", s) else s)
            continue
        if w.get("kind") == "letter" or _is_letter(s):
            spelled += s.upper()
            continue
        if spelled:
            tokens.append(spelled.capitalize() if len(spelled) > 1 else spelled)
            spelled = ""
        tokens.append(_word(s))
    if spelled:
        tokens.append(spelled.capitalize() if len(spelled) > 1 else spelled)

    exprs = [w.get("expression") or {} for w in words] + ([tail] if tail else [])
    question = None
    if any(e.get("question") == "wh" for e in exprs) or (
        any(str(w.get("sign")) in WH_SIGNS for w in words)
        and any(e.get("question") for e in exprs)
    ):
        question = "wh"
    elif any(e.get("question") == "yesno" for e in exprs[-3:]):
        question = "yesno"  # brows up near the end: asking
    moods = [e.get("mood") for e in exprs if e.get("mood")]
    mood = max(set(moods), key=moods.count) if moods else None

    # ASL/ISL often put the wh-sign last ("YOUR NAME WHAT"): English wants it first.
    lowered = [t.lower() for t in tokens]
    wh_at = [i for i, t in enumerate(lowered) if t.replace(" ", "_") in WH_SIGNS]
    if wh_at and wh_at[-1] == len(tokens) - 1 and len(tokens) > 1:
        wh = tokens.pop()
        tokens.insert(0, wh)
        lowered = [t.lower() for t in tokens]
        if len(tokens) > 1 and lowered[1] in _POSSESSIVES:
            tokens.insert(1, "is")  # "what your name" -> "what is your name"
        question = question or "wh"

    tokens = [_PRONOUNS.get(t.lower(), t) for t in tokens]
    text = " ".join(t for t in tokens if t)
    text = re.sub(r"\s+", " ", text).strip()
    if text:
        text = text[0].upper() + text[1:]
        text += "?" if question else ("!" if mood in ("surprised", "happy", "angry") else ".")
    return {"text": text, "question": question, "mood": mood}


class SentenceBuilder:
    """Collects one signer's words; hands back a sentence when they pause."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.words: list[dict[str, Any]] = []
        self._last_word_at = 0.0
        self._full = False
        self._tail: Optional[dict[str, Any]] = None
        self._count = 0

    def add(self, sign: str, expression: Optional[dict[str, Any]], now: float, kind: str = "sign") -> None:
        self.words.append({"sign": sign, "expression": expression, "kind": kind})
        self._tail = None
        self._last_word_at = now
        if len(self.words) >= MAX_WORDS:
            self._full = True  # finish on the next idle frame

    def set_tail(self, expression: Optional[dict[str, Any]]) -> None:
        """The face during signing that came after the last recognised word."""
        if self.words and expression:
            self._tail = expression

    def retract(self, sign: str) -> None:
        """Withdraw the last word (it was the start of a longer sign)."""
        if self.words and self.words[-1]["sign"] == sign:
            self.words.pop()

    def due(self, now: float, busy: bool) -> bool:
        """True once the signer has paused long enough after their last word.

        The pause counts from when they last *signed*, not from when the
        last word was said (a word is often said early in a long sign).
        """
        if busy:
            self._last_word_at = max(self._last_word_at, now)
            return False
        return bool(self.words) and (self._full or now - self._last_word_at >= SENTENCE_PAUSE_SECONDS)

    def finish(self) -> dict[str, Any]:
        self._count += 1
        words, self.words, self._full = self.words, [], False
        tail, self._tail = self._tail, None
        out = compose(words, tail)
        out.update(id=self._count, words=[w["sign"] for w in words], source="rules")
        return out


_SYSTEM = (
    "You turn sign-language glosses into one natural English sentence for a live "
    "sign-language interpreter app. The input lists the signs a Deaf person just made, "
    "in signing order, with notes from their face (question, mood). Sign languages "
    "drop small words and use their own order, so write what the signer most likely "
    "meant, in plain spoken English. Fingerspelled names are given in capitals. Do not "
    "add facts or opinions that aren't in the signs. Reply with the sentence only."
)


class SentenceRewriter:
    """Optional: Claude rewrites the signed words as a natural sentence.

    Enabled only when ``ECHO_AI_SENTENCES=1`` and the ``anthropic`` package
    can find credentials.  Sends only the recognised words.
    """

    MODEL = "claude-opus-5-5"

    def __init__(self) -> None:
        self._client = None
        self.enabled = os.environ.get("ECHO_AI_SENTENCES", "").strip() in ("1", "true", "yes")
        if not self.enabled:
            return
        try:
            import anthropic

            self._client = anthropic.AsyncAnthropic(timeout=15.0, max_retries=1)
        except Exception as exc:  # package missing or no credentials
            logger.warning("AI sentences disabled: %s", exc)
            self.enabled = False

    async def rewrite(self, sentence: dict[str, Any], language: str) -> Optional[str]:
        if not self.enabled or self._client is None or not sentence.get("words"):
            return None
        import anthropic

        lang = {"asl": "American Sign Language", "isl": "Indian Sign Language"}.get(language, language)
        notes = []
        if sentence.get("question") == "yesno":
            notes.append("eyebrows raised: a yes/no question")
        elif sentence.get("question") == "wh":
            notes.append("a wh-question (what/where/who/why/how)")
        if sentence.get("mood"):
            notes.append(f"face looks {sentence['mood']}")
        prompt = (
            f"Language: {lang}\n"
            f"Signs: {' '.join(str(w).upper() for w in sentence['words'])}\n"
            f"Face: {'; '.join(notes) or 'neutral'}\n"
            f"Word-by-word draft: {sentence.get('text', '')}"
        )
        try:
            resp = await self._client.beta.messages.create(
                model=self.MODEL,
                max_tokens=1024,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIConnectionError:
            logger.warning("AI sentence rewrite: network error")
            return None
        except anthropic.APIStatusError as exc:
            logger.warning("AI sentence rewrite failed (%s)", exc.status_code)
            return None
        if resp.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text[:300] or None
