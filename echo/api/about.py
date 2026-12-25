"""Facts for the /about page, read from the installed models' own test results.

Every number shown to visitors comes from the ``.json`` written next to each
model when it was trained and evaluated, so the page stays honest after every
retrain instead of repeating figures from an old README.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _load(models_dir: Path, name: str) -> dict[str, Any]:
    try:
        return json.loads((models_dir / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _pct(x: Any) -> str | None:
    try:
        v = float(x) * 100
    except (TypeError, ValueError):
        return None
    # one decimal near the top so 98.5% never reads as "99%" and 99.6% never as "100%"
    return f"{v:.1f}%" if v >= 90 else f"{v:.0f}%"


def _signs(meta: dict[str, Any]) -> int:
    return len([w for w in meta.get("labels", []) if not str(w).startswith("__")])


def accuracy_rows(models_dir: Path) -> list[dict[str, str]]:
    """[{language, task, result, test}] for the models that are installed."""
    rows: list[dict[str, str]] = []

    def add(language: str, task: str, result: str | None, test: str) -> None:
        if result:
            rows.append({"language": language, "task": task, "result": result, "test": test})

    for lang, name in (("isl", "Indian Sign Language"), ("asl", "American Sign Language")):
        signs = _load(models_dir, f"{lang}_signs")
        if signs:
            seen = (
                "" if signs.get("test_is_unseen_signers") else " Some of these people were also in its training data."
            )
            add(
                name,
                f"One sign at a time ({_signs(signs):,} signs)",
                f"{_pct(signs.get('test_top1'))} right first guess, {_pct(signs.get('test_top5'))} in its top 5"
                if signs.get("test_top1") is not None
                else None,
                f"{signs.get('test_clips', 0):,} recorded test clips.{seen}",
            )

        cont = _load(models_dir, f"{lang}_continuous")
        real = cont.get("real_sentences_eval") or {}
        real = next(iter(real.values()), {}) if real else {}
        real = real.get("continuous_min_conf_0.7", {}) if real else {}
        if real:
            add(
                name,
                "Signs in a row, real signing",
                f"catches {_pct(real.get('known_words_caught'))} of the words it knows; "
                f"{_pct(real.get('said_words_in_sentence'))} of what it says is right",
                f"{real.get('videos', 0)} real sentence videos (ISL-CSLTR) from people it never saw. "
                "This is the closest test to using Echo yourself.",
            )
        fluent = (cont.get("fluent_eval") or {}).get("continuous_min_conf_0.7", {})
        if fluent:
            add(
                name,
                "Signs in a row, joined clips",
                f"whole sentence right {_pct(fluent.get('whole_sentence_right'))}; "
                f"{_pct(fluent.get('said_words_right'))} of what it says is right",
                f"{fluent.get('sentences', 0)} sentences made by joining recorded signs from people it never saw, "
                "read live frame by frame. Real signing flows more and is harder.",
            )
        elif cont.get("test_word_error_rate") is not None:
            add(
                name,
                "Signs in a row, joined clips",
                f"word error rate {_pct(cont.get('test_word_error_rate'))}",
                f"{cont.get('test_sentences', 0):,} sentences joined from recorded signs of people it never saw.",
            )

    spelling = _load(models_dir, "asl_spelling")
    lm = _load(models_dir, "asl_spelling_lm") if (models_dir / "asl_spelling_lm.json").exists() else {}
    if lm.get("test_char_accuracy") and lm.get("test_char_accuracy_greedy"):
        # With letter context (scripts/build_spelling_lm.py), before and after on the same people.
        add(
            "American Sign Language",
            "Fingerspelling",
            f"{_pct(lm['test_char_accuracy'])} of letters right (hands alone: {_pct(lm['test_char_accuracy_greedy'])})",
            f"{lm.get('test_phrases', 0):,} spelled phrases from people it never saw; "
            "letter context learned from other phrases.",
        )
    else:
        add(
            "American Sign Language",
            "Fingerspelling",
            f"{_pct(spelling.get('test_char_accuracy'))} of letters right"
            if spelling.get("test_char_accuracy")
            else None,
            f"{spelling.get('test_phrases', 0):,} spelled phrases from people it never saw.",
        )

    dictionary = _load(models_dir, "isl_dictionary")
    add(
        "Indian Sign Language",
        f"Dictionary guess ({dictionary.get('words', 0):,} words, one example each)",
        f"right word first {_pct(dictionary.get('one_shot_top1'))}, "
        f"in its top 10 {_pct(dictionary.get('one_shot_top10'))}"
        if dictionary.get("one_shot_top1")
        else None,
        f"{dictionary.get('test_clips', 0):,} CISLR clips from other signers. Only a hint, not a translation.",
    )

    hands = _load(models_dir, "handshape")
    add(
        "Both",
        "Still hand shapes (thumbs up, I love you, numbers)",
        f"{_pct(hands.get('test_accuracy'))} right" if hands.get("test_accuracy") else None,
        f"{hands.get('test_hands', 0):,} hands of {hands.get('test_people', 0):,} people it never saw (HaGRID).",
    )
    order = {"Indian Sign Language": 0, "American Sign Language": 1}
    return sorted(rows, key=lambda r: order.get(r["language"], 2))  # stable: keeps each language's order


def any_non_commercial(models_dir: Path) -> bool:
    return any(
        _load(models_dir, p.stem).get("non_commercial") for p in models_dir.glob("*.json") if not p.stem.endswith("_lm")
    )  # language models: big, and learned from text only


def page_context(config: dict[str, Any]) -> dict[str, Any]:
    models_dir = Path(config.get("paths", {}).get("model_dir", "models"))
    api = config.get("api", {})
    return {
        "accuracy": accuracy_rows(models_dir),
        "non_commercial": any_non_commercial(models_dir),
        "collector_enabled": bool(api.get("enable_collector", True)),
        "server_tracking": int(api.get("max_server_tracking", 4)) > 0,
        "ai_sentences": os.environ.get("ECHO_AI_SENTENCES", "").strip().lower() in ("1", "true", "yes"),
        "recording": os.environ.get("ECHO_RECORD_SESSIONS", "").strip() == "1",
        "contact_email": os.environ.get("ECHO_CONTACT_EMAIL", "").strip(),
        "source_url": os.environ.get("ECHO_SOURCE_URL", "").strip(),
        "public": os.environ.get("ECHO_PUBLIC") == "1",
        "hosting": os.environ.get("ECHO_HOSTING", "").strip(),
    }
