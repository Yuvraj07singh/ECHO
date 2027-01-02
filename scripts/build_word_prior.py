#!/usr/bin/env python
"""How often each sign's word comes up in everyday talk (``models/word_prior.json``).

The sign models were trained with about as many examples of NAPKIN as of THANK YOU, so a half-clear
sign at the mouth comes out as either.  In a conversation THANK YOU is some thousand times likelier;
the live session adds ``weight * prior`` to each word's score before deciding.

Counts: FrequencyWords (hermitdave, CC BY-SA 4.0), from OpenSubtitles 2018, i.e. spoken English.
A label written as one word is split into its words first ("callonphone" -> call on phone) and
counts as its rarest one.

    python scripts/build_word_prior.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "data/datasets/word-frequency/en_50k.txt"
RARE = 60  # a word outside the list counts as this rare
COMMON = 200_000  # "it" and "to" are said all the time but hardly ever signed: no word counts for more


def split(word: str, counts: dict[str, int], total: float) -> list[str]:
    """The likeliest way to read a run of letters as words."""
    best: list[tuple[float, list[str]]] = [(0.0, [])]
    for end in range(1, len(word) + 1):
        options = []
        for start in range(max(0, end - 16), end):
            part = word[start:end]
            n = counts.get(part, 0)
            if len(part) == 1 and part not in "ai":
                n = 0
            cost = math.log(n / total) if n else -12.0 - 2.5 * len(part)
            options.append((best[start][0] + cost, best[start][1] + [part]))
        best.append(max(options))
    return best[-1][1]


def main() -> int:
    counts = {}
    for line in COUNTS.read_text(encoding="utf-8").splitlines():
        w, n = line.rsplit(" ", 1)
        counts[w] = int(n)
    total = float(sum(counts.values()))
    labels: set[str] = set()
    for lang in ("asl", "isl"):
        labels |= set(json.loads((ROOT / f"models/{lang}_signs.json").read_text(encoding="utf-8"))["labels"])
    prior = {}
    for label in sorted(labels):
        if label.startswith("<"):
            continue
        # "street_or_road": either name will do; "thank_you": one name of two words.
        names = label.split("_or_") if "_or_" in label else [label]
        score = 0.0
        for name in names:
            words = re.findall(r"[a-z]+", name.lower())
            words = [part for w in words for part in split(w, counts, total)]
            score = max(score, min((counts.get(w, RARE) for w in words), default=RARE))
        prior[label] = round(math.log10(min(max(score, RARE), COMMON)), 2)
    out = {
        "credit": "FrequencyWords (hermitdave on GitHub), OpenSubtitles 2018 counts, CC BY-SA 4.0",
        "about": "log10 of how often the word was said in 2018's film and television subtitles",
        "prior": prior,
    }
    (ROOT / "models/word_prior.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    top = sorted(prior, key=prior.get)
    print(f"{len(prior)} words; rarest {top[:12]}; commonest {top[-12:]}")
    print({w: prior.get(w) for w in ("thankyou", "sorry", "please", "napkin", "yawn", "callonphone", "color", "hello")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
