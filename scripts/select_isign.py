#!/usr/bin/env python
"""Choose which iSign sentence videos to track first (the ones that teach Echo the most).

iSign (IIT Kanpur, ACL 2024; CC BY-NC-SA 4.0) has 127k ISL sentence videos with
English text.  Tracking all of them takes ~1.5 days, so first: short sentences
(2-12 words) that contain words Echo's ISL reader already knows, balanced so
every known word gets up to ``--per-word`` sentences (rare words first), plus
every sentence with 2+ known words.  The rest can follow later.

Writes ``data/research/isign_priority.json`` ({uid: text}).

    python -I scripts/select_isign.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = set(
    [
        "the",
        "a",
        "an",
        "to",
        "in",
        "of",
        "that",
        "on",
        "it",
        "this",
        "he",
        "she",
        "they",
        "you",
        "have",
        "be",
        "with",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "for",
        "at",
        "by",
        "as",
        "from",
        "i",
        "we",
        "his",
        "her",
        "their",
        "its",
        "my",
        "your",
        "our",
        "me",
        "him",
        "them",
        "us",
        "do",
        "does",
        "did",
        "not",
        "no",
        "so",
        "but",
        "if",
        "then",
        "there",
        "here",
        "what",
        "which",
        "who",
        "when",
        "where",
        "how",
        "why",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "must",
        "has",
        "had",
        "been",
        "being",
        "am",
    ]
)


def known_words() -> set[str]:
    voc = set()
    for f in ("isl_signs.json", "isl_continuous.json"):
        for w in json.loads((ROOT / "models" / f).read_text(encoding="utf-8"))["labels"]:
            if not w.startswith("__"):
                voc.add(re.sub(r"[^a-z ]", " ", w.lower().replace("_", " ")).strip())
    return {v for v in voc if " " not in v and v not in STOP}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data/datasets/isign/iSign_v1.1.csv"))
    ap.add_argument("--per-word", type=int, default=120)
    ap.add_argument("--out", default=str(ROOT / "data/research/isign_priority.json"))
    args = ap.parse_args()

    content = known_words()
    rows = []
    with open(args.csv, encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    for r in csv_rows:
        toks = re.findall(r"[a-z]+", r["text"].lower())
        if 2 <= len(toks) <= 12:
            k = {t for t in toks if t in content}
            if k:
                rows.append((r["uid"], r["text"], k))
    avail = Counter(t for _, _, k in rows for t in k)
    chosen: dict[str, str] = {}
    got = Counter()
    for uid, text, k in rows:  # every sentence with 2+ known words
        if len(k) >= 2:
            chosen[uid] = text
            got.update(k)
    for uid, text, k in sorted(rows, key=lambda r: min(avail[t] for t in r[2])):  # rare words first
        if uid not in chosen and any(got[t] < args.per_word for t in k):
            chosen[uid] = text
            got.update(k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")
    print(
        f"{len(chosen):,} of {len(rows):,} candidate sentences chosen; known words covered "
        f"{sum(1 for t in content if got[t] > 0)}/{len(content)}, with 30+ sentences: "
        f"{sum(1 for t in content if got[t] >= 30)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
