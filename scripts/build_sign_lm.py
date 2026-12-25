#!/usr/bin/env python
"""Build sign context for the ISL continuous reader (``<folder>/isl_continuous_lm.json``).

A 3-gram over the reader's sign words, learned from the English text of
iSign's 118k ISL sentences (each sentence mapped to the signs Echo knows,
in order).  Sentences that are word-for-word ISL-CSLTR test sentences are
left out, so compare_isl_readers.py stays an honest test.

iSign is CC BY-NC-SA and must not be redistributed: only these counts are
kept, and the file is marked non-commercial.

    python scripts/build_sign_lm.py data/candidates/isl-ens --alpha 0.2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo.pipeline.ctc_lm import NGramLM  # noqa: E402

# Signs whose names aren't plain English words.
ALIASES = {
    "big_large": ["big", "large"],
    "small_little": ["small", "little"],
    "race_ethnicity": ["race", "ethnicity"],
    "store_or_shop": ["store", "shop"],
    "street_or_road": ["street", "road"],
    "you_plural": ["you all"],
    "ex_monsoon": ["monsoon"],
    "t_shirt": ["t shirt", "tshirt"],
    "cell_phone": ["cell phone", "phone", "mobile"],
}


def sign_mapper(labels: list[str]):
    phrase: dict[tuple[str, ...], str] = {}
    for lab in labels:
        for surf in ALIASES.get(lab, [lab.replace("_", " ")]):
            phrase[tuple(surf.split())] = lab

    def to_signs(text: str) -> list[str]:
        words = re.findall(r"[a-z]+", text.lower().replace("n't", " not").replace("'", " "))
        out, i = [], 0
        while i < len(words):
            for n in (3, 2, 1):
                w = tuple(words[i : i + n])
                if len(w) < n:
                    continue
                lab = phrase.get(w)
                if lab is None and n == 1 and w[0].endswith("s"):  # plurals: "books" -> book
                    lab = phrase.get((w[0][:-1],)) or (phrase.get((w[0][:-2],)) if w[0].endswith("es") else None)
                if lab:
                    out.append(lab)
                    i += n
                    break
            else:
                i += 1
        return out

    return to_signs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder holding isl_continuous.json (labels); the LM is written there")
    ap.add_argument("--alpha", type=float, default=0.2, help="context weight (tuned on CSLTR 'unused' videos)")
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--isign", default=str(ROOT / "data/datasets/isign/iSign_v1.1.csv"))
    ap.add_argument("--csltr", default=str(ROOT / "data/datasets/isl-csltr.npz"))
    args = ap.parse_args()

    folder = Path(args.folder)
    labels = json.loads((folder / "isl_continuous.json").read_text(encoding="utf-8"))["labels"]
    to_signs = sign_mapper(labels)
    d = np.load(args.csltr)
    norm = lambda t: re.sub(r"[^a-z ]", "", str(t).lower()).strip()  # noqa: E731
    test_text = {norm(s) for s, sp in zip(d["sentence"], d["split"]) if str(sp).startswith("test")}

    seqs, skipped = [], 0
    with open(args.isign, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if norm(row["text"]) in test_text:
                skipped += 1
                continue
            signs = to_signs(row["text"])
            if signs:
                seqs.append(signs)
    lm = NGramLM.train(seqs, args.order, labels)
    out = folder / "isl_continuous_lm.json"
    lm.to_json(
        out,
        alpha=args.alpha,
        beta=0.0,
        beam=8,
        sources=f"English text of {len(seqs):,} iSign sentences (CC BY-NC-SA), mapped to Echo's ISL signs",
        non_commercial=True,
        non_commercial_reason="learned from iSign (CC BY-NC-SA)",
        left_out_test_sentences=skipped,
    )
    print(
        f"{len(seqs):,} iSign sentences ({skipped} test sentences left out) -> {out} "
        f"({out.stat().st_size / 1e6:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
