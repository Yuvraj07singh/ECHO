#!/usr/bin/env python
"""Turn community recordings into a training set (the data flywheel).

Every recording made on /contribute is saved with an automatic quality check
(echo/data/quality.py).  This script gathers the recordings that

* were shared under CC BY 4.0 (``shared: true``), unless --include-private,
* passed the quality check (``quality.ok``), or score well when re-checked, and
* are signs the current model already knows (matched loosely: "Thank you",
  "thank_you" and "thankyou" are the same sign),

and writes ``data/datasets/community-<lang>.npz`` in the same format as the
other datasets.  Test clips come from contributors kept out of training, so
the score says how Echo does for *new* people.

    python scripts/build_community_dataset.py --language isl
    python scripts/train_sequence.py --dataset include --language isl \
        --extra data/datasets/community-isl.npz ...

--include-private also uses recordings that were NOT shared.  Only do that for
a model that stays on this computer; never publish a model trained on them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.data.quality import assess  # noqa: E402
from echo.pipeline.sequence import active_span  # noqa: E402


def vocab_key(label: str) -> str:
    return "".join(ch for ch in str(label).lower() if ch not in "_- ")


def is_test_person(person: str, test_share: float) -> bool:
    h = int(hashlib.sha256(person.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) / 1000.0 < test_share


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--source", default="data/custom", help="folder of approved recordings")
    ap.add_argument("--models", default="models", help="folder with <language>_signs.json (the vocabulary)")
    ap.add_argument("--out", default="", help="default data/datasets/community-<language>.npz")
    ap.add_argument("--test-share", type=float, default=0.2, help="share of contributors held out for testing")
    ap.add_argument(
        "--include-private", action="store_true", help="also use recordings that were not shared (local models only)"
    )
    args = ap.parse_args()

    meta_path = Path(args.models) / f"{args.language}_signs.json"
    vocab = {vocab_key(w): w for w in json.loads(meta_path.read_text(encoding="utf-8"))["labels"]}
    out = Path(args.out or f"data/datasets/community-{args.language}.npz")

    skipped: Counter[str] = Counter()
    clips, labels, people, aspects = [], [], [], []
    for jp in sorted(Path(args.source).glob("*.json")):
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            skipped["unreadable"] += 1
            continue
        if str(meta.get("language", "asl")).lower() != args.language:
            continue
        if meta.get("shared") is not True and not args.include_private:
            skipped["not shared"] += 1
            continue
        label = vocab.get(vocab_key(meta.get("label", "")))
        if label is None:
            skipped["sign not in vocabulary"] += 1
            continue
        npy = Path(args.source) / Path(str(meta.get("npy_file", ""))).name
        if not npy.exists():
            skipped["missing landmarks"] += 1
            continue
        frames = np.load(npy, allow_pickle=False).astype(np.float32)
        if frames.ndim != 2 or frames.shape[1] != 189:
            skipped["wrong shape"] += 1
            continue
        aspect = float(meta.get("video_aspect") or 0.75)
        q = meta.get("quality") if isinstance(meta.get("quality"), dict) else assess(frames, aspect)
        if not q.get("ok"):
            skipped["failed quality check"] += 1
            continue
        span = active_span(frames)
        if span is None or span[1] - span[0] < 8:
            skipped["no sign found"] += 1
            continue
        clips.append(frames[span[0] : span[1]])
        labels.append(label)
        people.append(str(meta.get("contributor") or meta.get("contributor_id") or jp.stem))
        aspects.append(aspect)

    for why, n in skipped.most_common():
        print(f"skipped {n:4d}: {why}")
    if not clips:
        print('No usable recordings yet. Record some on /contribute ("Copy a sign").')
        return 1

    split = np.array(["test" if is_test_person(p, args.test_share) else "train" for p in people])
    if len(set(people)) < 2:
        split[:] = "train"  # one person can't be both trained on and held out
    lens = np.array([len(c) for c in clips])
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=np.concatenate(clips).astype(np.float16),
        offsets=offsets,
        labels=np.array(labels),
        signer=np.array(people),
        split=split,
        aspect=np.array(aspects, dtype=np.float32),
    )
    per = Counter(labels)
    print(
        f"Wrote {out}: {len(clips)} clips, {len(per)} signs, {len(set(people))} contributors, "
        f"{int((split == 'test').sum())} test clips"
    )
    print("most recorded:", ", ".join(f"{w} {n}" for w, n in per.most_common(8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
