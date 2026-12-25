#!/usr/bin/env python
"""How well does a sign model hold up for a new person on a new camera?

Scores an ONNX sign model on the dataset's test clips twice: as recorded, and
with the same repeatable "new person + new camera" changes training uses
(camera angle and distance, hand size, hand position, finger habits, uneven
speed, tracker dropouts).  The second number is the one that predicts how
Echo does for someone it has never seen, on their own webcam.

    python scripts/robustness_check.py --dataset include --model models/isl_signs.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_sequence import augment_frames  # noqa: E402

from echo.pipeline.sequence import SequenceModel, clip_features  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    m = SequenceModel(args.model)
    d = np.load(f"data/datasets/{args.dataset}.npz")
    fr, off, lab, split, asp = d["frames"], d["offsets"], d["labels"], d["split"], d["aspect"]
    test = np.where(split == "test")[0]
    if args.limit and len(test) > args.limit:
        test = np.random.default_rng(0).choice(test, args.limit, replace=False)
    index = {w: i for i, w in enumerate(m.labels)}
    for name, shifted in (("as recorded", False), ("new person + new camera", True)):
        X, Y = [], []
        for i in test:
            if str(lab[i]) not in index:
                continue
            clip = fr[off[i] : off[i + 1]].astype(np.float32)
            a = float(asp[i])
            if shifted:
                clip = augment_frames(clip, a, np.random.default_rng(1_000 + int(i)), strength=1.0)
            f = clip_features(clip, a, use_face=m.use_face)
            if f is None:
                continue
            X.append(f)
            Y.append(index[str(lab[i])])
        P = np.concatenate([m.predict_proba(np.stack(X[k : k + 256])) for k in range(0, len(X), 256)])
        Y = np.array(Y)
        top1 = float((P.argmax(1) == Y).mean())
        sure = P.max(1) >= 0.7
        prec = float((P.argmax(1)[sure] == Y[sure]).mean()) if sure.any() else 0.0
        print(f"{name:>24}: top-1 {top1:.4f}   confident (>=0.7) on {sure.mean():.0%}, right {prec:.4f} of those")
    return 0


if __name__ == "__main__":
    sys.exit(main())
