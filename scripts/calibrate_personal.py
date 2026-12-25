#!/usr/bin/env python
"""Choose the similarity a personal (taught) sign needs before Echo says it.

Simulates people teaching Echo: for a held-out signer (ASL Signs has signer
ids), some words get a few recorded examples; the signer's other clips are
then matched.  Reports, per threshold, how often a taught word is recognised
from its examples (recall) and how often a match is wrong (including clips of
words that were never taught).

    python scripts/calibrate_personal.py --dataset asl-signs --model models/asl_signs.onnx
    python scripts/calibrate_personal.py --dataset include --model models/isl_signs.onnx
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.pipeline.personal import PersonalSigns  # noqa: E402
from echo.pipeline.sequence import SequenceModel, clip_features  # noqa: E402


def embed(model, clips, aspects):
    feats, keep = [], []
    for k, (c, a) in enumerate(zip(clips, aspects)):
        f = clip_features(c, a, use_face=model.use_face)
        if f is not None:
            feats.append(f)
            keep.append(k)
    out = np.zeros((len(clips), 0), dtype=np.float32)
    if feats:
        e = np.concatenate([model.predict(np.stack(feats[i : i + 256]))[1] for i in range(0, len(feats), 256)])
        out = np.full((len(clips), e.shape[1]), np.nan, dtype=np.float32)
        out[keep] = e
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--taught", type=int, default=30, help="words each simulated person teaches")
    ap.add_argument("--examples", type=int, default=3, help="recorded examples per taught word")
    ap.add_argument("--people", type=int, default=5)
    args = ap.parse_args()

    model = SequenceModel(args.model)
    if not model.has_embedding:
        raise SystemExit("this model has no embedding output; re-export it with scripts/export_sign_model.py")
    d = np.load(f"data/datasets/{args.dataset}.npz")
    fr, off, lab, split, asp, signer = d["frames"], d["offsets"], d["labels"], d["split"], d["aspect"], d["signer"]
    rng = np.random.default_rng(0)
    test = np.where(split == "test")[0]
    # "People": real held-out signers when known, else random halves of the test set.
    people = sorted(set(signer[test].tolist()) - {""})
    groups = (
        [test[signer[test] == p] for p in people[: args.people]]
        if people
        else [rng.permutation(test) for _ in range(args.people)]
    )

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]
    stats = {t: defaultdict(int) for t in thresholds}
    for g in groups:
        by_word = defaultdict(list)
        for i in g:
            by_word[str(lab[i])].append(int(i))
        candidates = [w for w, v in by_word.items() if len(v) > args.examples and w != "__spelling__"]
        if not candidates:
            continue
        taught = set(rng.choice(candidates, size=min(args.taught, len(candidates)), replace=False).tolist())
        ex_idx, q_idx = [], []
        for w, v in by_word.items():
            v = list(rng.permutation(v))
            if w in taught:
                ex_idx += v[: args.examples]
                q_idx += v[args.examples :]
            else:
                q_idx += v[:2]
        clip = lambda i: fr[off[i] : off[i + 1]].astype(np.float32)  # noqa: E731
        ex_e = embed(model, [clip(i) for i in ex_idx], [float(asp[i]) for i in ex_idx])
        q_e = embed(model, [clip(i) for i in q_idx], [float(asp[i]) for i in q_idx])
        ok = ~np.isnan(ex_e).any(axis=1)
        ps = PersonalSigns()
        ps._labels = {"x": [str(lab[i]) for i, k in zip(ex_idx, ok) if k]}
        ps._emb = {"x": ex_e[ok]}
        for t in thresholds:
            s = stats[t]
            for i, e in zip(q_idx, q_e):
                if np.isnan(e).any():
                    continue
                m = ps.match("x", e, similarity=t)
                truth = str(lab[i])
                if truth in taught:
                    s["taught"] += 1
                    s["recognised"] += m is not None and m.label == truth
                    s["wrong_taught"] += m is not None and m.label != truth
                else:
                    s["untaught"] += 1
                    s["false_alarm"] += m is not None
    print(f"{len(groups)} simulated people, {args.taught} taught words each, {args.examples} examples per word\n")
    print("similarity  taught word recognised  wrong taught word  untaught clip matched")
    for t in thresholds:
        s = stats[t]
        print(
            f"   {t:.2f}          {s['recognised'] / max(1, s['taught']):6.1%}"
            f"               {s['wrong_taught'] / max(1, s['taught']):6.1%}"
            f"              {s['false_alarm'] / max(1, s['untaught']):6.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
