#!/usr/bin/env python
"""Give ISL-CSLTR a fair train/test split (signers and sentences held out).

ISL-CSLTR doesn't say which of its 7 signers made each video, so signers are
approximated by grouping videos with the same camera set-up and body
measurements (each recording session = one signer).  Two groups are held out
as unseen people, and 20 whole sentences are held out as unseen sentences:

    test_known_sentences  unseen people signing sentences seen in training
    test_new_sentences    unseen people signing sentences never seen
    train                 everything else (except unseen sentences by anyone)

    python scripts/split_isl_csltr.py
"""

from __future__ import annotations

import collections
import sys

import numpy as np

PATH = "data/datasets/isl-csltr.npz"


def kmeans(X: np.ndarray, k: int, seed: int = 0, it: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
    return lab


def main() -> int:
    d = dict(np.load(PATH))
    o, a = d["offsets"], d["aspect"]
    feats = []
    for i in range(len(a)):
        fr = d["frames"][o[i] : o[i + 1]].astype(np.float32)
        pose = fr[:, 126:159].reshape(-1, 11, 3)
        ok = np.all(pose[:, [0, 5, 6], :2].reshape(len(fr), -1) != 0, 1)
        P = pose[ok] if ok.any() else pose
        feats.append(
            [
                a[i],
                np.median(np.abs(P[:, 5, 0] - P[:, 6, 0])),
                np.median(P[:, 0, 0]),
                np.median(P[:, 0, 1]),
                np.median((P[:, 5, 1] + P[:, 6, 1]) / 2),
            ]
        )
    F = np.array(feats)
    group = kmeans((F - F.mean(0)) / (F.std(0) + 1e-6), 7)
    sizes = collections.Counter(group.tolist())
    # Hold out the two groups closest to 1/7 of the videos (most likely one signer each).
    target = len(a) / 7
    held_people = sorted(sizes, key=lambda g: abs(sizes[g] - target))[:2]
    sentences = sorted(set(d["sentence"].tolist()))
    rng = np.random.default_rng(1)
    gloss_of = {s: g for s, g in zip(d["sentence"].tolist(), d["gloss"].tolist())}
    # Unseen sentences: only ones whose words all occur in other sentences (so they can be learned).
    counts = collections.Counter(w for s in sentences for w in set(gloss_of[s].split()))
    candidates = [s for s in sentences if all(counts[w] >= 2 for w in gloss_of[s].split())]
    held_sent = set(rng.permutation(candidates)[:20].tolist())
    split = []
    for g, s in zip(group.tolist(), d["sentence"].tolist()):
        if g in held_people:
            split.append("test_new_sentences" if s in held_sent else "test_known_sentences")
        else:
            split.append("unused" if s in held_sent else "train")
    d["signer"] = np.array([f"group{g}" for g in group])
    d["split"] = np.array(split)
    np.savez(PATH, **d)
    print("signer groups:", dict(sizes), "held out:", held_people)
    print("split:", dict(collections.Counter(split)))
    print(f"{len(held_sent)} unseen sentences, e.g. {sorted(held_sent)[:4]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
