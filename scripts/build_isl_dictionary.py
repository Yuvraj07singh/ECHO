#!/usr/bin/env python
"""ISL dictionary suggestions: thousands of words from one example each (CISLR).

Most CISLR words have a single video, which is too few to train a classifier.
Instead every clip is turned into the live ISL sign model's "fingerprint"
(embedding); a new sign is matched to the closest fingerprints and shown as
"maybe: X / Y / Z".

Measured the CISLR way (one-shot): prototypes = one video per word, test =
the other videos of those words.  Reports top-1 / top-5 over all 4,7xx words
(CISLR paper baseline: 16.8% top-1).  Then writes ``models/isl_dictionary.npz``
from ALL clips (labels, embeddings) + a json report.

    python scripts/build_isl_dictionary.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo.pipeline.sequence import SequenceModel, clip_features  # noqa: E402


def main() -> int:
    d = np.load(ROOT / "data/datasets/cislr.npz")
    frames = np.load(ROOT / "data/datasets/cislr.frames.npy", mmap_mode="r")
    model = SequenceModel.load(ROOT / "models", "isl")
    if model is None or not model.has_embedding:
        print("the live ISL sign model has no embedding output")
        return 1
    off, labels, split, aspect = d["offsets"], d["labels"], d["split"], d["aspect"]
    embs, keep = [], []
    batch, idx = [], []
    for i in range(len(labels)):
        f = clip_features(
            np.asarray(frames[off[i] : off[i + 1]], dtype=np.float32), float(aspect[i]), use_face=model.use_face
        )
        if f is None:
            continue
        batch.append(f)
        idx.append(i)
        if len(batch) == 64 or i == len(labels) - 1:
            _, e = model.predict(np.stack(batch))
            embs.append(e)
            keep += idx
            batch, idx = [], []
    if batch:
        _, e = model.predict(np.stack(batch))
        embs.append(e)
        keep += idx
    E = np.concatenate(embs).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    keep = np.array(keep)
    lab = labels[keep]
    sp = split[keep]

    proto, test = np.where(sp == "train")[0], np.where(sp == "test")[0]
    words = sorted(set(lab[proto].tolist()))
    widx = {w: k for k, w in enumerate(words)}
    # one fingerprint per word = mean of its prototype clips
    P = np.zeros((len(words), E.shape[1]), np.float32)
    for k in proto:
        P[widx[lab[k]]] += E[k]
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
    t = [k for k in test if lab[k] in widx]
    sims = E[t] @ P.T
    order = np.argsort(-sims, axis=1)
    truth = np.array([widx[lab[k]] for k in t])
    top1 = float(np.mean(order[:, 0] == truth))
    top5 = float(np.mean([truth[j] in order[j, :5] for j in range(len(t))]))
    top10 = float(np.mean([truth[j] in order[j, :10] for j in range(len(t))]))
    in_vocab = set(model.labels)
    known = np.array([lab[k] in in_vocab for k in t])
    report = {
        "dataset": "CISLR (IIT Kanpur, EMNLP 2022; AFL-3.0)",
        "words": len(words),
        "clips_used": int(len(keep)),
        "test_clips": len(t),
        "one_shot_top1": round(top1, 4),
        "one_shot_top5": round(top5, 4),
        "one_shot_top10": round(top10, 4),
        "paper_baseline_top1": 0.168,
        "top1_words_echo_already_knows": round(float(np.mean(order[known, 0] == truth[known])), 4)
        if known.any()
        else None,
        "top1_new_words": round(float(np.mean(order[~known, 0] == truth[~known])), 4) if (~known).any() else None,
        "sign_model": model.meta.get("trained_at"),
        "built_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    print(json.dumps(report, indent=1))

    # the live dictionary: every clip (prototypes + test), averaged per word
    allw = sorted(set(lab.tolist()))
    aidx = {w: k for k, w in enumerate(allw)}
    D = np.zeros((len(allw), E.shape[1]), np.float32)
    for k in range(len(lab)):
        D[aidx[lab[k]]] += E[k]
    D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-8
    np.savez(ROOT / "models/isl_dictionary.npz", labels=np.array(allw), embeddings=D)
    (ROOT / "models/isl_dictionary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote models/isl_dictionary.npz: {len(allw)} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
