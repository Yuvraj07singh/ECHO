#!/usr/bin/env python
"""Train the readers of fingerspelled letters held still (models/<language>_letters.npz).

Data: ``scripts/prepare_isl_alphabet.py`` (three open ISL alphabet sets from
different people).  Honest test: each photo set is held out in turn (trained
on the others), so the score is on people the model never saw.  The final
model is then trained on everything.

    python scripts/train_isl_letters.py

ASL (``scripts/prepare_asl_letters.py``): letters cut from real fingerspelling plus two photo sets.
Two sources are only ever tested on: signers the spelling reader never saw, and photos of many
people in many rooms.

    python scripts/train_isl_letters.py --language asl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.pipeline.letters import mirror, two_hand_features  # noqa: E402

CREDITS = {
    "eraakash": "Indian Sign Language Hand Landmarks Dataset (Kaggle, eraakash), CC BY-SA 4.0",
    "kartik2112": "Indian Sign Language Translation Letters n Digits (Kaggle, kartik2112), ODbL 1.0",
    "priyavshah": "Indian Sign Language alphabet dataset A-Z (Kaggle, priyavshah), CC0 1.0",
    "prekshapalva": "Indian Sign Language (Kaggle, prekshapalva), ODbL 1.0",
    "islfs": "ISL-Fingerspelling (WSLP 2025, kirandevraj on Hugging Face), CC BY-NC 4.0: NON-COMMERCIAL",
    "biswajit002": "ISL - Dataset of Alphabets and Numbers (Kaggle, biswajit002), MIT",
    "fs0": "Google American Sign Language Fingerspelling Recognition dataset (Kaggle), CC BY 4.0",
    "ayuraj": "ASL Dataset (Kaggle, ayuraj), CC0 1.0",
    "grassknoted": "ASL Alphabet (Kaggle, grassknoted), GPL-2.0",
}
TEST_ONLY = {"fs-test", "danrasband"}  # never trained on, so the scores stay honest


def augment(p: np.ndarray, pr: np.ndarray, rng: np.random.Generator):
    """A new person on a new camera: rotate/scale/stretch the whole picture, jitter, mirror."""
    n = len(p)
    q = p.copy()
    centre = (q * pr[:, :, None, None]).sum((1, 2)) / np.maximum(1, pr.sum(1) * 21)[:, None]
    q = q - centre[:, None, None, :]
    a = rng.uniform(-0.3, 0.3, n).astype(np.float32)
    c, s = np.cos(a), np.sin(a)
    x, y = q[..., 0].copy(), q[..., 1].copy()
    q[..., 0] = c[:, None, None] * x - s[:, None, None] * y
    q[..., 1] = s[:, None, None] * x + c[:, None, None] * y
    q[..., 1] *= np.exp(rng.uniform(np.log(0.8), np.log(1.25), n)).astype(np.float32)[:, None, None]
    # each hand a little bigger/smaller and moved a little (different hands, different poses)
    for k in (0, 1):
        w = q[:, k, :1, :]
        hs = np.exp(rng.normal(0, 0.08, n)).astype(np.float32)[:, None, None]
        q[:, k] = w + (q[:, k] - w) * hs
        sc = np.linalg.norm(q[:, k, 9] - q[:, k, 0], axis=-1)[:, None, None]
        q[:, k] += rng.normal(0, 0.15, (n, 1, 2)).astype(np.float32) * sc
        q[:, k] += rng.normal(0, 0.035, (n, 21, 2)).astype(np.float32) * sc
    q *= pr[:, :, None, None]
    flip = rng.random(n) < 0.5
    mq, mpr = mirror(q[flip], pr[flip])
    q[flip], pr2 = mq, pr.copy()
    pr2[flip] = mpr
    return q, pr2


def balanced(src: np.ndarray, rng: np.random.Generator, cap: int = 8000, floor: int = 3000) -> np.ndarray:
    """One epoch's examples: every source counts about the same (one big set mustn't drown the rest)."""
    out = []
    for s in np.unique(src):
        idx = np.where(src == s)[0]
        n = int(np.clip(len(idx), floor, cap))
        out.append(rng.choice(idx, n, replace=n > len(idx)))
    return np.concatenate(out)


def train(Xp, Xpr, y, names, rng, epochs, log=print, src=None):
    import torch
    from torch import nn

    if src is not None:  # resample per epoch, balanced across sources
        allp, allpr, ally = Xp, Xpr, y
    f0 = two_hand_features(*augment(Xp, Xpr, rng))
    mean, std = f0.mean(0), f0.std(0) + 1e-3
    model = nn.Sequential(
        nn.Linear(f0.shape[1], 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(names)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    counts = np.bincount(y, minlength=len(names)).astype(np.float64)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=0.05)
    for ep in range(epochs):
        t0 = time.time()
        if src is not None:
            pick = balanced(src, rng)
            Xp, Xpr, y = allp[pick], allpr[pick], ally[pick]
        X = (two_hand_features(*augment(Xp, Xpr, rng)) - mean) / std
        perm = rng.permutation(len(y))
        model.train()
        correct = 0
        for b in range(0, len(perm), 512):
            ids = perm[b : b + 512]
            xb, yb = torch.from_numpy(X[ids]), torch.from_numpy(y[ids])
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += int((out.argmax(1) == yb).sum())
        sched.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            log(f"  epoch {ep + 1}: train {correct / len(y):.4f} ({time.time() - t0:.1f}s)")
    model.eval()
    return model, mean, std


def predict(model, mean, std, p, pr):
    import torch

    with torch.no_grad():
        a = torch.softmax(model(torch.from_numpy((two_hand_features(p, pr) - mean) / std)), 1).numpy()
        mp, mpr = mirror(p, pr)
        b = torch.softmax(model(torch.from_numpy((two_hand_features(mp, mpr) - mean) / std)), 1).numpy()
    return 0.5 * (a + b)


def score(prob: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    """Accuracy, how often it is right when sure, and the pairs it mixes up most."""
    pred, conf = prob.argmax(1), prob.max(1)
    r = {"examples": len(y), "accuracy": round(float((pred == y).mean()), 4)}
    for t in (0.6, 0.8, 0.9):
        said = conf >= t
        r[f"at_conf_{t}"] = {
            "right_when_said": round(float((pred[said] == y[said]).mean()) if said.any() else 0, 4),
            "said": round(float(said.mean()), 4),
        }
    wrong: dict[str, int] = {}
    for a, b in zip(y, pred):
        if a != b:
            wrong[f"{names[a]}->{names[b]}"] = wrong.get(f"{names[a]}->{names[b]}", 0) + 1
    r["most_confused"] = dict(sorted(wrong.items(), key=lambda kv: -kv[1])[:8])
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", default="isl", choices=["isl", "asl"])
    ap.add_argument("--data", default="", help="default: data/datasets/<language>-alphabet.npz")
    ap.add_argument("--out", default="", help="default: models/<language>_letters.npz")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hold-out", default="", help="leave this source out of the final model (for end-to-end tests)")
    ap.add_argument("--skip-test", action="store_true", help="no leave-one-set-out test, just the final model")
    args = ap.parse_args()
    args.data = args.data or f"data/datasets/{args.language}-alphabet.npz"
    args.out = args.out or f"models/{args.language}_letters.npz"

    import torch

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.data)
    P, PR, lab, src = d["points"], d["present"], d["label"], d["source"]
    names = sorted(set(lab.tolist()))
    y = np.array([names.index(x) for x in lab], dtype=np.int64)
    print({str(s): int((src == s).sum()) for s in np.unique(src)}, flush=True)

    fixed = np.isin(src, list(TEST_ONLY))
    report = {}
    if fixed.any():  # sets kept for testing: one model answers for all of them
        use = ~fixed & (src != args.hold_out)
        print("final model (the test sets are left out):", flush=True)
        model, mean, std = train(P[use], PR[use], y[use], names, rng, args.epochs, src=src[use])
        for held in np.unique(src[fixed]):
            te = src == held
            report[str(held)] = score(predict(model, mean, std, P[te], PR[te]), y[te], names)
            print(f"{held} (people never seen): {json.dumps(report[str(held)])}", flush=True)
    else:
        for held in [] if args.skip_test else [s for s in np.unique(src) if s != "eraakash"]:
            tr, te = src != held, src == held
            print(f"\nhold out {held} (people never seen):")
            model, mean, std = train(P[tr], PR[tr], y[tr], names, rng, args.epochs, src=src[tr])
            report[str(held)] = score(predict(model, mean, std, P[te], PR[te]), y[te], names)
            print(json.dumps(report[str(held)]), flush=True)
        use = src != args.hold_out
        print(f"\nfinal model on {'everything' if use.all() else 'everything but ' + args.hold_out}:", flush=True)
        model, mean, std = train(P[use], PR[use], y[use], names, rng, args.epochs, src=src[use])
    from torch import nn

    arrays = {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "labels": np.array(names)}
    for i, m in enumerate([m for m in model if isinstance(m, nn.Linear)]):
        arrays[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32)
        arrays[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    out = Path(args.out)
    np.savez(out, **arrays)
    meta = {
        "language": args.language,
        "kind": "fingerspelling letters (still, one or two hands)",
        "credit": [CREDITS[s] for s in np.unique(src[use]) if s in CREDITS],
        "held_out_source": args.hold_out or None,
        "test_on_people_never_seen": report,
        "examples": int(use.sum()),
        "non_commercial": bool((src[use] == "islfs").any()),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
