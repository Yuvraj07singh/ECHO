#!/usr/bin/env python
"""Train Echo's hand-shape classifier on real people (HaGRID landmarks).

Run ``python scripts/download_hagrid.py`` first.  Trains on the HaGRID *val*
split (plus *train* if downloaded), early-stops on 10% of those people held
out, and reports final numbers on the *test* split — different people the
model never saw.

Writes:
    models/handshape.npz        weights (NumPy, loaded by echo.pipeline.handshape)
    models/handshape.json       labels, test metrics, confusion matrix, credits
    logs/training_history.json  per-epoch accuracy (shown on /status)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.pipeline.handshape import hand_features  # noqa: E402

# HaGRID gesture -> Echo hand shape.  Anything not listed and not excluded
# becomes "none": a real hand that is not one of Echo's shapes, which teaches
# the model to stay quiet instead of guessing.
CLASS_MAP = {
    "palm": "open_hand",
    "stop": "open_hand",
    "stop_inverted": "open_hand",
    "fist": "fist",
    "like": "thumbs_up",
    "dislike": "thumbs_down",
    "ok": "ok",
    "one": "one",
    "peace": "v",
    "peace_inverted": "v",
    "three2": "three",
    "three_gun": "three",
    "three": "w",
    "four": "four",
    "call": "call",
    "rock": "rock",
    "thumb_index": "l",
    "holy": "holy",
}
# Same hand shape as a positive class in a different context (e.g. "mute" is
# a raised index finger, "take_picture" is two L hands): ambiguous, so left out.
EXCLUDE = {"mute", "timeout", "xsign", "take_picture", "thumb_index2"}
NONE = "none"


def augment(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(p)
    q = p - p[:, :1, :]
    # mirror (left/right hand)
    flip = rng.random(n) < 0.5
    q[flip, :, 0] *= -1
    # aspect uncertainty, small rotation, jitter
    sy = np.exp(rng.uniform(np.log(0.8), np.log(1.25), n)).astype(np.float32)
    sx = np.exp(rng.uniform(np.log(0.92), np.log(1.08), n)).astype(np.float32)
    q[:, :, 0] *= sx[:, None]
    q[:, :, 1] *= sy[:, None]
    a = rng.uniform(-0.35, 0.35, n).astype(np.float32)  # ±20°
    c, s = np.cos(a), np.sin(a)
    x, y = q[:, :, 0].copy(), q[:, :, 1].copy()
    q[:, :, 0] = c[:, None] * x - s[:, None] * y
    q[:, :, 1] = s[:, None] * x + c[:, None] * y
    scale = np.linalg.norm(q[:, 9, :], axis=1)[:, None, None]
    q += rng.normal(0, 0.03, q.shape).astype(np.float32) * scale
    return q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hagrid/hagrid_landmarks.npz")
    ap.add_argument("--out", default="models/handshape.npz")
    ap.add_argument("--history", default="logs/training_history.json")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import torch
    from torch import nn

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.data)
    pts, gest, user, split = d["points"], d["gesture"], d["user"], d["split"]
    keep = ~np.isin(gest, list(EXCLUDE))
    pts, gest, user, split = pts[keep], gest[keep], user[keep], split[keep]
    names = [NONE] + sorted(set(CLASS_MAP.values()))
    idx = {n: i for i, n in enumerate(names)}
    y = np.array([idx[CLASS_MAP.get(g, NONE)] for g in gest], dtype=np.int64)

    test = split == "test"
    fit_users = np.unique(user[~test])
    overlap = len(set(fit_users) & set(np.unique(user[test])))
    print(f"{len(y):,} hands, {len(fit_users)} training people, overlap with test people: {overlap}")
    hold_users = set(rng.choice(fit_users, size=max(1, len(fit_users) // 10), replace=False))
    hold = ~test & np.isin(user, list(hold_users))
    tr = ~test & ~hold
    if overlap:  # never let a test person into training
        tr &= ~np.isin(user, np.unique(user[test]))

    Xte = hand_features(pts[test] - pts[test][:, :1, :])
    Xho = hand_features(pts[hold] - pts[hold][:, :1, :])
    mean = hand_features(augment(pts[tr], rng)).mean(axis=0)
    std = hand_features(augment(pts[tr], rng)).std(axis=0) + 1e-3

    counts = np.bincount(y[tr], minlength=len(names)).astype(np.float64)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5
    print("train counts:", dict(zip(names, counts.astype(int))))

    model = nn.Sequential(
        nn.Linear(Xte.shape[1], 256),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(256, len(names)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=0.05)

    def norm(X):
        return torch.from_numpy((X - mean) / std)

    def evaluate(X, yy):
        model.eval()
        with torch.no_grad():
            pred = model(norm(X)).argmax(1).numpy()
        return float((pred == yy).mean())

    hist = {"train_acc": [], "val_acc": []}
    best, best_state = -1.0, None
    ytr = y[tr]
    for ep in range(args.epochs):
        t0 = time.time()
        Xtr = hand_features(augment(pts[tr], rng))
        perm = rng.permutation(len(ytr))
        model.train()
        correct = 0
        for b in range(0, len(perm), 512):
            ids = perm[b : b + 512]
            xb, yb = norm(Xtr[ids]), torch.from_numpy(ytr[ids])
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += int((out.argmax(1) == yb).sum())
        sched.step()
        tr_acc = correct / len(ytr)
        ho_acc = evaluate(Xho, y[hold])
        hist["train_acc"].append(round(tr_acc, 4))
        hist["val_acc"].append(round(ho_acc, 4))
        if ho_acc > best:
            best = ho_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(
            f"epoch {ep + 1:2d}  train {tr_acc:.4f}  held-out people {ho_acc:.4f}  ({time.time() - t0:.1f}s)",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(norm(Xte)), 1).numpy()
    pred = prob.argmax(1)
    yte = y[test]
    acc = float((pred == yte).mean())
    conf = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(conf, (yte, pred), 1)
    per_class = {}
    for i, n in enumerate(names):
        tp = conf[i, i]
        per_class[n] = {
            "precision": round(float(tp / max(1, conf[:, i].sum())), 4),
            "recall": round(float(tp / max(1, conf[i].sum())), 4),
            "support": int(conf[i].sum()),
        }
    # "When Echo commits to a shape, how often is it right?" at several
    # single-frame confidence thresholds (live use also needs a steady hold).
    by_threshold = {}
    for t in (0.5, 0.7, 0.8, 0.9):
        said = (pred != 0) & (prob.max(1) >= t)
        by_threshold[str(t)] = {
            "precision": round(float((pred[said] == yte[said]).mean()) if said.any() else 0.0, 4),
            "coverage_of_real_signs": round(float(said[yte != 0].mean()), 4),
            "false_alarm_rate_on_non_signs": round(float(said[yte == 0].mean()), 4),
        }

    print(f"\nTEST (unseen people): accuracy {acc:.4f} on {len(yte):,} hands")
    for n, m in per_class.items():
        print(f"  {n:12s} precision {m['precision']:.3f}  recall {m['recall']:.3f}  n={m['support']}")
    for t, m in by_threshold.items():
        print(
            f"  threshold {t}: precision {m['precision']:.4f}  "
            f"coverage {m['coverage_of_real_signs']:.4f}  "
            f"false alarms on non-signs {m['false_alarm_rate_on_non_signs']:.4f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "labels": np.array(names)}
    linears = [m for m in model if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        arrays[f"W{i}"] = lin.weight.detach().numpy().T.astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().numpy().astype(np.float32)
    np.savez_compressed(out, **arrays)
    meta = {
        "labels": names,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "HaGRID v2 landmarks (val split for training, test split for evaluation)",
        "credit": "HaGRID — HAnd Gesture Recognition Image Dataset, Kapitanov et al. "
        "https://github.com/hukenovs/hagrid (CC BY-SA 4.0 variant)",
        "train_hands": int(tr.sum()),
        "test_hands": int(test.sum()),
        "test_people": int(len(np.unique(user[test]))),
        "test_accuracy": round(acc, 4),
        "per_class": per_class,
        "by_threshold": by_threshold,
        "confusion": conf.tolist(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hp = Path(args.history)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps({**hist, "model": "handshape", "test_accuracy": round(acc, 4)}), encoding="utf-8")
    print(f"\nSaved {out} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
