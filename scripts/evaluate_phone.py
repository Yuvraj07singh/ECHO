#!/usr/bin/env python
"""Compare sign models on held-out clips as filmed, as a new person on a new camera, and as a phone sees them.

    python scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-phone
    python scripts/evaluate_phone.py --dataset asl-signs --language asl models --limit 6000

For each model folder, top-1 accuracy of ``<language>_signs.onnx`` on the dataset's test split:

* as filmed        the clip as recorded (laptop or studio camera, 25-30 fps)
* new person       the same random person / camera changes training uses (fixed per clip)
* phone            ``phone_view``: a phone held close and upright, hands leaving the picture,
                   8-24 frames a second (fixed per clip)
* phone + person   both

Every model sees exactly the same versions of the clips.  Prints a table and, with --json,
writes the numbers to a file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CONDITIONS = ("as filmed", "new person", "phone", "phone + person")


def load(dataset: str):
    d = np.load(ROOT / f"data/datasets/{dataset}.npz")
    frames = (
        d["frames"] if "frames" in d.files else np.load(ROOT / f"data/datasets/{dataset}.frames.npy", mmap_mode="r")
    )
    return frames, d["offsets"], d["labels"], d["split"], d["aspect"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="model folders, each with <language>_signs.onnx")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--limit", type=int, default=0, help="at most this many test clips (random, fixed)")
    ap.add_argument("--json", default="", help="write the results here")
    ap.add_argument(
        "--split",
        default="test",
        choices=["test", "all"],
        help="'all' uses every clip, for a set the models never trained on (e.g. another dataset's signers)",
    )
    args = ap.parse_args()

    from train_sequence import augment_frames, phone_view

    from echo.pipeline.sequence import SEQ_LEN, SequenceModel, clip_features, feature_dim

    models = {}
    for folder in args.folders:
        m = SequenceModel.load(folder, args.language)
        if m is None:
            print(f"no {args.language} sign model in {folder}")
            return 1
        models[folder] = m
    use_face = {bool(getattr(m, "use_face", True)) for m in models.values()}
    if len(use_face) > 1:
        print("these models differ in whether they use face points; compare them separately")
        return 1
    use_face = use_face.pop()
    frames, offsets, labels, split, aspect = load(args.dataset)
    test = np.where(split == "test")[0] if args.split == "test" else np.arange(len(labels))
    repeats = ROOT / f"data/datasets/{args.dataset}.repeats.npy"  # prepare_isl_more.py repeats
    if repeats.exists():  # recordings that are also in a training set would flatter the models
        test = np.setdiff1d(test, np.load(repeats))
    if args.limit and len(test) > args.limit:
        test = np.sort(np.random.default_rng(0).choice(test, args.limit, replace=False))

    def versions(i):
        fr = np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float32)
        a = float(aspect[i])
        out = {"as filmed": (fr, a)}
        out["new person"] = (augment_frames(fr, a, np.random.default_rng(1_000 + int(i)), strength=1.0), a)
        pf, pa, _ = phone_view(fr, a, np.random.default_rng(2_000 + int(i)))
        out["phone"] = (pf, pa)
        out["phone + person"] = (augment_frames(pf, pa, np.random.default_rng(3_000 + int(i)), strength=1.0), pa)
        return out

    right = {f: dict.fromkeys(CONDITIONS, 0) for f in models}
    counted = 0
    batch: dict[str, list] = {c: [] for c in CONDITIONS}
    truth: list[str] = []

    def flush():
        nonlocal batch, truth
        if not truth:
            return
        for f, m in models.items():
            idx = {w: k for k, w in enumerate(m.labels)}
            want = np.array([idx.get(t, -1) for t in truth])
            for c in CONDITIONS:
                feats = np.stack(batch[c])
                p = m.predict_proba(feats)
                right[f][c] += int((p.argmax(1) == want).sum())
        batch = {c: [] for c in CONDITIONS}
        truth = []

    for n, i in enumerate(test):
        lab = str(labels[i])
        if any(lab not in m.labels for m in models.values()):
            continue
        for c, (fr, a) in versions(i).items():
            x = clip_features(fr, a, use_face=use_face)
            batch[c].append(x if x is not None else np.zeros((SEQ_LEN, feature_dim()), dtype=np.float32))
        truth.append(lab)
        counted += 1
        if len(truth) >= 256:
            flush()
        if (n + 1) % 2000 == 0:
            print(f"  {n + 1}/{len(test)}", flush=True)
    flush()

    print(f"\n{args.dataset} {'test ' if args.split == 'test' else ''}clips: {counted:,}   (top-1 accuracy)")
    print(f"{'model':42} " + " ".join(f"{c:>15}" for c in CONDITIONS))
    report = {}
    for f in models:
        acc = {c: right[f][c] / max(1, counted) for c in CONDITIONS}
        report[f] = {c: round(v, 4) for c, v in acc.items()}
        print(f"{f:42} " + " ".join(f"{acc[c]:15.4f}" for c in CONDITIONS))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        result = {"dataset": args.dataset, "split": args.split, "clips": counted, "models": report}
        Path(args.json).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
