#!/usr/bin/env python
"""Pick the best ISL fluent reader on REAL sentences from signers it never saw.

Streams ISL-CSLTR's held-out-signer videos (``test_known_sentences`` +
``test_new_sentences``) through the live reader and every candidate folder,
at the live confidence bar.  A candidate replaces the live reader only if it
catches more of the known words AND what it says is not less often right
(within ``--precision-slack``).  The live model, its json and its checkpoint
are backed up to ``data/old_models/<time>-before-<candidate>/`` first.

    python scripts/compare_isl_readers.py data/candidates/isl-aslinit data/candidates/isl-morereal
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_real_sentences import score  # noqa: E402


def evaluate(folder: Path, videos, min_conf: float) -> dict:
    from echo.pipeline.continuous import ContinuousModel, ContinuousReader

    model = ContinuousModel(folder / "isl_continuous.onnx")
    vocab = set(model.labels)
    # A reader that ships its own bar (e.g. averaged readers, which are less peaky) is judged at it.
    reader = ContinuousReader(model, min_confidence=float(model.meta.get("min_confidence", min_conf)))
    empty = np.zeros(189, dtype=np.float32)
    rows = []
    for fr, a, gloss in videos:
        reader.reset()
        said = []
        for f in list(fr) + [empty] * 15:
            said += [w for w, *_ in reader.feed(f, a)]
        rows.append({"gloss": gloss, "known": [w for w in gloss if w in vocab], "said": said})
    return score(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--data", default=str(ROOT / "data/datasets/isl-csltr.npz"))
    ap.add_argument("--split", nargs="+", default=["test_known_sentences", "test_new_sentences"])
    ap.add_argument("--min-confidence", type=float, default=0.7)
    ap.add_argument("--precision-slack", type=float, default=0.03)
    ap.add_argument("--report", default=str(ROOT / "logs/overnight/isl_reader_compare.json"))
    args = ap.parse_args()

    d = np.load(args.data)
    videos = [
        (
            d["frames"][d["offsets"][i] : d["offsets"][i + 1]].astype(np.float32),
            float(d["aspect"][i]),
            str(d["gloss"][i]).split(),
        )
        for i in range(len(d["offsets"]) - 1)
        if str(d["split"][i]) in args.split
    ]
    print(f"{len(videos)} real sentence videos from held-out signers ({', '.join(args.split)})", flush=True)

    models = ROOT / "models"
    results = {"live": evaluate(models, videos, args.min_confidence)}
    print(f"live       {json.dumps(results['live'])}", flush=True)
    for c in args.candidates:
        folder = Path(c)
        if not (folder / "isl_continuous.onnx").exists():
            print(f"{c}: no model (skipped)")
            continue
        results[c] = evaluate(folder, videos, args.min_confidence)
        print(f"{folder.name:10} {json.dumps(results[c])}", flush=True)

    live = results["live"]
    ok = [
        c
        for c in args.candidates
        if c in results
        and results[c]["known_words_caught"] > live["known_words_caught"] + 0.005
        and results[c]["said_words_in_sentence"] >= live["said_words_in_sentence"] - args.precision_slack
    ]
    best = max(ok, key=lambda c: results[c]["known_words_caught"]) if ok else None
    report = {
        "at": time.strftime("%Y-%m-%d %H:%M"),
        "min_confidence": args.min_confidence,
        "split": args.split,
        "results": results,
        "installed": best,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    if not best:
        print("no candidate beat the live reader; live kept")
        return 0

    folder = Path(best)
    backup = ROOT / "data/old_models" / f"{time.strftime('%Y-%m-%d-%H%M')}-before-{folder.name}"
    backup.mkdir(parents=True, exist_ok=True)
    # The reader plus its companions (isl_continuous_*.onnx/.json: averaged readers, sign context). Old
    # companions are backed up and removed, so they never silently apply to a reader they weren't tested with.
    old_files = [
        models / "isl_continuous.onnx",
        models / "isl_continuous.json",
        *sorted(models.glob("isl_continuous_*.*")),
        ROOT / "data/checkpoints/isl_continuous.pt",
    ]
    for f in old_files:
        if f.exists():
            shutil.copy2(f, backup / f.name)
    for f in sorted(models.glob("isl_continuous_*.*")):
        f.unlink()
    shutil.copy2(folder / "isl_continuous.onnx", models / "isl_continuous.onnx")
    for f in sorted(folder.glob("isl_continuous_*.*")):
        if f.suffix in (".onnx", ".json"):
            shutil.copy2(f, models / f.name)
    meta = json.loads((folder / "isl_continuous.json").read_text(encoding="utf-8"))
    bar = float(meta.get("min_confidence", args.min_confidence))
    meta.setdefault("real_sentences_eval", {})["+".join(args.split)] = {
        "dataset": "ISL-CSLTR (CC BY 4.0)",
        f"continuous_min_conf_{bar}": results[best],
    }
    (models / "isl_continuous.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if (folder / "isl_continuous.pt").exists():
        shutil.copy2(folder / "isl_continuous.pt", ROOT / "data/checkpoints/isl_continuous.pt")
    print(
        f"installed {best}: words caught {live['known_words_caught']:.3f} -> "
        f"{results[best]['known_words_caught']:.3f}, "
        f"right when it speaks {live['said_words_in_sentence']:.3f} -> {results[best]['said_words_in_sentence']:.3f} "
        f"(old model in {backup})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
