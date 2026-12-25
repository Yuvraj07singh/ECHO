#!/usr/bin/env python
"""How well does Echo follow fluent signing?  (signers never seen)

Makes fluent test sentences the same way training does (one sign flowing into
the next, a new person on a new camera, sometimes a sign Echo doesn't know),
streams each one frame by frame at 30 fps, then the hands go down.  Compares:

* the single-sign path (needs a pause between signs), and
* the continuous reader (``models/<lang>_continuous.onnx``).

Reports word error rate (lower is better), the share of the signed words that
were said, the share of said words that were right, and whole sentences right.

    python scripts/evaluate_continuous.py --dataset include --language isl \
        --model data/candidates/isl_continuous.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_continuous import OTHER, SentenceDataset, edit_distance, frames_file  # noqa: E402


def lcs(a, b) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def score(pairs) -> dict:
    edits = sum(edit_distance(h, r) for r, h in pairs)
    ref_n = sum(len(r) for r, _ in pairs)
    said_n = sum(len(h) for _, h in pairs)
    match = sum(lcs(r, h) for r, h in pairs)
    return {
        "word_error_rate": round(edits / max(1, ref_n), 4),
        "signed_words_said": round(match / max(1, ref_n), 4),
        "said_words_right": round(match / max(1, said_n), 4),
        "whole_sentence_right": round(sum(r == h for r, h in pairs) / max(1, len(pairs)), 4),
        "sentences": len(pairs),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs", "asl-big"])
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--model", default="", help="continuous model (default models/<language>_continuous.onnx)")
    ap.add_argument("--models", default="models", help="folder with the single-sign models (baseline)")
    ap.add_argument("--sentences", type=int, default=300)
    ap.add_argument("--min-confidence", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--save", action="store_true", help="store the result in the model's .json")
    args = ap.parse_args()

    from echo.pipeline.continuous import ContinuousModel, ContinuousReader

    model_path = Path(args.model or f"models/{args.language}_continuous.onnx")
    model = ContinuousModel(model_path)
    names = model.labels
    cls = {w: i for i, w in enumerate(names)}

    src_path, d = frames_file(args.dataset)
    labels, split, signer = d["labels"], d["split"], d["signer"]
    y = np.array([cls.get(lab, -1) for lab in labels.tolist()])
    groups: dict[str, list[int]] = {}
    for i in np.where((split == "test") & (y >= 0))[0]:
        groups.setdefault(str(signer[i]) or "?", []).append(int(i))
    groups = {k: np.array(v) for k, v in groups.items() if len(v) >= 3}
    op, od = frames_file(OTHER[args.dataset])
    other = (op, od["offsets"], np.where(od["split"] == "test")[0], od["aspect"])
    ds = SentenceDataset(
        (src_path, d["offsets"]), other, groups, y, args.sentences, d["aspect"], model.use_face, False, seed=4242
    )
    tests = []
    for k in range(args.sentences):
        fr, a, words = ds.sample(k)
        tests.append((fr, a, [names[w - 1] for w in words]))
    print(
        f"{len(tests)} fluent test sentences, {sum(len(t[2]) for t in tests)} signed words "
        f"(+ unknown signs in some), from signers never seen"
    )
    empty = np.zeros(189, dtype=np.float32)
    report: dict = {}

    for mc in args.min_confidence:
        reader = ContinuousReader(model, min_confidence=mc)
        pairs, examples = [], []
        for fr, a, ref in tests:
            reader.reset()
            said = []
            for f in list(fr) + [empty] * 15:
                said += [w for w, *_ in reader.feed(f, a)]
            pairs.append((ref, said))
            if len(examples) < 10:
                examples.append((" ".join(ref) or "(unknown sign)", " ".join(said) or "(nothing)"))
        report[f"continuous_min_conf_{mc}"] = score(pairs)
        print(f"\ncontinuous reader, min confidence {mc}: {json.dumps(report[f'continuous_min_conf_{mc}'])}")
        for r, h in examples:
            print(f"   {r:45} -> {h}")

    if not args.no_baseline:
        import time as real_time

        import echo.pipeline.realtime as rt
        from echo.pipeline.realtime import RealtimePipeline

        clock = {"now": 1000.0}
        rt.time = types.SimpleNamespace(
            monotonic=lambda: clock["now"],
            perf_counter=real_time.perf_counter,
            time=real_time.time,
            sleep=real_time.sleep,
        )
        pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
        session = pipe.create_session(language=args.language)
        if hasattr(session, "fluent"):
            session.fluent = False
        pairs, examples = [], []
        for fr, a, ref in tests:
            session.reset()
            session.update_settings(video_aspect=a)
            said = []
            for f in list(fr) + [empty] * 15:
                clock["now"] += 1 / 30
                r = session.process_landmarks(f)
                if r.get("retract") and said and said[-1] == r["retract"]:
                    said.pop()
                if r["commit"]:
                    said.append(r["prediction"])
            pairs.append((ref, said))
            if len(examples) < 10:
                examples.append((" ".join(ref) or "(unknown sign)", " ".join(said) or "(nothing)"))
        report["single_sign_path"] = score(pairs)
        print(f"\nsingle-sign path (today's Echo): {json.dumps(report['single_sign_path'])}")
        for r, h in examples:
            print(f"   {r:45} -> {h}")

    if args.save:
        meta_path = model_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fluent_eval"] = report
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
