#!/usr/bin/env python
"""Fluent signing, for real: ISL-CSLTR sentence videos through Echo.

Every video is streamed frame by frame at 30 fps (then the hands go down)
through both the single-sign path and the continuous reader.  Most words in
these sentences are not in Echo's vocabulary, so it reports:

* known words caught — of the sentence's signs Echo knows, how many it said
  (in order);
* said words in the sentence — of everything Echo said, how much was really
  signed in that sentence;
* wrong words per sentence — words said that weren't signed.

    python scripts/evaluate_real_sentences.py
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

from evaluate_continuous import lcs  # noqa: E402


def score(rows) -> dict:
    known = sum(len(r["known"]) for r in rows)
    caught = sum(lcs(r["known"], r["said"]) for r in rows)
    said = sum(len(r["said"]) for r in rows)
    in_sentence = sum(lcs(r["gloss"], r["said"]) for r in rows)
    return {
        "videos": len(rows),
        "known_words_caught": round(caught / max(1, known), 4),
        "said_words_in_sentence": round(in_sentence / max(1, said), 4),
        "wrong_words_per_sentence": round((said - in_sentence) / max(1, len(rows)), 3),
        "words_said_per_sentence": round(said / max(1, len(rows)), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/datasets/isl-csltr.npz")
    ap.add_argument("--models", default="models")
    ap.add_argument("--min-confidence", type=float, nargs="+", default=[0.5, 0.7, 0.85])
    ap.add_argument(
        "--split",
        nargs="+",
        default=["all"],
        help="which videos: all, or splits from split_isl_csltr.py (test_known_sentences ...)",
    )
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--save", action="store_true", help="store the result in models/isl_continuous.json")
    args = ap.parse_args()

    from echo.pipeline.continuous import ContinuousModel, ContinuousReader

    d = np.load(args.data)
    model = ContinuousModel(Path(args.models) / "isl_continuous.onnx")
    vocab = set(model.labels)
    videos = []
    split = d["split"] if "split" in d.files else np.array(["all"] * (len(d["offsets"]) - 1))
    for i in range(len(d["offsets"]) - 1):
        if "all" not in args.split and str(split[i]) not in args.split:
            continue
        gloss = str(d["gloss"][i]).split()
        videos.append(
            (
                d["frames"][d["offsets"][i] : d["offsets"][i + 1]].astype(np.float32),
                float(d["aspect"][i]),
                gloss,
                [w for w in gloss if w in vocab],
                str(d["sentence"][i]),
            )
        )
    print(
        f"{len(videos)} real sentence videos; {sum(len(v[3]) for v in videos)} of "
        f"{sum(len(v[2]) for v in videos)} signed words are in Echo's ISL vocabulary"
    )
    empty = np.zeros(189, dtype=np.float32)
    report = {}

    for mc in args.min_confidence:
        reader = ContinuousReader(model, min_confidence=mc)
        rows = []
        for fr, a, gloss, known, sentence in videos:
            reader.reset()
            said = []
            for f in list(fr) + [empty] * 15:
                said += [w for w, *_ in reader.feed(f, a)]
            rows.append({"gloss": gloss, "known": known, "said": said, "sentence": sentence})
        report[f"continuous_min_conf_{mc}"] = score(rows)
        print(f"\ncontinuous, min confidence {mc}: {json.dumps(report[f'continuous_min_conf_{mc}'])}")
        for r in [r for r in rows if r["known"]][:10]:
            print(f"   {r['sentence'][:34]:34} known {' '.join(r['known']):22} -> {' '.join(r['said']) or '(nothing)'}")

    if args.no_baseline:
        return 0
    import time as real_time

    import echo.pipeline.realtime as rt
    from echo.pipeline.realtime import RealtimePipeline

    clock = {"now": 1000.0}
    rt.time = types.SimpleNamespace(
        monotonic=lambda: clock["now"], perf_counter=real_time.perf_counter, time=real_time.time, sleep=real_time.sleep
    )
    pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
    session = pipe.create_session(language="isl")
    rows = []
    for fr, a, gloss, known, sentence in videos:
        session.reset()
        session.update_settings(video_aspect=a, fluent=False)
        said = []
        for f in list(fr) + [empty] * 15:
            clock["now"] += 1 / 30
            r = session.process_landmarks(f)
            if r.get("retract") and said and said[-1] == r["retract"]:
                said.pop()
            if r["commit"]:
                said.append(r["prediction"])
        rows.append({"gloss": gloss, "known": known, "said": said, "sentence": sentence})
    report["single_sign_path"] = score(rows)
    print(f"\nsingle-sign path: {json.dumps(report['single_sign_path'])}")
    pipe.cleanup()

    if args.save:
        meta_path = Path(args.models) / "isl_continuous.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.setdefault("real_sentences_eval", {})["+".join(args.split)] = {
            "dataset": "ISL-CSLTR (CC BY 4.0)",
            **report,
        }
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
