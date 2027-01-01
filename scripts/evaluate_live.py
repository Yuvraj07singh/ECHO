#!/usr/bin/env python
"""Measure what Echo actually *says* for held-out sign clips, end to end.

Each test clip is streamed frame by frame at 30 fps into a live session
(movement detector -> moving-sign model -> confidence gate -> speech), followed
by the hands dropping out of view.  For every clip we record what was spoken:

* correct  — said the right sign (and nothing else)
* wrong    — said something, but not (only) the right sign
* silent   — said nothing (Echo wasn't sure)

    python scripts/evaluate_live.py --dataset include --language isl
    python scripts/evaluate_live.py --dataset asl-signs --language asl --limit 3000

Optionally writes a few correctly-recognised clips as a test fixture.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs", "asl-big"])
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--limit", type=int, default=0, help="evaluate at most this many test clips")
    ap.add_argument("--fixture", default="", help="write N correct clips to tests/fixtures/<lang>_clips.npz")
    ap.add_argument(
        "--shift",
        action="store_true",
        help="replay each clip as a new person on a new camera (same changes training uses)",
    )
    ap.add_argument(
        "--phone",
        action="store_true",
        help="replay each clip as a phone held close sees it, at the phone's 8-24 frames a second",
    )
    ap.add_argument("--models", default="models", help="folder with the sign models to test")
    ap.add_argument("--no-save", action="store_true", help="don't write the result into the model's .json")
    args = ap.parse_args()

    import time as real_time

    import echo.pipeline.realtime as rt
    from echo.pipeline.realtime import RealtimePipeline

    clock = {"now": 1000.0, "fps": 30.0}

    def monotonic():
        return clock["now"]  # advanced by exactly one frame's time per frame below

    def feed(f):
        clock["now"] += 1 / clock["fps"]
        return session.process_landmarks(f)

    rt.time = types.SimpleNamespace(
        monotonic=monotonic, perf_counter=real_time.perf_counter, time=real_time.time, sleep=real_time.sleep
    )

    d = np.load(f"data/datasets/{args.dataset}.npz")
    offsets, labels, split, aspect = d["offsets"], d["labels"], d["split"], d["aspect"]
    frames = d["frames"] if "frames" in d.files else np.load(f"data/datasets/{args.dataset}.frames.npy", mmap_mode="r")
    test = np.where(split == "test")[0]
    if args.limit and len(test) > args.limit:
        test = np.random.default_rng(0).choice(test, args.limit, replace=False)

    pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
    known = set(pipe._sequence_models[args.language].labels)
    session = pipe.create_session(language=args.language)
    empty = np.zeros(189, dtype=np.float32)
    outcome = {"correct": 0, "wrong": 0, "silent": 0}
    good_clips: dict[str, np.ndarray] = {}
    import collections

    wrong_kinds = collections.Counter()
    mistakes = collections.Counter()
    for n, i in enumerate(test):
        lab = str(labels[i])
        if lab not in known:
            continue
        session.reset()
        clip = frames[offsets[i] : offsets[i + 1]].astype(np.float32)
        a = float(aspect[i])
        clock["fps"] = 30.0
        if args.phone:
            from train_sequence import phone_view

            clip, a, clock["fps"] = phone_view(clip, a, np.random.default_rng(2_000 + int(i)))
        session.update_settings(video_aspect=a)
        if args.shift:
            from train_sequence import augment_frames

            clip = augment_frames(clip, a, np.random.default_rng(1_000 + int(i)), strength=1.0)
        said = []
        for f in list(clip) + [empty] * max(6, int(clock["fps"] * 0.2)):
            r = feed(f)
            if r.get("retract") and said and said[-1] == r["retract"]:
                said.pop()  # withdrawn: it was the start of the moving sign
            if r["commit"]:
                said.append(r["prediction"])
        if not said:
            outcome["silent"] += 1
        elif said == [lab]:
            outcome["correct"] += 1
            if args.fixture and len(good_clips) < int(args.fixture) and lab not in good_clips:
                good_clips[lab] = clip.astype(np.float16)
        else:
            outcome["wrong"] += 1
            if len(said) > 1:
                wrong_kinds["several words" + (" (incl. right one)" if lab in said else "")] += 1
            elif said[0] not in known:
                wrong_kinds["hand-shape word"] += 1
            else:
                wrong_kinds["one wrong moving sign"] += 1
            mistakes[f"{lab} -> {' '.join(said)}"] += 1
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(test)} {outcome}", flush=True)

    total = sum(outcome.values())
    spoke = outcome["correct"] + outcome["wrong"]
    report = {
        "clips": total,
        "said_the_right_sign": round(outcome["correct"] / total, 4),
        "said_a_wrong_sign": round(outcome["wrong"] / total, 4),
        "stayed_silent": round(outcome["silent"] / total, 4),
        "right_when_it_spoke": round(outcome["correct"] / spoke, 4) if spoke else 0.0,
    }
    print(json.dumps(report, indent=2))
    print("wrong answers:", dict(wrong_kinds))
    print("most common:", ", ".join(f"{k} ({v})" for k, v in mistakes.most_common(12)))
    meta_path = Path(args.models) / f"{args.language}_signs.json"
    if not args.no_save:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = "live_eval" + ("_phone" if args.phone else "") + ("_new_person_camera" if args.shift else "")
        meta[key] = report
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if good_clips and not args.shift and not args.phone:
        a = float(aspect[test[0]])
        out = Path("tests/fixtures") / f"{args.language}_clips.npz"
        np.savez_compressed(out, aspect=np.float32(a), **good_clips)
        print(f"wrote {len(good_clips)} clips to {out}")
    pipe.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
