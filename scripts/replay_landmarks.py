#!/usr/bin/env python
"""Replay tracked landmark frames through a live Echo session and print what it says.

The frames come from a recording tracked by the browser tracker (an .npz with
``frames`` (T, 189), optional ``face`` (T, 18), ``fps`` and ``aspect``).  The
session's clock advances exactly one frame's time per frame, so the result is
the same however fast this machine is.

    python scripts/replay_landmarks.py logs/bench/user_video2/out/user2_translate.npz --language asl
    python scripts/replay_landmarks.py clip.npz --language asl --models data/candidates/asl-phone-ft
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", help=".npz with frames (T, 189), face (T, 18), fps, aspect")
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--models", default="models", help="folder with the sign models (missing ones come from models/)")
    ap.add_argument("--fps", type=float, default=0.0, help="override the recording's frame rate")
    ap.add_argument("--every", type=float, default=0.0, help="also print the top guesses every N seconds")
    args = ap.parse_args()

    import time as real_time

    import echo.pipeline.realtime as rt
    from echo.pipeline.realtime import RealtimePipeline

    clock = {"now": 1000.0}
    rt.time = types.SimpleNamespace(
        monotonic=lambda: clock["now"], perf_counter=real_time.perf_counter, time=real_time.time, sleep=real_time.sleep
    )

    d = np.load(args.dump)
    frames = d["frames"].astype(np.float32)
    face = d["face"].astype(np.float32) if "face" in d.files else None
    fps = args.fps or (float(d["fps"]) if "fps" in d.files else 30.0)
    aspect = float(d["aspect"]) if "aspect" in d.files else 0.75

    pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
    session = pipe.create_session(language=args.language)
    session.update_settings(video_aspect=aspect)
    said: list[tuple[float, str, float]] = []
    next_peek = 0.0
    for i, f in enumerate(list(frames) + [np.zeros(189, np.float32)] * int(fps)):
        clock["now"] += 1 / fps
        fc = face[i] if face is not None and i < len(face) and face[i].any() else None
        r = session.process_landmarks(f, fc)
        t = i / fps
        if r.get("retract") and said and said[-1][1] == r["retract"]:
            print(f"  {t:6.1f}s  withdrew {said.pop()[1]}")
        if r["commit"]:
            said.append((t, r["prediction"], float(r["confidence"])))
            alts = ", ".join(f"{k['label']} {k['confidence']:.2f}" for k in (r.get("clip_top_k") or [])[1:4])
            print(f"  {t:6.1f}s  SAID {r['prediction']!r}  ({r['confidence']:.2f})  next: {alts}", flush=True)
        if args.every and t >= next_peek:
            next_peek = t + args.every
            top = ", ".join(f"{k['label']} {k['confidence']:.2f}" for k in (r.get("clip_top_k") or [])[:3])
            if top:
                print(f"  {t:6.1f}s    guesses: {top}")
    print("said:", " ".join(w for _, w, _ in said) or "(nothing)")
    pipe.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
