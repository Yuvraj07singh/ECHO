#!/usr/bin/env python
"""Fluent signing with a fingerspelled name in it ("MY NAME Y-U-V-R-A-J").

Streams made from signers the models never saw: a few signs flowing into
each other, then (in half of them) a real fingerspelled word from Google's
ASL Fingerspelling test set, then maybe more signs.  Each stream goes through
a live session in fluent mode, frame by frame at 30 fps.

Reports: sign words caught / right, names found, letters right in the names
found, and names invented where nothing was spelled.

    python scripts/evaluate_fluent_names.py --streams 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time as real_time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_continuous import lcs  # noqa: E402
from train_continuous import _body, _glide, _move_to, frames_file, make_sentence  # noqa: E402
from train_fingerspelling import edit_distance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=200)
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    import echo.pipeline.realtime as rt
    from echo.pipeline.realtime import RealtimePipeline

    clock = {"now": 1000.0}
    rt.time = types.SimpleNamespace(
        monotonic=lambda: clock["now"], perf_counter=real_time.perf_counter, time=real_time.time, sleep=real_time.sleep
    )
    pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
    vocab = set(pipe._continuous_models["asl"].labels)

    sp, sd = frames_file("asl-signs")
    s_frames = np.load(sp, mmap_mode="r")
    s_idx = [i for i in np.where(sd["split"] == "test")[0] if str(sd["labels"][i]) in vocab]
    fp, fd = frames_file("asl-fingerspelling")
    f_frames = np.load(fp, mmap_mode="r")
    names = [
        i
        for i in np.where(fd["split"] == "test")[0]
        if re.fullmatch(r"[a-z ]{3,16}", str(fd["labels"][i])) and 20 <= fd["offsets"][i + 1] - fd["offsets"][i] <= 240
    ]
    print(f"{len(s_idx)} test sign clips, {len(names)} test spelled words (3-10 letters), unseen signers")

    rng = np.random.default_rng(5)
    session = pipe.create_session(language="asl")
    empty = np.zeros(189, dtype=np.float32)
    words_ref = words_said = words_match = 0
    spelled_streams = found = invented = 0
    char_edits = char_total = 0
    examples = []
    for k in range(args.streams):
        before = [int(i) for i in rng.choice(s_idx, int(rng.integers(1, 4)))]
        after = [int(i) for i in rng.choice(s_idx, int(rng.integers(0, 3)))]
        clips = [
            np.asarray(s_frames[sd["offsets"][i] : sd["offsets"][i + 1]], dtype=np.float32) for i in before + after
        ]
        aspects = [float(sd["aspect"][i]) for i in before + after]
        a = aspects[0]
        part1 = make_sentence(clips[: len(before)], aspects[: len(before)], rng)
        part2 = (
            make_sentence(clips[len(before) :], aspects[len(before) :], rng)
            if after
            else np.zeros((0, 189), np.float32)
        )
        spell = None
        if k % 2 == 0:
            j = int(rng.choice(names))
            raw = np.asarray(f_frames[fd["offsets"][j] : fd["offsets"][j + 1]], dtype=np.float32)
            body = _body(clips[0], a)
            spell = (str(fd["labels"][j]), _move_to(raw, float(fd["aspect"][j]), body, a))
        parts = [part1]
        if spell is not None:
            parts += [_glide(part1[-1], spell[1][0], 4), spell[1]]
        if len(part2):
            parts += [_glide(parts[-1][-1], part2[0], 4), part2]
        stream = np.concatenate(parts)
        ref = [str(sd["labels"][i]) for i in before + after]

        session.reset()
        session.update_settings(video_aspect=a, fluent=True)
        said, spelled = [], []
        for f in list(stream) + [empty] * 15:
            clock["now"] += 1 / 30
            r = session.process_landmarks(f)
            if r["commit"]:
                (spelled if r.get("kind") == "spelled" else said).append(r["prediction"])
        words_ref += len(ref)
        words_said += len(said)
        words_match += lcs(ref, said)
        if spell is not None:
            spelled_streams += 1
            if spelled:
                found += 1
                got = "".join(spelled).lower().replace(" ", "")
                char_edits += min(edit_distance(got, spell[0]), len(spell[0]))
                char_total += len(spell[0])
        elif spelled:
            invented += 1
        if len(examples) < 12:
            examples.append(
                (
                    " ".join(ref[: len(before)])
                    + (f" [{spell[0].upper()}] " if spell else " ")
                    + " ".join(ref[len(before) :]),
                    " ".join(said) + (f" [{' '.join(spelled)}]" if spelled else ""),
                )
            )
    report = {
        "streams": args.streams,
        "sign_words_caught": round(words_match / max(1, words_ref), 4),
        "said_sign_words_right": round(words_match / max(1, words_said), 4),
        "names_found": round(found / max(1, spelled_streams), 4),
        "letters_right_in_found_names": round(1 - char_edits / max(1, char_total), 4),
        "names_invented_when_none_spelled": round(invented / max(1, args.streams - spelled_streams), 4),
    }
    print(json.dumps(report, indent=1))
    for ref, hyp in examples:
        print(f"  {ref:50} -> {hyp}")
    pipe.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
