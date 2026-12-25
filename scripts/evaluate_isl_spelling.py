#!/usr/bin/env python
"""Fluent ISL with a fingerspelled name in it ("MY NAME R-A-V-I").

Streams of fluent ISL signs (INCLUDE test signers) with, in half of them, a
name spelled with held ISL letters from a photo set the letter reader never
saw (``train_isl_letters.py --hold-out <set>``).  Each stream goes through a
live session in fluent mode, frame by frame at 30 fps.

    python scripts/train_isl_letters.py --hold-out kartik2112 --skip-test --out data/candidates/isl_letters.npz
    python scripts/evaluate_isl_spelling.py --letters data/candidates/isl_letters.npz --source kartik2112
"""

from __future__ import annotations

import argparse
import json
import sys
import time as real_time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_continuous import lcs  # noqa: E402
from train_continuous import _body, _glide, frames_file, make_sentence  # noqa: E402
from train_fingerspelling import edit_distance  # noqa: E402


def letter_frames(pose, present, body, aspect, last, rng, hold):
    """One held letter as Echo frames: the photo's hands placed in front of the chest."""
    centre, sw = body
    pts = pose[present]  # (h, 21, 2) isotropic, photo space
    palm = np.linalg.norm(pts[:, [5, 9, 13, 17]] - pts[:, :1], axis=-1).mean()
    s = rng.uniform(0.22, 0.3) * sw / max(palm, 1e-4)
    mid = pts.reshape(-1, 2).mean(0)
    target = centre + np.array([rng.uniform(-0.15, 0.15) * sw, rng.uniform(0.45, 0.8) * sw])
    out = []
    for _ in range(hold):
        f = last.copy()
        f[:126] = 0.0
        for k, h in enumerate(pts):
            xy = (h - mid) * s + target + rng.normal(0, 0.004 * sw, h.shape)
            slot = 63 if k == 0 else 0
            f[slot : slot + 63] = np.concatenate(
                [np.stack([xy[:, 0], xy[:, 1] / aspect], 1), np.zeros((21, 1))], 1
            ).reshape(-1)
        out.append(f)
    return np.array(out, np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=200)
    ap.add_argument("--models", default="models")
    ap.add_argument("--letters", default="", help="letter reader to test (default: the live one)")
    ap.add_argument("--source", default="kartik2112", help="photo set the letter reader never saw")
    ap.add_argument("--set", nargs="*", default=[], help="tuning: LettersModel attributes, e.g. LETTER_ON=0.5")
    args = ap.parse_args()

    import echo.pipeline.realtime as rt
    from echo.pipeline.letters import LettersModel
    from echo.pipeline.realtime import RealtimePipeline

    clock = {"now": 1000.0}
    rt.time = types.SimpleNamespace(
        monotonic=lambda: clock["now"], perf_counter=real_time.perf_counter, time=real_time.time, sleep=real_time.sleep
    )
    pipe = RealtimePipeline(model_path=None, config={"paths": {"model_dir": args.models}}, translate=False)
    if args.letters:
        pipe._letters_models["isl"] = LettersModel(args.letters)
    for kv in args.set:
        k, v = kv.split("=")
        setattr(LettersModel, k, type(getattr(LettersModel, k))(float(v)))
    held = pipe._letters_models["isl"].meta.get("held_out_source")
    if held != args.source:
        print(f"WARNING: the letter reader was not trained without {args.source} (held out: {held})")
    vocab = set(pipe._continuous_models["isl"].labels)

    sp, sd = frames_file("include")
    s_frames = np.load(sp, mmap_mode="r")
    s_idx = [i for i in np.where(sd["split"] == "test")[0] if str(sd["labels"][i]) in vocab]
    L = np.load("data/datasets/isl-alphabet.npz")
    m = L["source"] == args.source
    lp, lpr, ll = L["points"][m], L["present"][m], L["label"][m]
    by_letter = {c: np.where(ll == c)[0] for c in np.unique(ll)}
    letters = sorted(by_letter)
    print(f"{len(s_idx)} ISL test sign clips; letters from {args.source}: {''.join(letters)}")

    rng = np.random.default_rng(11)
    session = pipe.create_session(language="isl")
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
        name = None
        parts = [part1]
        if k % 2 == 0 and len(part1):
            body = _body(clips[0], a)
            n = int(rng.integers(3, 8))
            name = ""
            while len(name) < n:
                c = str(rng.choice(letters))
                if not name or c != name[-1]:
                    name += c
            for c in name:
                j = int(rng.choice(by_letter[c]))
                lf = letter_frames(lp[j], lpr[j], body, a, parts[-1][-1], rng, int(rng.integers(8, 15)))
                parts += [_glide(parts[-1][-1], lf[0], int(rng.integers(4, 8))), lf]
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
        if name is not None:
            spelled_streams += 1
            if spelled:
                found += 1
                got = "".join(spelled).lower().replace(" ", "")
                char_edits += min(edit_distance(got, name), len(name))
                char_total += len(name)
        elif spelled:
            invented += 1
        if len(examples) < 12:
            examples.append(
                (
                    " ".join(ref[: len(before)])
                    + (f" [{name.upper()}] " if name else " ")
                    + " ".join(ref[len(before) :]),
                    " ".join(said) + (f" [{' '.join(spelled)}]" if spelled else ""),
                )
            )
    report = {
        "streams": args.streams,
        "letters_from": args.source,
        "sign_words_caught": round(words_match / max(1, words_ref), 4),
        "said_sign_words_right": round(words_match / max(1, words_said), 4),
        "names_found": round(found / max(1, spelled_streams), 4),
        "letters_right_in_found_names": round(1 - char_edits / max(1, char_total), 4),
        "names_invented_when_none_spelled": round(invented / max(1, args.streams - spelled_streams), 4),
    }
    print(json.dumps(report, indent=1))
    for r_, h in examples:
        print(f"  {r_:50} -> {h}")
    pipe.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
