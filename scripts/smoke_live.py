#!/usr/bin/env python
"""End-to-end check of a *running* Echo server, the way a browser uses it.

Streams real held-out sign clips (landmarks of signers the model was tested
on) over ``/ws/translate`` at camera speed (30 fps), with face expression
scores, and prints what Echo says, each finished sentence, and the final
(translated) sentence.  Signs are grouped into "sentences" with pauses, and
the brows are raised on the last sign of every other sentence, so each
sentence should come back as a statement or a question.

    python scripts/smoke_live.py --language isl --sentences 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.pipeline.expression import FACE_CHANNELS  # noqa: E402
from echo.pipeline.sequence import active_span  # noqa: E402

FPS = 30


def face(**cues) -> list[float]:
    v = np.full(len(FACE_CHANNELS), 0.05)
    for k, val in cues.items():
        v[FACE_CHANNELS.index(k)] = val
    return [round(float(x), 3) for x in v]


NEUTRAL = face()
BROWS_UP = face(browInnerUp=0.7, browOuterUpLeft=0.6, browOuterUpRight=0.6)


async def run(args) -> int:
    import websockets

    d = np.load(f"data/datasets/{args.dataset}.npz")
    frames, offsets, labels, split, aspect = d["frames"], d["offsets"], d["labels"], d["split"], d["aspect"]
    known = set(json.loads(Path(f"models/{args.language}_signs.json").read_text(encoding="utf-8"))["labels"])
    rng = np.random.default_rng(args.seed)
    test = [i for i in np.where(split == "test")[0] if str(labels[i]) in known]
    picks = rng.choice(test, size=args.sentences * args.words, replace=False)
    empty = [0.0] * 189

    url = f"ws://{args.host}/ws/translate"
    async with websockets.connect(url, origin=f"http://{args.host}", max_size=2**22) as ws:
        await ws.send(
            json.dumps(
                {"sign_language": args.language, "target_languages": ["hi"], "video_aspect": float(aspect[picks[0]])}
            )
        )
        replies: list[dict] = []

        async def reader():
            async for msg in ws:
                replies.append(json.loads(msg))

        task = asyncio.create_task(reader())
        clock = time.perf_counter()

        async def send(vec, fc):
            nonlocal clock
            await ws.send(json.dumps({"landmarks": vec, "face": fc}))
            clock += 1 / FPS
            await asyncio.sleep(max(0.0, clock - time.perf_counter()))

        for _ in range(FPS):  # one second of resting face, no hands
            await send(empty, NEUTRAL)
        expected = []
        for s in range(args.sentences):
            question = s % 2 == 1
            group = picks[s * args.words : (s + 1) * args.words]
            expected.append(([str(labels[i]) for i in group], question))
            for n, i in enumerate(group):
                fc = BROWS_UP if (question and n == len(group) - 1) else NEUTRAL
                clip = frames[offsets[i] : offsets[i + 1]].astype(np.float32)
                span = active_span(clip)  # recordings start/end with hands out of view
                if span:
                    clip = clip[span[0] : span[1]]
                await ws.send(json.dumps({"video_aspect": float(aspect[i])}))  # each camera differs
                for f in clip:
                    await send([round(float(x), 5) for x in f], fc)
                for _ in range(8):  # hands drop briefly between signs
                    await send(empty, NEUTRAL)
            for _ in range(int(2.5 * FPS)):  # pause: the sentence should finish
                await send(empty, NEUTRAL)
        await asyncio.sleep(4)  # let the translated sentences arrive
        task.cancel()

    said = [r["sign"] for r in replies if r.get("commit")]
    sentences = [r["sentence"] for r in replies if r.get("sentence")]
    finals = {r["id"]: r for r in replies if r.get("type") == "sentence_final"}
    errors = [r for r in replies if r.get("error")]
    lat = [r["latency_ms"] for r in replies if "latency_ms" in r]

    print(
        f"\nframes answered: {len(replies)}   errors: {len(errors)}   "
        f"server latency: median {np.median(lat):.1f} ms, max {max(lat):.1f} ms"
    )
    signed = [w for words, _ in expected for w in words]
    right = sum(1 for w in signed if w in said)
    print(
        f"signs streamed: {len(signed)}   spoken: {len(said)}   right: {right}   "
        f"wrong: {sum(1 for w in said if w not in signed)}"
    )
    print(f"signed: {' '.join(signed)}")
    print(f"said:   {' '.join(said)}\n")
    for k, (words, question) in enumerate(expected):
        s = sentences[k] if k < len(sentences) else None
        print(f"Sentence {k + 1}  signed: {' '.join(words).upper()}{'  (brows raised)' if question else ''}")
        if s is None:
            print("   -> no sentence came back")
            continue
        f = finals.get(s["id"], {})
        mark = "OK " if (s["text"].endswith("?") == question) else "!! "
        print(f"   -> {mark}{s['text']!r}   mood={s.get('mood')} question={s.get('question')}")
        if f:
            print(
                f"      final ({f.get('source')}): {f.get('text')!r}   "
                f"hindi: {f.get('translation', {}).get('hi', '-')!r}"
            )
    return 0 if not errors and sentences else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost:8000")
    ap.add_argument("--dataset", default="include")
    ap.add_argument("--language", default="isl")
    ap.add_argument("--sentences", type=int, default=4)
    ap.add_argument("--words", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
