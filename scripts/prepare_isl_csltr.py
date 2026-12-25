#!/usr/bin/env python
"""ISL-CSLTR sentence videos -> Echo's 189-number frames (CC BY 4.0).

ISL-CSLTR (Elakkiya R. & Natarajan B., Mendeley Data 2021,
doi:10.17632/kcmpdxky7p.1): 100 everyday ISL sentences signed continuously,
687 videos, with the sign glosses of each sentence.  Echo uses it to test the
continuous reader on *real* fluent signing (not stitched clips).

    python -I scripts/prepare_isl_csltr.py --zip data/datasets/isl-csltr/isl-csltr-indian-sign-language-dataset.zip

Writes ``data/datasets/isl-csltr.npz``: frames, offsets, sentence, gloss
(space-separated, lower case), aspect, video (file name).
"""

from __future__ import annotations

import argparse
import csv
import io
import multiprocessing as mp_proc
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_asl_citizen import video_frames  # noqa: E402  (MediaPipe Holistic, VIDEO mode, 30 fps)

ROOT = "ISL_CSLRT_Corpus/ISL_CSLRT_Corpus/"
OUT = Path(__file__).resolve().parents[1] / "data" / "datasets" / "isl-csltr.npz"
FIXES = {"congratulatiions": "congratulations", "donot": "do_not"}


def _gloss(text: str) -> str:
    words = [re.sub(r"[^a-z]", "", w.lower()) for w in text.split()]
    return " ".join(FIXES.get(w, w) for w in words if w)


def _work(args):
    zip_path, member, scratch = args
    tmp = Path(scratch) / f"{os.getpid()}{Path(member).suffix.lower()}"
    try:
        with zipfile.ZipFile(zip_path) as z, z.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        frames, aspect = video_frames(str(tmp))
        return member, frames, aspect, ""
    except Exception as exc:
        return member, None, 0.0, f"{type(exc).__name__}: {exc}"
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 8))
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip) as z:
        text = z.read(ROOT + "corpus_csv_files/ISL Corpus sign glosses.csv").decode("utf-8-sig", "replace")
        gloss = {
            r[0].strip().lower(): _gloss(r[1])
            for r in csv.reader(io.StringIO(text))
            if len(r) >= 2 and r[0].strip() and r[0] != "Sentence"
        }
        videos = [
            n
            for n in z.namelist()
            if n.startswith(ROOT + "Videos_Sentence_Level/") and n.lower().endswith((".mp4", ".mov", ".avi", ".mts"))
        ]
    todo = []
    for v in videos:
        sentence = v.split("/")[3].strip().lower()
        if sentence in gloss:
            todo.append((v, sentence))
    print(
        f"{len(videos)} videos, {len(todo)} with a known sentence, {len(gloss)} sentences, {args.workers} workers",
        flush=True,
    )

    scratch = tempfile.mkdtemp(prefix="echo-csltr-")
    sent_of = dict(todo)
    clips, sentences, glosses, aspects, names, failed = [], [], [], [], [], []
    with mp_proc.Pool(args.workers) as pool:
        for k, (member, frames, aspect, err) in enumerate(
            pool.imap_unordered(_work, [(args.zip, v, scratch) for v, _ in todo])
        ):
            if err or frames is None or len(frames) < 8:
                failed.append((member, err or "too short"))
            else:
                s = sent_of[member]
                clips.append(frames)
                sentences.append(s)
                glosses.append(gloss[s])
                aspects.append(aspect)
                names.append(Path(member).name)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(todo)}", flush=True)
    os.rmdir(scratch)
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    np.savez(
        OUT,
        frames=np.concatenate(clips).astype(np.float16),
        offsets=offsets,
        sentence=np.array(sentences),
        gloss=np.array(glosses),
        aspect=np.array(aspects, dtype=np.float32),
        video=np.array(names),
    )
    print(f"Wrote {OUT}: {len(clips)} videos ({len(failed)} failed)")
    for m, e in failed[:10]:
        print("  failed:", m, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
