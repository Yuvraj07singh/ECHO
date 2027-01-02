#!/usr/bin/env python
"""Turn the videos of ``fetch_isl_more.py``, once tracked and packed, into training data.

``signs``    Drops dictionary clips that are the same recording as a test clip (CISLR and the
             dictionaries share some videos), so no test clip is ever trained on.  Joins what is
             left into ``data/datasets/isl-dictionaries.npz`` (+ ``.frames.npy``).
``letters``  Takes the hands at the middle of every timed letter of ISL-Fingerspelling and adds
             them to the letter photos -> ``data/datasets/isl-alphabet-real.npz``.  Its split by
             signer gives a test on people the reader never saw (``isl-letters-test.npz``).

    python scripts/prepare_isl_more.py signs
    python scripts/prepare_isl_more.py letters
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/datasets"
DICTIONARIES = ("isl-gov", "isl-bridge")


def load(name: str):
    d = np.load(DATA / f"{name}.npz")
    return d, np.load(DATA / f"{name}.frames.npy", mmap_mode="r")


def shape(frames: np.ndarray, n: int = 24) -> np.ndarray | None:
    """A clip's wrist and elbow paths at ``n`` even steps of its signing part, free of camera zoom."""
    f = np.asarray(frames, dtype=np.float32)
    on = np.flatnonzero((f[:, :126] != 0).any(1))
    if len(on) < 6:
        return None
    pose = f[on[0] : on[-1] + 1, 126:159].reshape(-1, 11, 3)[:, :, :2]
    pose = pose[np.linspace(0, len(pose) - 1, n).round().astype(int)]
    left, right = pose[:, 5], pose[:, 6]
    size = np.median(np.linalg.norm(left - right, axis=1)) + 1e-6
    return ((pose[:, 5:] - np.median((left + right) / 2, axis=0)) / size).ravel()


def signs() -> None:
    ct, ctf = load("cislr")
    tests: dict[str, list[np.ndarray]] = {}
    for i in np.flatnonzero(ct["split"] == "test"):
        s = shape(ctf[ct["offsets"][i] : ct["offsets"][i + 1]])
        if s is not None:
            tests.setdefault(str(ct["labels"][i]), []).append(s)
    clips, labels, signer, split, aspect, near = [], [], [], [], [], []
    dropped = Counter()
    for name in DICTIONARIES:
        d, fr = load(name)
        for i in range(len(d["labels"])):
            f, lab = np.asarray(fr[d["offsets"][i] : d["offsets"][i + 1]]), str(d["labels"][i])
            s = shape(f)
            if s is None:
                dropped[f"{name} no signing"] += 1
                continue
            gap = min((float(np.abs(s - t).mean()) for t in tests.get(lab, [])), default=9.0)
            near.append(gap)
            if gap < SAME_RECORDING:
                dropped[f"{name} same as a test clip"] += 1
                continue
            clips.append(f)
            labels.append(lab)
            signer.append(name)
            split.append(str(d["split"][i]))
            aspect.append(float(d["aspect"][i]))
    hist, edges = np.histogram(
        [g for g in near if g < 9], bins=[0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 9]
    )
    print("distance to the nearest test clip of the same word:", dict(zip(edges.round(2).tolist(), hist.tolist())))
    print("dropped:", dict(dropped))
    offsets = np.r_[0, np.cumsum([len(c) for c in clips])].astype(np.int64)
    np.save(DATA / "isl-dictionaries.frames.npy", np.concatenate(clips).astype(np.float16))
    np.savez(
        DATA / "isl-dictionaries.npz",
        offsets=offsets,
        labels=np.array(labels),
        signer=np.array(signer),
        split=np.array(split),
        aspect=np.array(aspect, dtype=np.float32),
        non_commercial=np.array(False),
    )
    print(f"isl-dictionaries: {len(clips)} clips of {len(set(labels))} words, {dict(Counter(zip(signer, split)))}")


SAME_RECORDING = 0.06  # mean path difference in shoulder widths; two takes of a sign differ far more


def letters() -> None:
    import zipfile

    import cv2

    from echo.pipeline.letters import hands_from_frame

    more = DATA / "isl-more"
    with open(more / "spelling/signer_split.csv", encoding="utf-8", newline="") as f:
        people = {r["uid"]: (r["signer"], r["split"]) for r in csv.DictReader(f)}
    marks: dict[str, list] = {}
    with open(more / "spelling/letter_annotations.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if len(r["letter"]) == 1 and r["letter"].isalpha() and r["letter"].isascii():
                marks.setdefault(r["uid"], []).append((r["letter"].lower(), int(r["start_frame"]), int(r["end_frame"])))
    old = np.load(DATA / "isl-alphabet.npz")
    P, PR, L, T = [], [], [], []
    tmp = more / "fps.mp4"
    with zipfile.ZipFile(more / "isl-spelling.zip") as z:
        for uid, letter_marks in marks.items():
            tracked = ROOT / f"data/research/isl-spelling-frames/spelled_{uid}_mp4.npz"
            if uid not in people or not tracked.exists():
                continue
            d = np.load(tracked)
            frames, aspect = d["frames"], float(d["aspect"])
            tmp.write_bytes(z.read(f"spelled/{uid}.mp4"))
            cap = cv2.VideoCapture(str(tmp))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            rate = 30.0 / fps if abs(fps - 30.0) > 1.0 else 1.0  # tracked frames are at 30 a second
            test = people[uid][1] == "test"
            for letter, a, b in letter_marks:
                spots = (0.5,) if test else (0.35, 0.5, 0.65)
                for j in {int(round((a + (b - a) * s) * rate)) for s in spots}:
                    if j >= len(frames):
                        continue
                    pts, pr = hands_from_frame(frames[j], aspect)
                    if pr.any():
                        P.append(pts)
                        PR.append(pr)
                        L.append(letter)
                        T.append(test)
    tmp.unlink(missing_ok=True)
    P, PR, L, T = np.stack(P), np.stack(PR), np.array(L), np.array(T)
    use = ~T & np.isin(L, np.unique(old["label"]))
    np.savez(
        DATA / "isl-alphabet-real.npz",
        points=np.concatenate([old["points"], P[use]]),
        present=np.concatenate([old["present"], PR[use]]),
        label=np.concatenate([old["label"], L[use]]),
        source=np.concatenate([old["source"], np.full(use.sum(), "islfs")]),
    )
    np.savez(DATA / "isl-letters-test.npz", points=P[T], present=PR[T], label=L[T])
    who = {k: len({people[u][0] for u in marks if u in people and people[u][1] == k}) for k in ("train", "test")}
    print(f"letters: {use.sum():,} moments to train on, {T.sum():,} to test on; signers {who}")


if __name__ == "__main__":
    {"signs": signs, "letters": letters}[sys.argv[1]]()
