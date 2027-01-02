#!/usr/bin/env python
"""Examples of ASL's fingerspelled letters as single hand shapes, for the held-letter reader.

The spelling reader (``asl_spelling.onnx``) learned fluent spelling, where a letter lasts a few
frames.  People who are learning hold each letter still instead, and then it hears almost nothing.
``scripts/train_isl_letters.py --language asl`` trains a reader for those from:

* ``fsNN``: Google ASL Fingerspelling, already tracked.  The spelling reader lines each phrase's text
  up with its frames; the moment a letter is clearest becomes one example.  Only signers it trained
  on, in groups by signer; its held-out signers become the source ``fs-test``.
* photos: three open ASL alphabet sets, one of which (``danrasband``: many people and rooms) is kept
  for testing.

Output: ``data/datasets/asl-alphabet.npz`` (points, present, label, source), the layout of
``prepare_isl_alphabet.py``.  Downloaded files are untrusted: run with ``python -I``.

    python -I scripts/prepare_asl_letters.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/datasets"
PHOTOS = {"ayuraj": "five", "grassknoted": "big", "danrasband": "test"}
MAX_PHRASES = 28000
MAX_PHOTOS = {"big": 9000}
WORKERS = 3


def align(logp: np.ndarray, ids: list[int]) -> list[int] | None:
    """Viterbi path of a CTC output through its known text -> the clearest step of each character."""
    states = [0]
    for k in ids:
        states += [k, 0]
    T, S = len(logp), len(states)
    if len(ids) > T:
        return None
    score = np.full((T, S), -np.inf, np.float32)
    back = np.zeros((T, S), np.int8)
    emit = logp[:, states]
    score[0, :2] = emit[0, :2]
    skip = np.array([s >= 2 and states[s] != 0 and states[s] != states[s - 2] for s in range(S)])
    for t in range(1, T):
        prev = score[t - 1]
        one = np.r_[-np.inf, prev[:-1]]
        two = np.where(skip, np.r_[-np.inf, -np.inf, prev[:-2]], -np.inf)
        options = np.stack([prev, one, two])
        back[t] = options.argmax(0)
        score[t] = options.max(0) + emit[t]
    s = S - 1 if score[-1, -1] >= score[-1, -2] else S - 2
    if not np.isfinite(score[-1, s]):
        return None
    best: dict[int, tuple[float, int]] = {}
    for t in range(T - 1, -1, -1):
        if states[s] != 0:
            best[s] = max(best.get(s, (-np.inf, -1)), (float(logp[t, states[s]]), t))
        s -= int(back[t, s])
    return [best[2 * i + 1][1] if 2 * i + 1 in best else -1 for i in range(len(ids))]


def _spelled(job: tuple[str, list[int]]):
    """One share of a set's phrases -> letter examples."""
    from echo.pipeline.letters import hands_from_frame
    from echo.pipeline.sequence import active_span, clip_features
    from echo.pipeline.spelling import SpellingModel

    name, rows = job
    model = SpellingModel.load(ROOT / "models", "asl")
    d = np.load(DATA / f"{name}.npz")
    frames = np.load(DATA / f"{name}.frames.npy", mmap_mode="r")
    offsets, labels, signer, split, aspect = (d[k] for k in ("offsets", "labels", "signer", "split", "aspect"))
    chars = {c: i + 1 for i, c in enumerate(model.chars)}
    P, PR, L, S = [], [], [], []
    for i in rows:
        clip = np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float32)
        ids = [chars.get(c, 0) for c in str(labels[i])]
        if not ids or 0 in ids or len(clip) > model.max_frames:
            continue
        feats = clip_features(clip, float(aspect[i]), use_face=model.use_face, length=None)
        if feats is None or len(feats) < 8:
            continue
        logp = model.session.run(None, {model.input_name: feats[None]})[0][0]
        steps = align(logp, ids)
        if steps is None:
            continue
        first, stride = active_span(clip)[0], len(feats) / len(logp)
        for c, t in zip(str(labels[i]), steps):
            if t < 0 or not c.isalpha() or c in "jz" or logp[t, chars[c]] < np.log(0.6):
                continue  # J and Z are movements; unclear moments teach nothing
            at = min(len(clip) - 1, first + int((t + 0.5) * stride))
            pts, pr = hands_from_frame(clip[at], float(aspect[i]))
            if pr.sum() != 1:
                continue
            P.append(pts)
            PR.append(pr)
            L.append(c)
            S.append("fs-test" if split[i] == "test" else f"fs{int(signer[i]) % 4}")
    return P, PR, L, S


def spelled() -> list:
    rng = np.random.default_rng(0)
    jobs = []
    for name in ("asl-fingerspelling", "asl-fingerspelling-more"):
        split = np.load(DATA / f"{name}.npz")["split"]
        rows = rng.permutation(len(split))[: MAX_PHRASES // 2]
        if name == "asl-fingerspelling":
            rows = np.unique(np.r_[rows, np.flatnonzero(split == "test")[:900]])
        jobs += [(name, part.tolist()) for part in np.array_split(rows, WORKERS)]
    with Pool(WORKERS) as pool:
        return pool.map(_spelled, jobs, chunksize=1)


def letter_of(path: str) -> str | None:
    """'…/asl_alphabet_train/A/A12.jpg' -> 'a'; None for digits, 'space', 'del', 'nothing'."""
    folder = Path(path).parent.name.lower()
    return folder if re.fullmatch(r"[a-z]", folder) else None


def _photos(job: tuple[str, str, list[str]]):
    import zipfile

    import cv2
    import mediapipe as mp

    source, zip_path, names = job
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model())),
        num_hands=1,
        min_hand_detection_confidence=0.4,
    )
    P, PR, L = [], [], []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector, zipfile.ZipFile(zip_path) as z:
        for name in names:
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            pad = max(img.shape[:2]) // 4  # the hand often fills the photo; the tracker wants room
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            h, w = img.shape[:2]
            if max(h, w) > 640:
                s = 640 / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            res = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1]))
            )
            if res.hand_landmarks:
                pts = np.zeros((2, 21, 2), np.float32)
                pts[0] = [[p.x, p.y * h / w] for p in res.hand_landmarks[0]]
                P.append(pts)
                PR.append(np.array([True, False]))
                L.append(letter_of(name))
    return P, PR, L, [source] * len(L)


def hand_model() -> Path:
    found = sorted((ROOT / "models/mediapipe").glob("hand_landmarker*.task"))
    if not found:
        raise FileNotFoundError("models/mediapipe/hand_landmarker.task is missing")
    return found[0]


def photos() -> list:
    import zipfile

    jobs = []
    for source, folder in PHOTOS.items():
        for path in (DATA / "asl-alphabet" / folder).glob("*.zip"):
            with zipfile.ZipFile(path) as z:
                names = sorted(n for n in z.namelist() if re.search(r"\.(jpe?g|png)$", n, re.I) and letter_of(n))
            unique = {(Path(n).parent.name.lower(), Path(n).name): n for n in names}  # some sets hold a second copy
            names = sorted(unique.values())
            most = MAX_PHOTOS.get(folder, 10**9)
            names = names[:: max(1, -(-len(names) // most))]  # neighbours in a burst are near-identical
            jobs += [(source, str(path), part.tolist()) for part in np.array_split(names, WORKERS) if len(part)]
    with Pool(WORKERS) as pool:
        return pool.map(_photos, jobs, chunksize=1)


def main() -> int:
    parts = spelled() + photos()
    P, PR, L, S = ([x for part in parts for x in part[k]] for k in range(4))
    print("examples:", dict(sorted(Counter(S).items())))
    print("per letter:", dict(sorted(Counter(L).items())))
    np.savez_compressed(
        DATA / "asl-alphabet.npz",
        points=np.stack(P).astype(np.float32),
        present=np.stack(PR),
        label=np.array(L),
        source=np.array(S),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
