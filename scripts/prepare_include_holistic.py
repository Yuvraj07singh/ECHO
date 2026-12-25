#!/usr/bin/env python
"""INCLUDE re-tracked with today's MediaPipe Holistic -> data/datasets/include.npz.

Source: Kaggle "Indian Sign Language MediaPipe Holistic Landmarks" (swaptr,
MIT): every INCLUDE video (AI4Bharat, CC BY 4.0) run through the current
MediaPipe Holistic Landmarker — the same tracker Echo's browser uses — in
Google's ISLR parquet layout (face 478, pose 33, both hands).  Compared with
the OpenHands poses Echo used before, this adds the face (expressions,
mouthing; and hands near the face are placed against it) and matches live
tracking more closely.

Keeps INCLUDE's official train/test split (``data/datasets/include/INCLUDE.zip``).
The previous file is kept as ``include-openhands.npz``.

    python -I scripts/prepare_include_holistic.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from extract_asl_citizen import FACE_IDS, POSE_IDS  # noqa: E402
from prepare_sign_datasets import _label, pose_aspect  # noqa: E402


def key(w: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"^\s*\d+\.\s*", "", str(w).lower()))


def to_frames(df) -> np.ndarray:
    T = int(df["frame"].max()) + 1 if len(df) else 0
    out = np.zeros((T, 189), np.float32)
    xyz = df[["x", "y", "z"]].to_numpy(np.float32)
    xyz = np.nan_to_num(xyz)
    fr = df["frame"].to_numpy() - int(df["frame"].min())
    idx = df["landmark_index"].to_numpy()
    typ = df["type"].to_numpy()
    for name, start, ids in (
        ("left_hand", 0, None),
        ("right_hand", 63, None),
        ("pose", 126, POSE_IDS),
        ("face", 159, FACE_IDS),
    ):
        m = typ == name
        if not m.any():
            continue
        f, i, p = fr[m], idx[m], xyz[m]
        if ids is None:
            sel = i < 21
            out[f[sel], start + 3 * i[sel]] = p[sel, 0]
            out[f[sel], start + 3 * i[sel] + 1] = p[sel, 1]
            out[f[sel], start + 3 * i[sel] + 2] = p[sel, 2]
        else:
            pos = {v: k for k, v in enumerate(ids)}
            for k_src, k_dst in pos.items():
                s = i == k_src
                out[f[s], start + 3 * k_dst : start + 3 * k_dst + 3] = p[s]
    # a hand seen in only some points of a frame is not seen
    for start in (0, 63):
        h = out[:, start : start + 63].reshape(T, 21, 3)
        bad = np.any(h[:, :, :2] == 0, axis=(1, 2)) & np.any(h[:, :, :2] != 0, axis=(1, 2))
        out[bad, start : start + 63] = 0
    return out


def main() -> int:
    import pandas as pd

    src = next((ROOT / "data/datasets/include-holistic").glob("*.zip"))
    inc = ROOT / "data/datasets/include/INCLUDE.zip"
    out = ROOT / "data/datasets/include.npz"
    old = json.loads((ROOT / "models/isl_signs.json").read_text(encoding="utf-8"))["labels"]
    vocab = {key(w): w for w in old}

    outer = zipfile.ZipFile(inc)
    splits = zipfile.ZipFile(io.BytesIO(outer.read("INCLUDE/Train_Test_Split.zip")))
    part_of: dict[tuple[str, str], str] = {}
    for part, fname in (("train", "train_include.csv"), ("test", "test_include.csv")):
        for row in csv.DictReader(io.TextIOWrapper(splits.open(f"Train_Test_Split/{fname}"), encoding="utf-8")):
            word = key(row["FilePath"].split("/")[-2])
            part_of[(word, Path(row["FilePath"]).stem.lower())] = part

    z = zipfile.ZipFile(src)
    clips, labels, split = [], [], []
    unmatched = 0
    for n in sorted(x for x in z.namelist() if x.endswith(".parquet")):
        parts = n.split("/")
        word = key(parts[-2])
        part = part_of.get((word, Path(n).stem.lower()))
        if part is None:
            unmatched += 1
            continue
        fr = to_frames(pd.read_parquet(io.BytesIO(z.read(n))))
        if len(fr) < 8 or not np.any(fr[:, :126] != 0):
            continue
        clips.append(fr)
        labels.append(vocab.get(word, _label(parts[-2])))
        split.append(part)
    a = pose_aspect(clips)
    offsets = np.zeros(len(clips) + 1, np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    if out.exists() and not (out.with_name("include-openhands.npz")).exists():
        shutil.copy2(out, out.with_name("include-openhands.npz"))
    np.savez(
        out,
        frames=np.concatenate(clips).astype(np.float16),
        offsets=offsets,
        labels=np.array(labels),
        signer=np.array([""] * len(clips)),
        split=np.array(split),
        aspect=np.full(len(clips), a, np.float32),
    )
    sp = np.array(split)
    print(
        f"wrote {out}: {len(clips)} clips, {len(set(labels))} words ({len(set(labels) & set(old))} in the old "
        f"vocabulary), {int((sp == 'train').sum())} train / {int((sp == 'test').sum())} test, "
        f"camera height/width {a:.3f}; {unmatched} files not in the official split"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
