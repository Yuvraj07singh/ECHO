#!/usr/bin/env python
"""Convert public sign-language datasets into Echo's 189-number frames.

Datasets (both CC BY 4.0; credit them wherever the models are used):

* ``include``  — INCLUDE, Indian Sign Language, 263 words, AI4Bharat / IIT
  Madras (Sridhar et al., ACM MM 2020).  Uses the MediaPipe Holistic poses
  published by AI4Bharat's OpenHands: https://zenodo.org/records/6674324
  Download ``INCLUDE.zip`` into ``data/datasets/include/``.
* ``asl-signs`` — Google Isolated Sign Language Recognition / PopSign ASL
  v1.0, 250 words, 21 Deaf signers (Georgia Tech & Deaf Professional Arts
  Network).  ``kaggle competitions download -c asl-signs -p data/datasets/asl-signs``

* ``asl-fingerspelling`` — Google ASL Fingerspelling: phrases (names,
  addresses, phone numbers, sites) spelled letter by letter by 100+ Deaf
  signers, CC BY 4.0.  Download ``train.csv``, ``character_to_prediction_index.json``
  and some ``train_landmarks/*.parquet`` files into
  ``data/datasets/asl-fingerspelling/`` (zipped is fine).  Labels are the
  spelled phrase, not a word.

Output: ``data/datasets/<name>.npz`` with every clip's frames concatenated::

    frames   float16 (total_frames, 189)   Echo layout, image-normalised x/y
    offsets  int64   (clips + 1,)          clip i = frames[offsets[i]:offsets[i+1]]
    labels   str     (clips,)
    signer   str     (clips,)              person id ("" if unknown)
    split    str     (clips,)              train / test
    aspect   float32 (clips,)              image height / width
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.data.safe_pickle import load_numpy_pickle  # noqa: E402

POSE_IDS = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16]
FACE_IDS = [1, 33, 61, 199, 263, 291, 4, 13, 14, 78]


def _label(word: str) -> str:
    word = re.sub(r"^\s*\d+\s*\.\s*", "", word).strip().lower()
    return re.sub(r"[^\w]+", "_", word).strip("_")


def _save(out: Path, clips, labels, signer, split, aspect) -> None:
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    np.savez(
        out,
        frames=np.concatenate(clips).astype(np.float16, copy=False),
        offsets=offsets,
        labels=np.array(labels),
        signer=np.array(signer),
        split=np.array(split),
        aspect=np.array(aspect, dtype=np.float32),
    )
    print(f"Wrote {len(clips):,} clips, {offsets[-1]:,} frames, {len(set(labels))} signs -> {out}")


def prepare_include(root: Path, out: Path) -> None:
    outer = zipfile.ZipFile(root / "INCLUDE.zip")
    poses = zipfile.ZipFile(io.BytesIO(outer.read("INCLUDE/Pose_Signs.zip")))
    splits = zipfile.ZipFile(io.BytesIO(outer.read("INCLUDE/Train_Test_Split.zip")))
    names = set(poses.namelist())

    clips, labels, signer, split, aspect = [], [], [], [], []
    missing = 0
    for part, fname in (("train", "train_include.csv"), ("test", "test_include.csv")):
        rows = csv.DictReader(io.TextIOWrapper(splits.open(f"Train_Test_Split/{fname}"), encoding="utf-8"))
        for row in rows:
            pkl = "Pose_Signs/" + row["FilePath"].rsplit(".", 1)[0] + ".pkl"
            if pkl not in names:
                missing += 1
                continue
            d = load_numpy_pickle(poses.read(pkl))
            kp = np.asarray(d["keypoints"], dtype=np.float32)  # (T, 75, 3): pose 33, left 21, right 21
            w, h = (float(v) for v in d["vid_shape"])
            if np.nanmax(kp[:, :, 0]) > w * 1.5:  # stored as (h, w)
                w, h = h, w
            kp = np.nan_to_num(kp)
            T = len(kp)
            frames = np.zeros((T, 189), dtype=np.float32)
            norm = np.array([w, h, w], dtype=np.float32)  # MediaPipe z uses the width scale
            for start, src in ((0, kp[:, 33:54]), (63, kp[:, 54:75])):
                pts = src.copy()
                pts[:, :, :2] /= norm[:2]
                present = np.any(src[:, :, :2] != 0, axis=(1, 2))
                pts[~present] = 0.0
                frames[:, start : start + 63] = pts.reshape(T, 63)
            pose = kp[:, POSE_IDS].copy()
            pose[:, :, :2] /= norm[:2]
            frames[:, 126:159] = pose.reshape(T, 33)
            # INCLUDE poses have no face points: left as zeros.
            clips.append(frames)
            labels.append(_label(row["Word"]))
            signer.append("")
            split.append(part)
            aspect.append(h / w)
    # OpenHands stored INCLUDE's pixel coordinates with width and height
    # swapped, so h / w above says "tall portrait video" (1.78) for what are
    # landscape 16:9 videos.  Read the real shape from the body instead: the
    # nose-to-shoulders height is ~0.58 shoulder widths for a person facing
    # the camera (measured on ISL-CSLTR and Echo's own webcam recordings).
    true_aspect = pose_aspect(clips)
    print(f"camera shape from body proportions: height/width = {true_aspect:.3f}")
    aspect = [true_aspect] * len(aspect)
    if missing:
        print(f"({missing} clips listed in the split have no pose file)")
    # The train list writes "thankyou", the test list "thank_you": merge them,
    # keeping the spelling with word breaks.
    spaced = {lab.replace("_", ""): lab for lab in labels if "_" in lab}
    labels = [spaced.get(lab.replace("_", ""), lab) for lab in labels]
    _save(out, clips, labels, signer, split, aspect)


def prepare_asl_signs(root: Path, out: Path, holdout: int) -> None:
    import pandas as pd

    zpath = next(root.glob("*.zip"), None)
    z = zipfile.ZipFile(zpath) if zpath else None

    def read(name: str) -> bytes:
        if z is not None:
            return z.read(name)
        return (root / name).read_bytes()

    meta = pd.read_csv(io.BytesIO(read("train.csv")))
    people = sorted(meta["participant_id"].unique())
    rng = np.random.default_rng(0)
    test_people = set(rng.choice(people, size=holdout, replace=False).tolist())
    print(f"{len(meta):,} clips from {len(people)} signers; held-out signers: {sorted(test_people)}")

    lm_index = None
    clips, labels, signer, split, aspect = [], [], [], [], []
    for i, row in enumerate(meta.itertuples(index=False)):
        df = pd.read_parquet(io.BytesIO(read(row.path)), columns=["frame", "type", "landmark_index", "x", "y", "z"])
        frames_ids = np.sort(df["frame"].unique())
        T = len(frames_ids)
        if lm_index is None:
            # 543 rows per frame in a fixed order: face 468, left hand 21, pose 33, right hand 21.
            first = df[df["frame"] == frames_ids[0]]
            types = first["type"].to_numpy()
            idx = first["landmark_index"].to_numpy()
            pick = []
            for t, ids in (("left_hand", range(21)), ("right_hand", range(21)), ("pose", POSE_IDS), ("face", FACE_IDS)):
                for k in ids:
                    pick.append(int(np.where((types == t) & (idx == k))[0][0]))
            lm_index = np.array(pick)
        xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32).reshape(T, 543, 3)[:, lm_index]
        xyz = np.nan_to_num(xyz)  # undetected parts are NaN -> 0 (Echo's "missing")
        clips.append(xyz.reshape(T, 189).astype(np.float16))  # stored as float16 anyway
        labels.append(_label(row.sign))
        signer.append(str(row.participant_id))
        split.append("test" if row.participant_id in test_people else "train")
        aspect.append(np.nan)  # filled in below
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,}/{len(meta):,}", flush=True)

    # The phones' camera shape isn't recorded: estimate it from faces.
    a = estimate_aspect(clips)
    print(f"Estimated camera aspect (height/width): {a:.3f}")
    _save(out, clips, labels, signer, split, [a] * len(clips))


def fingerspelling_columns() -> list[str]:
    """The parquet columns Echo keeps: both hands, 11 pose and 10 face points (x, y, z)."""
    cols = []
    for part, ids in (("left_hand", range(21)), ("right_hand", range(21)), ("pose", POSE_IDS), ("face", FACE_IDS)):
        for k in ids:
            cols += [f"x_{part}_{k}", f"y_{part}_{k}", f"z_{part}_{k}"]
    return cols


def fingerspelling_test_people(meta, holdout_frac: float = 0.1) -> set:
    """The signers held out for testing: a fixed random tenth of train.csv's participants."""
    people = sorted(meta["participant_id"].unique())
    rng = np.random.default_rng(0)
    return set(rng.choice(people, size=max(1, int(len(people) * holdout_frac)), replace=False).tolist())


def prepare_fingerspelling(root: Path, out: Path, holdout_frac: float = 0.1) -> None:
    import shutil
    import tempfile

    import pandas as pd
    import pyarrow.parquet as pq

    def open_member(name: str):
        plain, zipped = root / name, root / (name + ".zip")
        if plain.exists():
            return plain.open("rb")
        z = zipfile.ZipFile(zipped)
        return z.open(z.namelist()[0])

    with open_member("train.csv") as f:
        meta = pd.read_csv(f)
    meta = meta.set_index("sequence_id")
    people = sorted(meta["participant_id"].unique())
    test_people = fingerspelling_test_people(meta, holdout_frac)
    cols = fingerspelling_columns()

    files = sorted(
        {
            p.name.split(".")[0]
            for p in (root / "train_landmarks").glob("*.parquet*")
            if not p.name.endswith(".kaggle-partial")
        }
    )
    print(f"{len(files)} landmark files; {len(people)} signers, {len(test_people)} held out")
    clips, phrases, signer, split = [], [], [], []
    tmp = Path(tempfile.mkdtemp(prefix="echo-fs-", dir="data"))
    try:
        for n, fid in enumerate(files):
            src = root / "train_landmarks" / f"{fid}.parquet"
            if not src.exists():
                zpath = src.with_name(src.name + ".zip")
                try:
                    with zipfile.ZipFile(zpath) as z:
                        member = z.namelist()[0]
                        with z.open(member) as fin, (tmp / "f.parquet").open("wb") as fout:
                            shutil.copyfileobj(fin, fout, 1 << 24)
                except zipfile.BadZipFile:
                    print(f"  skipping {zpath.name} (incomplete download)")
                    continue
                src = tmp / "f.parquet"
            table = pq.read_table(src, columns=["frame"] + cols, use_pandas_metadata=True)
            df = table.to_pandas()
            del table
            arr = df[cols].to_numpy(dtype=np.float32)
            seq_ids = df.index.to_numpy()
            order = np.argsort(seq_ids, kind="stable")
            seq_ids, arr = seq_ids[order], arr[order]
            starts = np.flatnonzero(np.r_[True, seq_ids[1:] != seq_ids[:-1]])
            ends = np.r_[starts[1:], len(seq_ids)]
            for a, b in zip(starts, ends):
                sid = int(seq_ids[a])
                if sid not in meta.index:
                    continue
                row = meta.loc[sid]
                xyz = np.nan_to_num(arr[a:b]).reshape(b - a, 63, 3)
                clips.append(xyz.reshape(b - a, 189))
                phrases.append(str(row["phrase"]))
                signer.append(str(row["participant_id"]))
                split.append("test" if row["participant_id"] in test_people else "train")
            print(f"  {n + 1}/{len(files)} files, {len(clips):,} phrases", flush=True)
            del df, arr
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    a = estimate_aspect(clips)
    print(f"Estimated camera aspect (height/width): {a:.3f}")
    _save(out, clips, phrases, signer, split, [a] * len(clips))


def pose_aspect(clips) -> float:
    """Camera height/width from body proportions (nose, shoulders).

    (nose-to-shoulders / shoulder width) is ~0.58 in a correctly shaped
    picture; the ratio measured in normalised coordinates, divided by that,
    gives height/width.  Snapped to the common camera shapes.
    """
    ratios = []
    for c in clips[::10]:
        pose = np.asarray(c[:, 126:159], dtype=np.float32).reshape(len(c), 11, 3)
        ok = np.all(pose[:, [0, 5, 6], :2].reshape(len(c), -1) != 0, axis=1)
        if not ok.any():
            continue
        p = pose[ok]
        width = np.abs(p[:, 5, 0] - p[:, 6, 0])
        drop = (p[:, 5, 1] + p[:, 6, 1]) / 2 - p[:, 0, 1]
        good = (width > 1e-3) & (drop > 1e-3)
        ratios.extend((drop[good] / width[good]).tolist())
    est = 0.58 / float(np.median(ratios))
    shapes = [9 / 16, 3 / 4, 4 / 3, 16 / 9]
    near = min(shapes, key=lambda s: abs(np.log(est / s)))
    return near if abs(np.log(est / near)) < np.log(1.2) else est


def estimate_aspect(clips) -> float:
    """Camera height/width from face proportions.

    Outer-eye-corner distance (horizontal) over eye-line-to-chin distance
    (vertical) is ~0.81 for a person facing a known 4:3 webcam (measured on
    Echo's own recordings); the dataset's ratio divided by that gives H/W.
    """
    ratios = []
    for c in clips[::20]:
        face = c[:, 159:189].astype(np.float32).reshape(len(c), 10, 3)
        ok = np.any(face != 0, axis=(1, 2))
        if not ok.any():
            continue
        f = face[ok]
        eyes_dx = np.abs(f[:, 1, 0] - f[:, 4, 0])
        eye_y = (f[:, 1, 1] + f[:, 4, 1]) / 2
        chin_dy = np.abs(f[:, 3, 1] - eye_y)
        good = (eyes_dx > 1e-3) & (chin_dy > 1e-3)
        ratios.extend((eyes_dx[good] / chin_dy[good]).tolist())
    measured = float(np.median(ratios))  # (dx/W) / (dy/H) = true_ratio * H/W
    est = measured / 0.81
    # Cameras come in a few shapes (landscape 4:3 / 16:9, portrait phones):
    # snap to the nearest when close, since faces only give a rough reading.
    shapes = [9 / 16, 3 / 4, 4 / 3, 16 / 9]
    near = min(shapes, key=lambda s: abs(np.log(est / s)))
    return near if abs(np.log(est / near)) < np.log(1.15) else est


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["include", "asl-signs", "asl-fingerspelling"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--holdout-signers", type=int, default=4, help="asl-signs: people kept for testing")
    args = ap.parse_args()
    root = Path(args.root or f"data/datasets/{args.dataset}")
    out = Path("data/datasets") / f"{args.dataset}.npz"
    if args.dataset == "include":
        prepare_include(root, out)
    elif args.dataset == "asl-fingerspelling":
        prepare_fingerspelling(root, out)
    else:
        prepare_asl_signs(root, out, args.holdout_signers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
