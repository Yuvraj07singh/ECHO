#!/usr/bin/env python
"""ISL fingerspelling letters (A-Z) -> two-hand landmark arrays.

Three openly available sets from different people, so one can be held out as
"people the model never saw":

* ``eraakash``  - Kaggle "Indian Sign Language Hand Landmarks Dataset"
  (CC BY-SA 4.0): ~50k MediaPipe two-hand landmark rows, A-Z.
* ``kartik2112`` - Kaggle "Indian Sign Language Translation Letters n Digits"
  (ODbL 1.0): photos, A-Z (no H, J, V) + digits.
* ``priyavshah`` - Kaggle "Indian Sign Language alphabet dataset (A-Z)"
  (CC0 1.0): photos, 50 per letter.

Photos are run through MediaPipe's hand landmarker (two hands).  Output:
``data/datasets/isl-alphabet.npz`` with

* ``points``  (N, 2, 21, 2) isotropic x/y (y scaled by height/width), hands
  ordered left-to-right *in the image*; a missing hand is all zeros
* ``present`` (N, 2) bool
* ``label``   (N,) "a".."z"
* ``source``  (N,) which dataset

Downloaded files are untrusted: run with ``python -I``.

    python -I scripts/prepare_isl_alphabet.py
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "datasets" / "isl-alphabet"
CSV_ASPECT = 0.75  # eraakash rows are normalised image coords; webcam 4:3 assumed
MAX_PHOTOS = 12000  # per set
# eraakash is read from its CSV; prekshapalva photos already have landmarks drawn on them (no detections)
SKIP = {"eraakash", "prekshapalva"}


def _order(hands: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Up to two (21, 2) hands -> (2, 21, 2) left-to-right in the image, present flags."""
    hands = sorted(hands, key=lambda h: float(h[:, 0].mean()))[:2]
    pts = np.zeros((2, 21, 2), np.float32)
    present = np.zeros(2, bool)
    for k, h in enumerate(hands):
        pts[k], present[k] = h, True
    return pts, present


def from_csv(path: Path):
    pts, pres, labs = [], [], []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        lx = [head.index(f"left_hand_x_{i}") for i in range(21)]
        ly = [head.index(f"left_hand_y_{i}") for i in range(21)]
        rx = [head.index(f"right_hand_x_{i}") for i in range(21)]
        ry = [head.index(f"right_hand_y_{i}") for i in range(21)]
        for row in r:
            k = int(row[0])
            if not 0 <= k < 26:
                continue
            hands = []
            for xs, ys in ((lx, ly), (rx, ry)):
                x = np.array([float(row[i]) for i in xs], np.float32)
                y = np.array([float(row[i]) for i in ys], np.float32)
                if np.all(x == -1) or np.all(x == 0):
                    continue
                hands.append(np.stack([x, y * CSV_ASPECT], 1))
            if not hands:
                continue
            p, pr = _order(hands)
            pts.append(p)
            pres.append(pr)
            labs.append(chr(ord("a") + k))
    return pts, pres, labs


def from_images(zip_path: Path, letter_of, detector):
    import cv2
    import mediapipe as mp

    pts, pres, labs = [], [], []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if re.search(r"\.(jpe?g|png)$", n, re.I))
        if len(names) > MAX_PHOTOS:  # big sets are webcam bursts: near-identical neighbours
            names = names[:: -(-len(names) // MAX_PHOTOS)]
        for i, name in enumerate(names):
            lab = letter_of(name)
            if lab is None:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if max(h, w) > 960:  # big photos: detection doesn't need full size
                s = 960 / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            res = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1]))
            )
            hands = [np.array([[p.x, p.y * h / w] for p in lm], np.float32) for lm in res.hand_landmarks]
            if hands:
                p, pr = _order(hands)
                pts.append(p)
                pres.append(pr)
                labs.append(lab)
            if (i + 1) % 500 == 0:
                print(f"  {zip_path.parent.name}: {i + 1}/{len(names)} photos, {len(labs)} with hands", flush=True)
    return pts, pres, labs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "datasets" / "isl-alphabet.npz"))
    args = ap.parse_args()

    from mediapipe.tasks.python import BaseOptions, vision

    detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ROOT / "models" / "mediapipe" / "hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
    )

    def folder_letter(name: str):
        # the nearest folder named after one letter (some sets nest train/test folders)
        for part in reversed(name.split("/")[:-1]):
            part = part.strip().lower()
            if re.fullmatch(r"[a-z]", part):
                return part
        return None

    sources = []
    sources.append(("eraakash", from_csv(DATA / "eraakash" / "Indian Sign Language Gesture Landmarks.csv")))
    print(f"eraakash: {len(sources[-1][1][2])} rows", flush=True)
    for name in sorted(p.name for p in DATA.iterdir() if p.is_dir() and p.name not in SKIP):
        zips = sorted((DATA / name).glob("*.zip"))
        if zips:
            cache = ROOT / "data" / "processed" / f"isl-alphabet-{name}.npz"
            if cache.exists() and cache.stat().st_mtime > zips[0].stat().st_mtime:
                c = np.load(cache)
                got = (list(c["points"]), list(c["present"]), c["label"].tolist())
            else:
                got = from_images(zips[0], folder_letter, detector)
                if got[2]:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        cache, points=np.stack(got[0]), present=np.stack(got[1]), label=np.array(got[2])
                    )
            sources.append((name, got))
            print(f"{name}: {len(sources[-1][1][2])} photos with hands", flush=True)

    pts, pres, labs, src = [], [], [], []
    for name, (p, pr, lab) in sources:
        pts += p
        pres += pr
        labs += lab
        src += [name] * len(lab)
    np.savez_compressed(
        args.out, points=np.stack(pts), present=np.stack(pres), label=np.array(labs), source=np.array(src)
    )
    print(f"wrote {args.out}: {len(labs)} examples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
