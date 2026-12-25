#!/usr/bin/env python
"""ASL Citizen videos -> Echo's 189-number frames (RESEARCH USE ONLY).

ASL Citizen (Microsoft Research, 2023): 83k videos of 2,731 ASL signs by 52
signers, recorded the way Echo's /contribute page works (copy a reference
signer).  Its licence allows research use only, so everything made from it
stays under ``data/research/`` and is never loaded by the live Echo server or
put into a public model.

Videos are read straight out of the zip (no 46 GB extraction), one at a time,
through a scratch folder.  MediaPipe Holistic runs in VIDEO mode (it follows
the hands from frame to frame, like the browser does).  Work is saved per
video, so the script can be stopped and started again.

    python -I scripts/extract_asl_citizen.py extract --zip data/datasets/asl-citizen/ASL_Citizen.zip --workers 16
    python -I scripts/extract_asl_citizen.py pack    --zip data/datasets/asl-citizen/ASL_Citizen.zip

``pack`` writes ``data/research/asl-citizen.npz`` (same layout as the other
datasets; the dataset's own train/val -> train, test -> test, so test signers
are people the model never saw).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp_proc
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "research" / "asl-citizen-frames"
PACKED = ROOT / "data" / "research" / "asl-citizen.npz"
TASK = ROOT / "models" / "mediapipe" / "holistic_landmarker.task"
POSE_IDS = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16]
FACE_IDS = [1, 33, 61, 199, 263, 291, 4, 13, 14, 78]
MAX_SIDE = 640  # MediaPipe works on small images anyway; smaller decode = faster


def _label(gloss: str) -> str:
    g = re.sub(r"\d+$", "", gloss.strip().lower())  # ASL Citizen numbers variants: "HELLO1"
    return re.sub(r"[^\w]+", "_", g).strip("_")


def read_splits(z: zipfile.ZipFile) -> list[dict[str, str]]:
    """Rows of the dataset's split CSVs: video member, gloss, signer, split."""
    videos = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".mp4")}
    rows: list[dict[str, str]] = []
    for name in z.namelist():
        low = name.lower()
        if not low.endswith(".csv") or "split" not in low:
            continue
        part = "test" if "test" in Path(low).stem else "train"  # train + val -> train
        text = z.read(name).decode("utf-8-sig")
        for r in csv.DictReader(io.StringIO(text)):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            video = r.get("video file") or r.get("video_file") or ""
            member = videos.get(Path(video).name)
            if member:
                rows.append(
                    {
                        "member": member,
                        "gloss": r.get("gloss", ""),
                        "signer": r.get("participant id", ""),
                        "split": part,
                    }
                )
    return rows


def _flat(landmarks, ids=None) -> np.ndarray:
    n = len(ids) if ids is not None else 21
    out = np.zeros((n, 3), dtype=np.float32)
    if landmarks:
        pts = landmarks if ids is None else [landmarks[i] if i < len(landmarks) else None for i in ids]
        for k, p in enumerate(pts):
            if p is not None:
                out[k] = (p.x, p.y, p.z)
    return out.reshape(-1)


_landmarker = None
_zip = None


def _make_landmarker():
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    return vision.HolisticLandmarker.create_from_options(opts)


STRIDE = 2  # MediaPipe on every 2nd frame; the frames between are filled in (2x faster)

GROUPS = [(0, 63), (63, 126), (126, 159), (159, 189)]  # left hand, right hand, pose, face


def fill_in(frames: np.ndarray, stride: int) -> np.ndarray:
    """Frames seen every *stride* -> every frame: straight lines between seen frames
    for each body part seen at both ends; a part seen at only one end is kept near it."""
    n = len(frames)
    out = np.zeros(((n - 1) * stride + 1, frames.shape[1]), dtype=np.float32)
    out[::stride] = frames
    for j in range(1, stride):
        w = j / stride
        a, b = frames[:-1], frames[1:]
        mid = np.zeros_like(a)
        for s, e in GROUPS:
            pa, pb = np.any(a[:, s:e] != 0, 1), np.any(b[:, s:e] != 0, 1)
            both = pa & pb
            mid[both, s:e] = a[both, s:e] * (1 - w) + b[both, s:e] * w
            near_a = pa & ~pb if w < 0.5 else np.zeros_like(pa)
            near_b = pb & ~pa if w >= 0.5 else np.zeros_like(pb)
            mid[near_a, s:e] = a[near_a, s:e]
            mid[near_b, s:e] = b[near_b, s:e]
        out[j::stride] = mid
    return out


def video_frames(path: str) -> tuple[np.ndarray, float]:
    """(T, 189) frames and image height/width for one video file."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    landmarker = _make_landmarker()  # fresh per video: VIDEO mode needs rising timestamps
    rows, aspect, k = [], 0.75, 0
    stride = STRIDE if fps >= 24 else 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            aspect = h / w
            if max(h, w) > MAX_SIDE:
                s = MAX_SIDE / max(h, w)
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(k * stride * 1000 / fps)
            )
            rows.append(
                np.concatenate(
                    [
                        _flat(res.left_hand_landmarks),
                        _flat(res.right_hand_landmarks),
                        _flat(res.pose_landmarks, POSE_IDS),
                        _flat(res.face_landmarks, FACE_IDS),
                    ]
                )
            )
            k += 1
            for _ in range(stride - 1):  # skipped frames are filled in below
                cap.grab()
    finally:
        cap.release()
        landmarker.close()
    frames = np.stack(rows) if rows else np.zeros((0, 189), dtype=np.float32)
    if stride > 1 and len(frames) > 1:
        frames = fill_in(frames, stride)
    # Resample to 30 fps (Echo's models and the live stream assume it).
    if len(frames) > 1 and abs(fps - 30.0) > 1.0:
        idx = np.round(np.arange(0, len(frames), fps / 30.0)).astype(int)
        frames = frames[idx[idx < len(frames)]]
    return frames.astype(np.float16), float(aspect)


def _work(args: tuple[str, str, str]) -> tuple[str, int, str]:
    zip_path, member, scratch = args
    out = OUT_DIR / (Path(member).stem + ".npz")
    if out.exists():
        return member, -1, ""
    tmp = Path(scratch) / f"{os.getpid()}.mp4"
    global _zip
    try:
        if _zip is None or _zip.filename != zip_path:  # one open zip per worker (its index is 83k entries)
            _zip = zipfile.ZipFile(zip_path)
        with _zip.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        frames, aspect = video_frames(str(tmp))
        part = out.with_suffix(".part.npz")
        np.savez(part, frames=frames, aspect=np.float32(aspect))
        os.replace(part, out)
        return member, len(frames), ""
    except Exception as exc:  # keep going; report at the end
        return member, 0, f"{type(exc).__name__}: {exc}"
    finally:
        tmp.unlink(missing_ok=True)


def extract(zip_path: str, workers: int, limit: int, test_per_sign: int = 0) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        rows = read_splits(z)
    if not rows:
        print("No split CSVs / videos found in the zip.")
        return 1
    # Order: training videos first, one per sign in turn (then a second per sign, ...),
    # then test videos the same way, so any finished part covers the whole vocabulary.
    turn: dict[tuple[str, str], int] = {}
    ranked = []
    for r in rows:
        key = (r["split"], _label(r["gloss"]))
        turn[key] = turn.get(key, 0) + 1
        ranked.append((r["split"] == "test", turn[key], r["member"]))
    ranked.sort()
    todo = [
        m
        for is_test, n, m in ranked
        if not (is_test and test_per_sign and n > test_per_sign) and not (OUT_DIR / (Path(m).stem + ".npz")).exists()
    ]
    if limit:
        todo = todo[:limit]
    print(f"{len(rows):,} videos in the splits, {len(todo):,} still to do, {workers} workers", flush=True)
    scratch = tempfile.mkdtemp(prefix="echo-aslc-")
    t0, done, failed = time.time(), 0, []
    with mp_proc.Pool(workers, maxtasksperchild=200) as pool:
        for member, _n, err in pool.imap_unordered(_work, [(zip_path, m, scratch) for m in todo], chunksize=4):
            done += 1
            if err:
                failed.append((member, err))
            if done % 200 == 0 or done == len(todo):
                rate = done / (time.time() - t0)
                left = (len(todo) - done) / rate / 3600 if rate else 0
                print(
                    f"{done:,}/{len(todo):,}  {rate:.1f} videos/s  ~{left:.1f} h left  ({len(failed)} failed)",
                    flush=True,
                )
    os.rmdir(scratch)
    for member, err in failed[:20]:
        print("failed:", member, err)
    (OUT_DIR / "_failed.json").write_text(json.dumps(failed, indent=1), encoding="utf-8")
    return 0


def pack(zip_path: str) -> int:
    with zipfile.ZipFile(zip_path) as z:
        rows = read_splits(z)
    clips, labels, signer, split, aspect = [], [], [], [], []
    for r in rows:
        f = OUT_DIR / (Path(r["member"]).stem + ".npz")
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=False)
        fr = d["frames"]
        if len(fr) < 8 or not np.any(fr[:, :126] != 0):
            continue  # no hands found
        clips.append(fr)
        labels.append(_label(r["gloss"]))
        signer.append(r["signer"])
        split.append(r["split"])
        aspect.append(float(d["aspect"]))
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    PACKED.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        PACKED,
        frames=np.concatenate(clips).astype(np.float16),
        offsets=offsets,
        labels=np.array(labels),
        signer=np.array(signer),
        split=np.array(split),
        aspect=np.array(aspect, dtype=np.float32),
        research_only=np.array(True),
    )
    print(
        f"Wrote {PACKED}: {len(clips):,} clips, {len(set(labels)):,} signs, {len(set(signer))} signers "
        f"({split.count('test'):,} test clips from unseen signers). RESEARCH USE ONLY."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "pack", "list"])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 6))
    ap.add_argument("--limit", type=int, default=0, help="extract at most this many videos (for a trial)")
    ap.add_argument("--test-per-sign", type=int, default=6, help="test videos per sign (0 = all)")
    args = ap.parse_args()
    if args.step == "list":
        with zipfile.ZipFile(args.zip) as z:
            names = z.namelist()
            print(len(names), "members;", [n for n in names if not n.lower().endswith(".mp4")][:30])
            rows = read_splits(z)
            print(len(rows), "rows; first:", rows[:2])
        return 0
    return extract(args.zip, args.workers, args.limit, args.test_per_sign) if args.step == "extract" else pack(args.zip)


if __name__ == "__main__":
    sys.exit(main())
