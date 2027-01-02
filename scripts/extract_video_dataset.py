#!/usr/bin/env python
"""Sign videos in a zip -> Echo's 189-number frames, for any word-level dataset.

Supported layouts (``--kind``):

* ``wlasl``   — WLASL (Li et al. 2020; 2,000 ASL words, ~100 signers;
  Computational Use of Data Agreement: research / non-commercial).  Labels,
  signers, splits and sign boundaries come from ``WLASL_v0.3.json``.
* ``folders`` — one folder per word (``.../<word>/<video>``); people are
  guessed from the file name prefix when there is one, and a fixed share of
  videos per word is kept for testing.

Same pipeline as ``extract_asl_citizen.py``: MediaPipe Holistic in VIDEO mode
on every 2nd frame (the rest filled in), 30 fps, one ``.npz`` per video under
``data/research/<name>-frames`` (resumable), then ``pack`` writes
``data/datasets/<name>.npz`` + a memory-mapped ``<name>.frames.npy``.

Downloaded files are untrusted: run with ``python -I``.

    python -I scripts/extract_video_dataset.py extract \
        --zip data/datasets/wlasl/wlasl-processed.zip --kind wlasl --name wlasl
    python -I scripts/extract_video_dataset.py pack \
        --zip data/datasets/wlasl/wlasl-processed.zip --kind wlasl --name wlasl
"""

from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "scripts"))

from extract_asl_citizen import FACE_IDS, MAX_SIDE, POSE_IDS, STRIDE, _flat, _label, _make_landmarker, fill_in  # noqa: E402
from full_speed import full_speed  # noqa: E402

VIDEO = re.compile(r"\.(mp4|mov|avi|mkv|webm)$", re.I)


class Parts(io.RawIOBase):
    """Several files read as one (a zip split with ``split``/``cat`` parts), without joining them on disk."""

    def __init__(self, paths: list[str]) -> None:
        self.files = [open(p, "rb") for p in paths]  # noqa: SIM115 - closed in close()
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.total, self.pos = sum(self.sizes), 0
        self.filename = paths[0]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos

    def readinto(self, b) -> int:
        n, done = len(b), 0
        while done < n and self.pos < self.total:
            i = max(k for k, st in enumerate(self.starts) if st <= self.pos)
            f = self.files[i]
            f.seek(self.pos - self.starts[i])
            chunk = f.read(min(n - done, self.sizes[i] - (self.pos - self.starts[i])))
            if not chunk:
                break
            b[done : done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done

    def close(self) -> None:
        for f in self.files:
            f.close()
        super().close()


def open_zip(path: str) -> zipfile.ZipFile:
    """``path`` may be a glob of split parts (``.../iSign-videos_v1.1_part_*``)."""
    if any(ch in path for ch in "*?"):
        import glob

        parts = sorted(glob.glob(path))
        z = zipfile.ZipFile(io.BufferedReader(Parts(parts), 1 << 20))
        z.filename = parts[0]
        return z
    return zipfile.ZipFile(path)


def rows_for(z: zipfile.ZipFile, kind: str, test_share: float) -> list[dict]:
    """[{member, label, signer, split, start, end}] — start/end in source frames (end -1 = to the end)."""
    names = [n for n in z.namelist() if VIDEO.search(n)]
    rows: list[dict] = []
    if kind == "wlasl":
        meta_name = next(n for n in z.namelist() if n.lower().endswith("wlasl_v0.3.json"))
        by_id = {Path(n).stem: n for n in names}
        for entry in json.loads(z.read(meta_name).decode("utf-8")):
            label = _label(entry["gloss"])
            for inst in entry["instances"]:
                member = by_id.get(str(inst["video_id"]))
                if member:
                    rows.append(
                        {
                            "member": member,
                            "label": label,
                            "signer": f"wlasl:{inst.get('signer_id', '?')}",
                            "split": "test" if inst.get("split") == "test" else "train",
                            "start": int(inst.get("frame_start", 1)),
                            "end": int(inst.get("frame_end", -1)),
                        }
                    )
        return rows
    if kind == "isign":
        # iSign (IIT Kanpur, ACL 2024; CC BY-NC-SA 4.0): uid -> English sentence. Only the chosen videos
        # (select_isign.py -> data/research/isign_priority.json) unless ISIGN_SELECT=all.
        import csv

        sel_path = os.environ.get("ISIGN_SELECT", str(ROOT / "data/research/isign_priority.json"))
        meta_dir = Path(z.filename).resolve().parent
        with open(meta_dir / "iSign_v1.1.csv", encoding="utf-8") as fh:
            texts = {r["uid"]: r["text"] for r in csv.DictReader(fh)}
        chosen = set(texts) if sel_path == "all" else set(json.loads(Path(sel_path).read_text(encoding="utf-8")))
        for n in names:
            uid = Path(n).stem
            if uid in chosen and uid in texts:
                rows.append(
                    {"member": n, "label": texts[uid], "signer": "isign", "split": "train", "start": 1, "end": -1}
                )
        return rows
    if kind == "cislr":
        # CISLR (IIT Kanpur, EMNLP 2022): dataset.csv (uid, gloss) next to the zip's folder; test.csv = the
        # one-shot test videos (other signers), the rest are the one-example-per-word prototypes.
        import csv

        meta_dir = Path(z.filename).resolve().parents[1]
        with open(meta_dir / "test.csv", encoding="utf-8") as fh:
            test = {r["uid"] for r in csv.DictReader(fh)}
        by_stem = {Path(n).stem: n for n in names}
        with open(meta_dir / "dataset.csv", encoding="utf-8") as fh:
            meta_rows = list(csv.DictReader(fh))
        for r in meta_rows:
            member = by_stem.get(r["uid"])
            if member:
                rows.append(
                    {
                        "member": member,
                        "label": _label(r["gloss"]),
                        "signer": f"cislr:{r['uid'].split('_')[0]}",
                        "split": "test" if r["uid"] in test else "train",
                        "start": 1,
                        "end": -1,
                    }
                )
        return rows
    for n in names:
        parts = n.split("/")
        if len(parts) < 2 or "sample videos" in n.lower():
            continue  # reference copies, not takes
        if re.search(r"_(left|right)_tilt$", Path(n).stem, re.I):
            continue  # rotated copies of a take (Echo makes its own); would leak into the test split
        label = _label(parts[-2])
        stem = Path(n).stem
        m = re.match(r"([A-Za-z]+)[_\-]", stem)
        signer = m.group(1).lower() if m else "?"
        h = int(hashlib.sha256(n.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rows.append(
            {
                "member": n,
                "label": label,
                "signer": f"{signer}",
                "split": "test" if h < test_share else "train",
                "start": 1,
                "end": -1,
            }
        )
    return rows


def video_frames(path: str, start: int = 1, end: int = -1) -> tuple[np.ndarray, float]:
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    last = end if end and end > 0 else 10**9
    pos = max(1, start)
    landmarker = _make_landmarker()
    rows, aspect, k = [], 0.75, 0
    stride = STRIDE if fps >= 24 else 1
    try:
        while pos <= last:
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
            pos += 1
            for _ in range(stride - 1):
                if pos > last:
                    break
                cap.grab()
                pos += 1
    finally:
        cap.release()
        landmarker.close()
    frames = np.stack(rows) if rows else np.zeros((0, 189), dtype=np.float32)
    if stride > 1 and len(frames) > 1:
        frames = fill_in(frames, stride)
    if len(frames) > 1 and abs(fps - 30.0) > 1.0:
        idx = np.round(np.arange(0, len(frames), fps / 30.0)).astype(int)
        frames = frames[idx[idx < len(frames)]]
    return frames.astype(np.float16), float(aspect)


_zip = None


def _out(out_dir: Path, row: dict) -> Path:
    tag = "" if row["start"] <= 1 and row["end"] == -1 else f"_{row['start']}_{row['end']}"
    safe = re.sub(r"[^\w\-]+", "_", row["member"])[-120:]
    return out_dir / f"{safe}{tag}.npz"


def _work(args: tuple[str, dict, str, str]) -> tuple[str, int, str]:
    global _zip
    zip_path, row, out_dir, scratch = args
    out = _out(Path(out_dir), row)
    if out.exists():
        return row["member"], -1, ""
    tmp = Path(scratch) / f"{os.getpid()}{Path(row['member']).suffix}"
    try:
        if _zip is None or getattr(_zip, "echo_source", None) != zip_path:
            _zip = open_zip(zip_path)
            _zip.echo_source = zip_path
        with _zip.open(row["member"]) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        frames, aspect = video_frames(str(tmp), row["start"], row["end"])
        part = out.with_suffix(".part.npz")
        np.savez(part, frames=frames, aspect=np.float32(aspect))
        os.replace(part, out)
        return row["member"], len(frames), ""
    except Exception as exc:
        return row["member"], 0, f"{type(exc).__name__}: {exc}"
    finally:
        tmp.unlink(missing_ok=True)


def extract(zip_path: str, kind: str, name: str, workers: int, test_share: float) -> int:
    out_dir = ROOT / "data" / "research" / f"{name}-frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open_zip(zip_path) as z:
        rows = rows_for(z, kind, test_share)
    todo = [r for r in rows if not _out(out_dir, r).exists()]
    print(
        f"{len(rows):,} videos ({len({r['label'] for r in rows}):,} words), {len(todo):,} to do, {workers} workers",
        flush=True,
    )
    scratch = tempfile.mkdtemp(prefix=f"echo-{name}-")
    t0, done, failed = time.time(), 0, []
    with mp_proc.Pool(workers, initializer=full_speed, maxtasksperchild=200) as pool:
        for member, _n, err in pool.imap_unordered(
            _work, [(zip_path, r, str(out_dir), scratch) for r in todo], chunksize=4
        ):
            done += 1
            if err:
                failed.append((member, err))
            if done % 200 == 0 or done == len(todo):
                rate = done / (time.time() - t0)
                print(
                    f"{done:,}/{len(todo):,}  {rate:.1f} videos/s  "
                    f"~{(len(todo) - done) / max(rate, 1e-6) / 3600:.1f} h "
                    f"left  ({len(failed)} failed)",
                    flush=True,
                )
    os.rmdir(scratch)
    (out_dir / "_failed.json").write_text(json.dumps(failed, indent=1), encoding="utf-8")
    return 0


def pack(zip_path: str, kind: str, name: str, test_share: float) -> int:
    out_dir = ROOT / "data" / "research" / f"{name}-frames"
    with open_zip(zip_path) as z:
        rows = rows_for(z, kind, test_share)
    keep, lens, aspects = [], [], []
    for r in rows:
        f = _out(out_dir, r)
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=False)
        fr = d["frames"]
        if len(fr) < 8 or not np.any(fr[:, :126] != 0):
            continue
        keep.append((r, f))
        lens.append(len(fr))
        aspects.append(float(d["aspect"]))
    offsets = np.zeros(len(keep) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    out = ROOT / "data" / "datasets" / f"{name}.npz"
    frames_out = out.with_suffix(".frames.npy")
    tmp = frames_out.with_suffix(".part.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(int(offsets[-1]), 189))
    for k, (_, f) in enumerate(keep):
        mm[offsets[k] : offsets[k + 1]] = np.load(f, allow_pickle=False)["frames"]
    mm.flush()
    del mm
    split = np.array([r["split"] for r, _ in keep])
    np.savez(
        out,
        offsets=offsets,
        labels=np.array([r["label"] for r, _ in keep]),
        signer=np.array([r["signer"] for r, _ in keep]),
        split=split,
        aspect=np.array(aspects, dtype=np.float32),
        non_commercial=np.array(kind in ("wlasl", "isign")),
    )
    tmp.replace(frames_out)
    print(
        f"wrote {out}: {len(keep):,} clips, {len({r['label'] for r, _ in keep}):,} words, "
        f"{int((split == 'train').sum()):,} train / {int((split == 'test').sum()):,} test"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "pack", "list"])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--kind", required=True, choices=["wlasl", "folders", "cislr", "isign"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test-share", type=float, default=0.15, help="folders: share of videos kept for testing")
    args = ap.parse_args()
    if args.step == "list":
        with open_zip(args.zip) as z:
            rows = rows_for(z, args.kind, args.test_share)
        words = {}
        for r in rows:
            words[r["label"]] = words.get(r["label"], 0) + 1
        print(
            f"{len(rows):,} videos, {len(words):,} words, signers {len({r['signer'] for r in rows})}; e.g.",
            rows[:2],
            sorted(words.items(), key=lambda kv: -kv[1])[:15],
        )
        return 0
    if args.step == "extract":
        return extract(args.zip, args.kind, args.name, args.workers, args.test_share)
    return pack(args.zip, args.kind, args.name, args.test_share)


if __name__ == "__main__":
    sys.exit(main())
