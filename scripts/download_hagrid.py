#!/usr/bin/env python
"""Download HaGRID hand landmarks and pack them for training.

HaGRID v2 (https://github.com/hukenovs/hagrid) is a public dataset of ~1M
photos of real people making hand gestures, each hand auto-annotated with
MediaPipe's 21 landmarks.  Echo only needs those landmarks, not the photos,
so this script reads individual JSON files straight out of the 719 MB remote
annotations archive with HTTP range requests (about 65 MB per split for val,
100 MB for test) and writes one compact file::

    data/hagrid/hagrid_landmarks.npz
        points  float32 (N, 21, 2)  isotropic x/y (see below)
        gesture str     (N,)        HaGRID gesture of that hand
        user    str     (N,)        anonymised HaGRID user id
        split   str     (N,)        val / test / train

Licence: HaGRID is released under a variant of CC BY-SA 4.0
(https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf).
Models trained on it must credit it; read the licence before commercial use.

Usage::

    python scripts/download_hagrid.py                 # val + test splits
    python scripts/download_hagrid.py --splits val test train
"""

from __future__ import annotations

import argparse
import io
import json
import ssl
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)

GESTURES = [
    "call",
    "dislike",
    "fist",
    "four",
    "grabbing",
    "grip",
    "hand_heart",
    "hand_heart2",
    "holy",
    "like",
    "little_finger",
    "middle_finger",
    "mute",
    "no_gesture",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "point",
    "rock",
    "stop",
    "stop_inverted",
    "take_picture",
    "three",
    "three2",
    "three3",
    "three_gun",
    "thumb_index",
    "thumb_index2",
    "timeout",
    "two_up",
    "two_up_inverted",
    "xsign",
]

# Photos were taken on phones held either way up, and the landmarks are
# normalised to the photo's width and height, so a hand in a portrait photo
# looks squashed vertically.  Each person's orientation is inferred from the
# shape of all their hand boxes (98% of a person's photos agree), and y is
# rescaled so x and y share units.  The two groups differ by ~2x in aspect.
PORTRAIT_Y_SCALE = 1.6
LANDSCAPE_Y_SCALE = 0.79


class _HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.ctx = ssl.create_default_context()
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "echo-dataset-fetch"})
        with urllib.request.urlopen(req, context=self.ctx, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b) -> int:  # type: ignore[override]
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}", "User-Agent": "echo-dataset-fetch"},
        )
        last: Exception | None = None
        for _ in range(4):
            try:
                with urllib.request.urlopen(req, context=self.ctx, timeout=300) as r:
                    data = r.read()
                break
            except Exception as exc:  # flaky network: retry
                last = exc
        else:
            raise RuntimeError(f"download failed: {last}")
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _load_split(z: zipfile.ZipFile, split: str, cache: Path) -> dict[str, dict]:
    out = {}
    for g in GESTURES:
        name = f"annotations/{split}/{g}.json"
        local = cache / f"{split}__{g}.json"
        if not local.exists():
            try:
                with z.open(name) as src:
                    local.write_bytes(src.read())
            except KeyError:
                continue
            print(f"  fetched {name}", flush=True)
        out[g] = json.loads(local.read_text(encoding="utf-8"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--out", default="data/hagrid")
    ap.add_argument("--keep-json", action="store_true", help="keep the raw JSON files")
    args = ap.parse_args()

    out = Path(args.out)
    cache = out / "json"
    cache.mkdir(parents=True, exist_ok=True)

    z = None
    rows: list[tuple[str, str, str, list, list]] = []  # split, gesture, user, landmarks, bbox
    for split in args.splits:
        needed = [g for g in GESTURES if not (cache / f"{split}__{g}.json").exists()]
        if needed and z is None:
            print("Opening remote archive…", flush=True)
            z = zipfile.ZipFile(io.BufferedReader(_HttpFile(URL), buffer_size=1 << 20))
        print(f"Split {split}", flush=True)
        for ann in _load_split(z, split, cache).values():
            for item in ann.values():
                for lab, lm, box in zip(item["labels"], item["hand_landmarks"], item["bboxes"]):
                    if lm and len(lm) == 21 and box[2] > 0 and box[3] > 0:
                        rows.append((split, lab, item["user_id"], lm, box))

    # Per-gesture split point between the two aspect modes, then one vote per hand.
    by_g: dict[str, list[float]] = defaultdict(list)
    for _, g, _, _, box in rows:
        by_g[g].append(float(np.log(box[3] / box[2])))
    thr = {}
    for g, vals in by_g.items():
        v = np.array(vals)
        c1, c2 = np.percentile(v, 25), np.percentile(v, 90)
        for _ in range(30):
            m = np.abs(v - c1) < np.abs(v - c2)
            if m.all() or not m.any():
                break
            c1, c2 = v[m].mean(), v[~m].mean()
        thr[g] = (c1 + c2) / 2
    votes: dict[str, float] = defaultdict(float)
    for _, g, u, _, box in rows:
        votes[u] += float(np.log(box[3] / box[2])) - thr[g]

    pts = np.zeros((len(rows), 21, 2), dtype=np.float32)
    for i, (_, _, u, lm, _) in enumerate(rows):
        p = np.asarray(lm, dtype=np.float32)[:, :2]
        p[:, 1] *= PORTRAIT_Y_SCALE if votes[u] < 0 else LANDSCAPE_Y_SCALE
        pts[i] = p

    target = out / "hagrid_landmarks.npz"
    np.savez_compressed(
        target,
        points=pts,
        gesture=np.array([r[1] for r in rows]),
        user=np.array([r[2] for r in rows]),
        split=np.array([r[0] for r in rows]),
    )
    print(f"Wrote {len(rows):,} hands to {target}")
    if not args.keep_json:
        for f in cache.glob("*.json"):
            f.unlink()
        cache.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
