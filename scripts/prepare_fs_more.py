#!/usr/bin/env python
"""Fetch the rest of Google ASL Fingerspelling into Echo's training data.

``asl-fingerspelling.npz`` was built from 14 of the competition's 68 training files
(13,983 phrases).  The competition (CC BY 4.0) has about 120,000 spelled phrases:

* ``train``         the other 54 ``train_landmarks`` files (~53,000 phrases: names,
                    addresses, phone numbers, web addresses)
* ``supplemental``  53 ``supplemental_landmarks`` files (52,958 phrases, mostly
                    everyday sentences)

Each file is about 1.6 GB.  This fetches one at a time with the Kaggle CLI (your key
stays in ``~/.kaggle``; accept the competition rules on kaggle.com first), keeps the
63 points per frame Echo uses, and deletes the download, so the disk never holds more
than one file::

    python -I scripts/prepare_fs_more.py fetch     # resumable: finished files are skipped
    python -I scripts/prepare_fs_more.py pack

The signers held out for testing in ``asl-fingerspelling`` stay held out: their phrases
here are marked ``test`` and are only ever used to score a model.

Output: ``data/datasets/asl-fingerspelling-more.npz`` (labels, signer, split, source,
aspect, offsets) with its frames in ``asl-fingerspelling-more.frames.npy``, the layout
of ``prepare_sign_datasets.py``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_sign_datasets import estimate_aspect, fingerspelling_columns, fingerspelling_test_people  # noqa: E402

COMPETITION = "asl-fingerspelling"
WORK = ROOT / "data/datasets/asl-fs-more"
OUT = ROOT / "data/datasets/asl-fingerspelling-more.npz"
TRAIN_META = ROOT / "data/datasets/asl-fingerspelling/train.csv.zip"
MAIN_SET = ROOT / "data/datasets/asl-fingerspelling.npz"
SOURCES = {  # source -> (metadata file, landmark folder)
    "train": ("train.csv", "train_landmarks"),
    "supplemental": ("supplemental_metadata.csv", "supplemental_landmarks"),
}


def run_watched(cmd: list[str], watch: Path, pattern: str, stall: float, poll: float) -> tuple[int, str]:
    """Run ``cmd``; stop it if the files matching ``pattern`` stop growing for ``stall`` seconds.

    The Kaggle CLI waits forever when the connection drops in the middle of a download."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        size, moved = -1, time.monotonic()
        stalled = False
        while proc.poll() is None:
            time.sleep(poll)
            now = sum(p.stat().st_size for p in watch.rglob(pattern) if p.is_file())
            if now != size:
                size, moved = now, time.monotonic()
            elif time.monotonic() - moved > stall:
                stalled = True
                if sys.platform == "win32":  # the CLI is a launcher with a child process
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                else:
                    proc.kill()
                proc.wait()
        log.seek(0)
        return proc.returncode, f"no data for {stall:.0f}s" if stalled else log.read().strip()[-300:]


def kaggle_get(
    kaggle: str, name: str, dest: Path, hours: float = 24, stall: float = 180, poll: float = 5, pause: float = 60
) -> Path:
    """Download one competition file into ``dest`` and return it on disk (zipped or not).

    Keeps trying through network outages for ``hours``; a part-finished file resumes.  A refusal
    (bad key, rules not accepted, no such file) stops after four tries."""
    dest.mkdir(parents=True, exist_ok=True)
    base = Path(name).name
    cmd = [kaggle, "competitions", "download", "-c", COMPETITION, "-f", name, "-p", str(dest), "-q"]
    deadline, refused = time.monotonic() + hours * 3600, 0
    while True:
        code, said = run_watched(cmd, dest, base + "*", stall, poll)
        got = [p for p in dest.rglob(base + "*") if p.name in (base, base + ".zip")]
        partial = list(dest.rglob(base + "*.kaggle-partial"))
        if code == 0 and got and not partial:
            return got[0]
        refused += any(f"{c} Client Error" in said for c in (400, 401, 403, 404))
        print(f"  {time.strftime('%H:%M')} download of {name} stopped, trying again: {said}", flush=True)
        if refused >= 4 or time.monotonic() > deadline:
            raise RuntimeError(f"could not download {name}")
        time.sleep(pause)


def unzip_to(got: Path, target: Path) -> Path:
    """``got`` unzipped (or moved) to ``target``; the download is removed."""
    if got.suffix == ".zip":
        with zipfile.ZipFile(got) as z, z.open(z.namelist()[0]) as fin, target.open("wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 24)
        got.unlink()
    else:
        shutil.move(str(got), str(target))
    return target


def read_meta(kaggle: str, source: str):
    import pandas as pd

    name = SOURCES[source][0]
    if source == "train":
        with zipfile.ZipFile(TRAIN_META) as z, z.open("train.csv") as f:
            return pd.read_csv(f).set_index("sequence_id")
    meta_file = WORK / name
    if not meta_file.exists():
        unzip_to(kaggle_get(kaggle, name, WORK / "dl"), meta_file)
    return pd.read_csv(meta_file).set_index("sequence_id")


def files_in_main_set(meta) -> set:
    """Training files whose phrases are already in ``asl-fingerspelling.npz``."""
    d = np.load(MAIN_SET)
    have = set(zip(d["signer"].tolist(), d["labels"].tolist()))
    keys = list(zip(meta["participant_id"].astype(str), meta["phrase"].astype(str)))
    share = Counter()
    for fid, k in zip(meta["file_id"].tolist(), keys):
        share[fid] += k in have
    sizes = Counter(meta["file_id"].tolist())
    return {fid for fid, n in sizes.items() if share[fid] >= 0.99 * n}


def convert(parquet: Path, meta, test_people: set, part: Path) -> int:
    """One landmark file -> ``part`` (.npz of Echo frames).  Returns the number of phrases."""
    import pyarrow.parquet as pq

    cols = fingerspelling_columns()
    df = pq.read_table(parquet, columns=["frame"] + cols, use_pandas_metadata=True).to_pandas()
    arr = df[cols].to_numpy(dtype=np.float32)
    seq_ids = df.index.to_numpy()
    del df
    order = np.argsort(seq_ids, kind="stable")
    seq_ids, arr = seq_ids[order], arr[order]
    starts = np.flatnonzero(np.r_[True, seq_ids[1:] != seq_ids[:-1]])
    ends = np.r_[starts[1:], len(seq_ids)]
    clips, phrases, signer, split = [], [], [], []
    for a, b in zip(starts, ends):
        sid = int(seq_ids[a])
        if sid not in meta.index:
            continue
        row = meta.loc[sid]
        clips.append(np.nan_to_num(arr[a:b]).astype(np.float16))
        phrases.append(str(row["phrase"]))
        signer.append(str(row["participant_id"]))
        split.append("test" if row["participant_id"] in test_people else "train")
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in clips])
    tmp = part.with_name(part.stem + ".tmp.npz")
    np.savez(
        tmp,
        frames=np.concatenate(clips) if clips else np.zeros((0, len(cols)), np.float16),
        offsets=offsets,
        labels=np.array(phrases),
        signer=np.array(signer),
        split=np.array(split),
    )
    tmp.replace(part)
    return len(clips)


def fetch(kaggle: str, sources: list[str]) -> None:
    import pandas as pd

    with zipfile.ZipFile(TRAIN_META) as z, z.open("train.csv") as f:
        test_people = fingerspelling_test_people(pd.read_csv(f))
    parts, dl = WORK / "parts", WORK / "dl"
    parts.mkdir(parents=True, exist_ok=True)
    for source in sources:
        meta = read_meta(kaggle, source)
        files = sorted(meta["file_id"].unique().tolist())
        skip = files_in_main_set(meta) if source == "train" else set()
        todo = [f for f in files if f not in skip]
        print(
            f"{source}: {len(meta):,} phrases in {len(files)} files, {len(skip)} already in the main set; "
            f"{len(test_people)} test signers kept out",
            flush=True,
        )
        for n, fid in enumerate(todo, 1):
            part = parts / f"{source}-{fid}.npz"
            if part.exists():
                continue
            t0 = time.time()
            for left in dl.rglob(f"{fid}.parquet"):  # half-unzipped copy from an interrupted run
                left.unlink()
            for attempt in (1, 2, 3):
                got = kaggle_get(kaggle, f"{SOURCES[source][1]}/{fid}.parquet", dl)
                try:
                    src = unzip_to(got, got.parent / f"{fid}.parquet") if got.suffix == ".zip" else got
                    break
                except (zipfile.BadZipFile, zlib.error, EOFError) as e:  # damaged by an interrupted download
                    print(f"  {got.name} is damaged ({e}); downloading it again", flush=True)
                    got.unlink()
                    if attempt == 3:
                        raise
            count = convert(src, meta, test_people, part)
            src.unlink()
            print(f"  {source} {n}/{len(todo)} {fid}: {count:,} phrases ({time.time() - t0:.0f}s)", flush=True)
    print("all files fetched", flush=True)


def pack() -> None:
    parts = sorted(p for p in (WORK / "parts").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not parts:
        raise SystemExit("nothing fetched yet")
    offsets, labels, signer, split, source = [0], [], [], [], []
    for p in parts:
        d = np.load(p)
        offsets.extend((offsets[-1] + d["offsets"][1:]).tolist())
        labels += d["labels"].tolist()
        signer += d["signer"].tolist()
        split += d["split"].tolist()
        source += [p.stem.split("-")[0]] * len(d["labels"])
    # Written to disk part by part: all of it can be bigger than the free memory.
    frames_file = OUT.with_suffix(".frames.npy")
    frames = np.lib.format.open_memmap(frames_file, mode="w+", dtype=np.float16, shape=(offsets[-1], 189))
    pos = 0
    for p in parts:
        f = np.load(p)["frames"]
        frames[pos : pos + len(f)] = f
        pos += len(f)
    frames.flush()
    measured = estimate_aspect([np.asarray(frames[offsets[i] : offsets[i + 1]]) for i in range(0, len(labels), 10)])
    del frames
    # Same recording app as the main set, so use its camera shape; the estimate is a check.
    aspect = float(np.load(MAIN_SET)["aspect"][0])
    print(f"camera aspect: measured {measured:.3f}, using the main set's {aspect:.3f}")
    np.savez(
        OUT,
        offsets=np.array(offsets, dtype=np.int64),
        labels=np.array(labels),
        signer=np.array(signer),
        split=np.array(split),
        source=np.array(source),
        aspect=np.full(len(labels), aspect, dtype=np.float32),
        non_commercial=np.array(False),
    )
    by = Counter(zip(source, split))
    print(
        f"Wrote {len(labels):,} phrases from {len(parts)} files, {offsets[-1]:,} frames -> {OUT}\n  "
        + ", ".join(f"{s} {sp}: {n:,}" for (s, sp), n in sorted(by.items()))
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "pack"])
    ap.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    ap.add_argument("--kaggle", default=shutil.which("kaggle") or "kaggle", help="path to the Kaggle CLI")
    args = ap.parse_args()
    if args.step == "fetch":
        fetch(args.kaggle, list(SOURCES) if args.source == "all" else [args.source])
    else:
        pack()
    return 0


if __name__ == "__main__":
    sys.exit(main())
