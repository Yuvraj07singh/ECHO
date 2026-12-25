#!/usr/bin/env python
"""One big ASL sign dataset: PopSign (250 signs) + ASL Citizen (~2,300 signs).

* PopSign ASL / Google ISLR (CC BY 4.0) — ``data/datasets/asl-signs.npz``
* ASL Citizen (Microsoft Research, 52 Deaf signers; research / NON-COMMERCIAL
  licence) — the per-video landmark files from ``extract_asl_citizen.py``
  (only videos already extracted are used, so this can be re-run as more finish)
* WLASL (2,000 words, ~100 signers; research / non-commercial) and any other
  word-level set packed by ``extract_video_dataset.py`` (``--add wlasl``)
* windows of real fingerspelling as ``__spelling__`` (ASL Fingerspelling, CC BY 4.0)

The same word is joined across sets by spelling without spaces/underscores
("thank you" = "THANKYOU" = "thankyou").

Echo is a personal, non-commercial project, so ASL Citizen may be used; every
model trained on this set is marked ``non_commercial``.

Frames are written straight to ``data/datasets/asl-big.frames.npy`` (memory
mapped, never all in RAM); ``asl-big.npz`` holds offsets, labels, signers,
splits.  Test = ASL Citizen's test signers (people never seen in training),
up to ``--test-per-sign`` clips per sign, + PopSign's test signers.

    python -I scripts/build_asl_big.py
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from extract_asl_citizen import OUT_DIR, _label, read_splits  # noqa: E402
from train_sequence import SPELLING_LABEL, spelling_windows  # noqa: E402

# PopSign names that are the same sign as an ASL Citizen word.
SAME = {"minemy": "my"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "data/datasets/asl-citizen/ASL_Citizen.zip"))
    ap.add_argument("--out", default=str(ROOT / "data/datasets/asl-big.npz"))
    ap.add_argument("--test-per-sign", type=int, default=4)
    ap.add_argument("--spelling-windows", type=int, default=6000)
    ap.add_argument("--min-train-clips", type=int, default=3, help="drop signs with fewer training clips")
    ap.add_argument("--add", nargs="*", default=["wlasl"], help="more packed sets in data/datasets (if present)")
    args = ap.parse_args()

    out = Path(args.out)
    frames_out = out.with_suffix(".frames.npy")

    # --- what goes in -------------------------------------------------------
    pop = np.load(ROOT / "data/datasets/asl-signs.npz")
    pop_frames = np.load(ROOT / "data/datasets/asl-signs.frames.npy", mmap_mode="r")
    items = []  # (kind, ref, label, signer, split, aspect)
    po = pop["offsets"]
    for i, lab in enumerate(pop["labels"].tolist()):
        items.append(
            (
                "pop",
                (int(po[i]), int(po[i + 1])),
                SAME.get(lab, lab),
                "popsign:" + str(pop["signer"][i]),
                str(pop["split"][i]),
                float(pop["aspect"][i]),
            )
        )
    with zipfile.ZipFile(args.zip) as z:
        rows = read_splits(z)
    per_sign_test: dict[str, int] = {}
    n_cit = 0
    for r in rows:
        f = OUT_DIR / (Path(r["member"]).stem + ".npz")
        if not f.exists():
            continue
        lab = _label(r["gloss"])
        split = r["split"]
        if split == "test":
            per_sign_test[lab] = per_sign_test.get(lab, 0) + 1
            if per_sign_test[lab] > args.test_per_sign:
                continue
        items.append(("cit", f, lab, "citizen:" + r["signer"], split, None))
        n_cit += 1
    extra_sets = {}
    for name in args.add:
        path = ROOT / "data/datasets" / f"{name}.npz"
        if not path.exists():
            print(f"(no {path.name} yet: skipped)")
            continue
        x = np.load(path)
        extra_sets[name] = np.load(path.with_suffix(".frames.npy"), mmap_mode="r")
        xo = x["offsets"]
        for i, lab in enumerate(x["labels"].tolist()):
            split = str(x["split"][i])
            if split == "test":
                per_sign_test[lab] = per_sign_test.get(lab, 0) + 1
                if per_sign_test[lab] > args.test_per_sign:
                    continue
            items.append((name, (int(xo[i]), int(xo[i + 1])), lab, str(x["signer"][i]), split, float(x["aspect"][i])))
        print(f"+ {name}: {len(x['labels']):,} clips", flush=True)
    sw, ss, sa = spelling_windows(args.spelling_windows, seed=7)
    for c, s, a in zip(sw, ss, sa):
        items.append(("spell", c, SPELLING_LABEL, "fingerspelling", s, a))

    # one name per word across sets (PopSign / Citizen spelling wins)
    def key(w):
        return "".join(ch for ch in w.lower() if ch not in "_- ")

    canon: dict[str, str] = {}
    for it in items:
        canon.setdefault(key(it[2]), it[2])
    items = [(it[0], it[1], canon[key(it[2])] if it[2] != SPELLING_LABEL else it[2], *it[3:]) for it in items]
    # signs need a few training clips
    train_n: dict[str, int] = {}
    for it in items:
        if it[4] == "train":
            train_n[it[2]] = train_n.get(it[2], 0) + 1
    items = [it for it in items if train_n.get(it[2], 0) >= args.min_train_clips]
    print(
        f"{len(items):,} clips: PopSign {sum(it[0] == 'pop' for it in items):,}, "
        f"ASL Citizen {sum(it[0] == 'cit' for it in items):,} (of {n_cit:,} extracted), "
        + "".join(f"{n} {sum(it[0] == n for it in items):,}, " for n in extra_sets)
        + f"spelling {sum(it[0] == 'spell' for it in items):,}; {len(train_n):,} signs",
        flush=True,
    )

    # --- lengths, then frames straight to disk ------------------------------
    def load(it):
        kind, ref = it[0], it[1]
        if kind == "pop":
            return np.asarray(pop_frames[ref[0] : ref[1]]), it[5]
        if kind == "spell":
            return np.asarray(ref, dtype=np.float16), it[5]
        if kind in extra_sets:
            return np.asarray(extra_sets[kind][ref[0] : ref[1]]), it[5]
        d = np.load(ref, allow_pickle=False)
        return d["frames"], float(d["aspect"])

    keep, lens, aspects = [], [], []
    for it in items:
        fr, a = load(it)
        if len(fr) < 4 or not np.any(fr[:, :126] != 0):
            continue  # no hands found (PopSign clips are short: keep those of 4+ frames)
        keep.append(it)
        lens.append(len(fr))
        aspects.append(a)
    offsets = np.zeros(len(keep) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    tmp = frames_out.with_suffix(".part.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(int(offsets[-1]), 189))
    for k, it in enumerate(keep):
        fr, _ = load(it)
        mm[offsets[k] : offsets[k + 1]] = fr.astype(np.float16)
        if (k + 1) % 20000 == 0:
            print(f"  {k + 1:,}/{len(keep):,} clips written", flush=True)
    mm.flush()
    del mm
    labels = np.array([it[2] for it in keep])
    split = np.array([it[4] for it in keep])
    np.savez(
        out,
        offsets=offsets,
        labels=labels,
        signer=np.array([it[3] for it in keep]),
        split=split,
        aspect=np.array(aspects, dtype=np.float32),
        source=np.array([it[0] for it in keep]),
        non_commercial=np.array(True),
    )
    tmp.replace(frames_out)  # after the .npz, so the frames file is the newer one
    print(
        f"wrote {out} + {frames_out.name}: {len(keep):,} clips, {len(set(labels.tolist())):,} signs, "
        f"{int((split == 'train').sum()):,} train / {int((split == 'test').sum()):,} test"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
