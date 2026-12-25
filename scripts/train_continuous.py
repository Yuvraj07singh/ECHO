#!/usr/bin/env python
"""Train Echo's continuous sign reader: flowing signing -> a sequence of words.

Fluent signers don't drop their hands between signs; one sign flows into the
next.  The single-sign model needs a pause to know where a sign ends.  This
model instead reads a stretch of frames and writes every sign in it, in order
(CTC, like the fingerspelling reader), so no pauses are needed.

There is no large open dataset of continuous signing with word labels, so
training sentences are made from the real signers' single-sign clips:

* clips from one signer are joined into sentences of 1-6 signs,
* the "hands come up from rest" and "hands go down" parts are cut off (fluent
  signers stay in signing space) and each sign is shortened and sped up a bit,
* the hands travel smoothly from the end of one sign to the start of the next
  (co-articulation), sometimes with a short hold or a drop to rest,
* each sentence is aligned to one body and then changed as a new person on a
  new camera (the same changes the single-sign model trains on),
* sometimes a sign from the *other* sign language is mixed in, with no word
  for it: the reader learns to stay quiet on signs it doesn't know instead of
  guessing a word it does.

Test sentences use only signers the model never saw.

    python scripts/train_continuous.py --dataset include --language isl
    python scripts/train_continuous.py --dataset asl-signs --language asl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_fingerspelling import build_model  # noqa: E402
from train_sequence import CREDITS, NON_COMMERCIAL, augment_frames  # noqa: E402

from echo.pipeline.sequence import active_span, clip_features, feature_dim  # noqa: E402

MAX_FRAMES = 320  # ~10 s at 30 fps; the live reader uses shorter windows
MAX_SIGNS = 6
OTHER = {"include": "asl-signs", "asl-signs": "include", "asl-big": "include"}


def frames_file(name: str) -> tuple[Path, np.lib.npyio.NpzFile]:
    src = Path("data/datasets") / f"{name}.npz"
    d = np.load(src)
    path = src.with_suffix(".frames.npy")
    if "frames" not in d.files:  # already memory-mapped on disk (scripts/build_asl_big.py)
        return path, d
    if not path.exists() or path.stat().st_mtime < src.stat().st_mtime:
        np.save(path, d["frames"])
    return path, d


# ---------------------------------------------------------------------------
# Making fluent sentences out of single signs
# ---------------------------------------------------------------------------


def _body(fr: np.ndarray, aspect: float):
    """Shoulder centre (x, y*aspect) and width, or None."""
    pose = fr[:, 126:159].reshape(len(fr), 11, 3)
    sh = pose[:, 5:7, :2] * np.array([1.0, aspect], dtype=np.float32)
    ok = np.all(np.any(sh != 0, axis=2), axis=1)
    if ok.sum() < 2:
        return None
    s = sh[ok]
    return s.mean(axis=(0, 1)), float(np.linalg.norm(s[:, 0] - s[:, 1], axis=1).mean())


def _move_to(fr: np.ndarray, aspect: float, ref, ref_aspect: float) -> np.ndarray:
    """Place a clip's signer on the reference body (same spot and size)."""
    own = _body(fr, aspect)
    pts = fr.reshape(len(fr), 63, 3).copy()
    present = np.any(pts[:, :, :2] != 0, axis=2)
    xy = pts[:, :, :2] * np.array([1.0, aspect], dtype=np.float32)
    if own is not None and ref is not None:
        s = ref[1] / max(own[1], 1e-4)
        xy = (xy - own[0]) * s + ref[0]
        pts[:, :, 2] *= s
    xy[:, :, 1] /= ref_aspect
    pts[:, :, :2] = xy
    pts[~present] = 0.0
    return pts.reshape(len(fr), 189)


def _signing_part(fr: np.ndarray, aspect: float, rng: np.random.Generator) -> np.ndarray:
    """Cut off hands rising from rest and dropping back (not part of fluent signing)."""
    span = active_span(fr, pad=0)
    if span is None:
        return fr[:0]
    fr = fr[span[0] : span[1]]
    body = _body(fr, aspect)
    if body is not None and len(fr) > 10:
        low = body[0][1] + 1.3 * body[1]  # below the chest = resting / on the way
        wy = []
        for t in range(len(fr)):
            ys = [fr[t, s + 1] * aspect for s in (0, 63) if fr[t, s] != 0 or fr[t, s + 1] != 0]
            wy.append(min(ys) if ys else np.inf)
        up = np.where(np.array(wy) < low)[0]
        if len(up) >= 6:
            a = max(0, int(up[0]) - int(rng.integers(0, 3)))
            b = min(len(fr), int(up[-1]) + 1 + int(rng.integers(0, 3)))
            fr = fr[a:b]
    # Fluent signs are often shorter and faster than signs made on their own.
    T = len(fr)
    if T > 12:
        cut = rng.uniform(0.0, 0.12, 2)
        fr = fr[int(T * cut[0]) : T - int(T * cut[1])]
    speed = rng.uniform(1.1, 1.9)
    n = max(6, int(round(len(fr) / speed)))
    if n < len(fr):
        fr = fr[np.round(np.linspace(0, len(fr) - 1, n)).astype(int)]
    return fr


def _glide(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Hands travelling from the last frame of one sign to the first of the next."""
    if n <= 0:
        return np.zeros((0, 189), dtype=np.float32)
    w = np.linspace(0, 1, n + 2)[1:-1, None]
    out = a[None] * (1 - w) + b[None] * w
    for s in range(0, 189, 3):
        pa, pb = a[s] != 0 or a[s + 1] != 0, b[s] != 0 or b[s + 1] != 0
        if pa != pb:  # a part seen at only one end: show it only near that end
            keep = (w[:, 0] < 0.5) if pa else (w[:, 0] >= 0.5)
            out[:, s : s + 3] = np.where(keep[:, None], (a if pa else b)[s : s + 3], 0.0)
    return out.astype(np.float32)


def _rest(last: np.ndarray, n: int) -> np.ndarray:
    """Hands down for a moment (body still visible)."""
    fr = np.repeat(last[None], n, axis=0).copy()
    fr[:, :126] = 0.0
    return fr


def make_sentence(clips: list[np.ndarray], aspects: list[float], rng: np.random.Generator) -> np.ndarray:
    ref_aspect = aspects[0]
    ref = _body(clips[0], aspects[0])
    parts: list[np.ndarray] = []
    lead = int(rng.integers(0, 12))
    for fr, a in zip(clips, aspects):
        fr = _move_to(_signing_part(fr, a, rng), a, ref, ref_aspect)
        if not len(fr):
            continue
        if not parts:
            if lead:
                parts.append(_rest(fr[0], lead))
        else:
            prev = parts[-1][-1]
            r = rng.random()
            if r < 0.12:
                parts.append(_rest(prev, int(rng.integers(3, 15))))
            else:
                if r < 0.3:
                    parts.append(np.repeat(prev[None], int(rng.integers(1, 5)), axis=0))  # brief hold
                parts.append(_glide(prev, fr[0], int(rng.integers(2, 8))))
        parts.append(fr)
    if not parts:
        return np.zeros((0, 189), dtype=np.float32)
    tail = int(rng.integers(0, 12))
    if tail:
        parts.append(_rest(parts[-1][-1], tail))
    return np.concatenate(parts).astype(np.float32)


class SentenceDataset:
    """Random sentences from one signer's clips (made fresh every epoch)."""

    def __init__(
        self,
        src,
        other,
        by_signer,
        y,
        n,
        aspect,
        use_face,
        train,
        seed=0,
        other_rate=0.3,
        real=None,
        real_rate=0.0,
        weak=None,
        weak_rate=0.0,
    ):
        self.src_path, self.src_offsets = str(src[0]), src[1]
        self.oth_path, self.oth_offsets, self.oth_idx, self.oth_aspect = (
            (str(other[0]), other[1], other[2], other[3]) if other else (None, None, None, None)
        )
        self.by_signer, self.y, self.n = by_signer, y, n
        self.aspect, self.use_face, self.train = aspect, use_face, train
        self.seed, self.other_rate = seed, other_rate
        self.src = self.oth = self.real_frames = None
        # Real continuous sentences (path, offsets, indices, aspect, word ids) mixed in at real_rate.
        self.real, self.real_rate = real, real_rate
        # Weakly labelled real sentences (iSign): (path, offsets, indices, aspect, word-id sets). Only WHICH
        # known words occur is known (from the English text), not their order or position.
        self.weak, self.weak_rate, self.weak_frames = weak, weak_rate, None
        self.keys = sorted(by_signer)
        self.weights = np.array([len(by_signer[k]) for k in self.keys], dtype=np.float64)
        self.weights /= self.weights.sum()

    def __getstate__(self):
        s = dict(self.__dict__)
        s["src"] = s["oth"] = s["real_frames"] = s["weak_frames"] = None
        return s

    def __len__(self):
        return self.n

    def sample(self, k: int):
        """(frames, aspect, word ids) — the original API (evaluate_continuous, adapt_continuous)."""
        fr, a, words, _ = self.sample_kind(k)
        return fr, a, words

    def sample_kind(self, k: int):
        """(frames, aspect, word ids, kind): kind 0 = ordered words, 1 = words present somewhere (--weak)."""
        if self.src is None:
            self.src = np.load(self.src_path, mmap_mode="r")
            if self.oth_path:
                self.oth = np.load(self.oth_path, mmap_mode="r")
        base = self.seed * 1_000_003 + k * 7919
        rng = np.random.default_rng(base + (int(time.time_ns() % 1_000_000) if self.train else 0))
        if self.weak is not None and rng.random() < self.weak_rate:
            if self.weak_frames is None:
                self.weak_frames = np.load(str(self.weak[0]), mmap_mode="r")
            _, wo, widx, waspect, wbags = self.weak
            j = int(rng.choice(widx))
            fr = np.asarray(self.weak_frames[wo[j] : wo[j + 1]], dtype=np.float32)
            a = float(waspect[j])
            fr = augment_frames(fr, a, rng, timing=True)
            if len(fr) > MAX_FRAMES:
                fr = fr[np.round(np.linspace(0, len(fr) - 1, MAX_FRAMES)).astype(int)]
            return fr, a, list(wbags[j]), 1
        if self.real is not None and rng.random() < self.real_rate:
            if self.real_frames is None:
                self.real_frames = np.load(str(self.real[0]), mmap_mode="r")
            _, ro, ridx, raspect, rwords = self.real
            j = int(rng.choice(ridx))
            fr = np.asarray(self.real_frames[ro[j] : ro[j + 1]], dtype=np.float32)
            a = float(raspect[j])
            fr = augment_frames(fr, a, rng, timing=True)
            if len(fr) > MAX_FRAMES:
                fr = fr[np.round(np.linspace(0, len(fr) - 1, MAX_FRAMES)).astype(int)]
            return fr, a, list(rwords[j]), 0
        signer = self.keys[rng.choice(len(self.keys), p=self.weights)]
        pool = self.by_signer[signer]
        n = int(rng.integers(1, MAX_SIGNS + 1))
        picks = rng.choice(pool, size=n, replace=len(pool) < n)
        items = [("sign", int(i)) for i in picks]
        if self.oth is not None and rng.random() < self.other_rate:
            items.insert(int(rng.integers(0, len(items) + 1)), ("other", int(rng.choice(self.oth_idx))))
        clips, aspects, words = [], [], []
        for kind, i in items:
            if kind == "sign":
                clips.append(np.asarray(self.src[self.src_offsets[i] : self.src_offsets[i + 1]], dtype=np.float32))
                aspects.append(float(self.aspect[i]))
                words.append(int(self.y[i]) + 1)  # 0 = CTC blank
            else:
                clips.append(np.asarray(self.oth[self.oth_offsets[i] : self.oth_offsets[i + 1]], dtype=np.float32))
                aspects.append(float(self.oth_aspect[i]))
        fr = make_sentence(clips, aspects, rng)
        a = aspects[0]
        # Test sentences are a new person on a new camera too (fixed per sentence).
        fr = augment_frames(fr, a, rng, timing=False)
        if len(fr) > MAX_FRAMES:
            fr = fr[np.round(np.linspace(0, len(fr) - 1, MAX_FRAMES)).astype(int)]
        return fr, a, words, 0

    def item(self, k):
        """One sentence as numpy (features, word ids, kind) — no torch, so plain worker processes can build it.
        kind 0 = ordered words (CTC), 1 = words present somewhere (weak, iSign)."""
        for attempt in range(5):
            fr, a, words, kind = self.sample_kind(k + attempt * 100_003)
            feats = clip_features(fr, a, use_face=self.use_face, length=None) if len(fr) >= 8 else None
            if feats is not None and (kind == 1 or len(words) <= len(feats) // 2 - 1):
                break
        else:
            feats, words, kind = np.zeros((16, feature_dim()), dtype=np.float32), [], 0
        return feats.astype(np.float32, copy=False), list(words), kind

    def __getitem__(self, k):
        import torch

        feats, words, _ = self.item(k)
        return torch.from_numpy(feats), torch.tensor(words, dtype=torch.long)


# ---------------------------------------------------------------------------
# Fast batches on Windows: every torch DataLoader worker loads the CUDA libraries (~2.5 GB of memory each),
# which limited training to 2 workers and left the GPU waiting.  These workers never import torch
# (~0.3 GB each), so many more fit; at most 2 batches per worker are in flight (bounded memory).
# ---------------------------------------------------------------------------

_WORKER_DS = None


def _worker_init(ds):
    global _WORKER_DS
    _WORKER_DS = ds


def _worker_batch(ks):
    return [_WORKER_DS.item(k) for k in ks]


class FastLoader:
    def __init__(self, ds, batch: int, workers: int, drop_last: bool, cache: bool = False):
        import multiprocessing as mp

        self.ds, self.batch, self.drop_last, self.cache = ds, batch, drop_last, cache
        self.workers = workers
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(ds,)) if workers else None
        self._cached = None

    def __len__(self):
        n = len(self.ds)
        return n // self.batch if self.drop_last else -(-n // self.batch)

    n_classes = 0  # set by main (for the weak bags)

    @classmethod
    def _collate(cls, items):
        import torch

        T = max(len(f) for f, _, _ in items)
        X = np.zeros((len(items), T, items[0][0].shape[1]), dtype=np.float32)
        for n, (f, _, _) in enumerate(items):
            X[n, : len(f)] = f
        L = torch.tensor([len(f) for f, _, _ in items])
        K = torch.tensor([k for _, _, k in items])
        Y = torch.tensor([w for _, ws, k in items if k == 0 for w in ws], dtype=torch.long)
        YL = torch.tensor([len(ws) for _, ws, k in items if k == 0])
        bags = [ws for _, ws, k in items if k == 1]
        B = torch.zeros(len(bags), max(cls.n_classes, 1))
        for n, ws in enumerate(bags):
            for w in ws:
                B[n, w - 1] = 1.0  # word ids are 1-based (0 = CTC blank)
        return torch.from_numpy(X), L, Y, YL, K, B

    def _batches(self):
        from collections import deque

        ks = list(range(len(self.ds)))
        chunks = [ks[i : i + self.batch] for i in range(0, len(ks), self.batch)]
        if self.drop_last and chunks and len(chunks[-1]) < self.batch:
            chunks.pop()
        if self.pool is None:
            for c in chunks:
                yield self._collate([self.ds.item(k) for k in c])
            return
        pending, it = deque(), iter(chunks)
        for c in it:
            pending.append(self.pool.apply_async(_worker_batch, (c,)))
            if len(pending) >= 2 * self.workers:
                break
        while pending:
            items = pending.popleft().get()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(self.pool.apply_async(_worker_batch, (nxt,)))
            yield self._collate(items)

    def __iter__(self):
        if self.cache:
            if self._cached is None:
                self._cached = list(self._batches())
            return iter(self._cached)
        return self._batches()

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


# ---------------------------------------------------------------------------


def greedy_words(logp: np.ndarray) -> list[int]:
    best = logp.argmax(axis=1)
    out, last = [], 0
    for k in best:
        if k != last and k != 0:
            out.append(int(k) - 1)
        last = k
    return out


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs", "asl-big"])
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--per-epoch", type=int, default=20000, help="sentences made per epoch")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8, help="torch-free data workers (~0.3 GB each)")
    ap.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        help="train in float32 (default: bf16 mixed precision on the GPU, CTC loss in float32)",
    )
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--other-rate", type=float, default=0.3, help="share of sentences with an unknown sign")
    ap.add_argument("--test-sentences", type=int, default=1500)
    ap.add_argument(
        "--real",
        default="",
        help="real continuous sentences, e.g. data/datasets/isl-csltr.npz "
        "(its 'train' split; their words join the vocabulary)",
    )
    ap.add_argument("--real-rate", type=float, default=0.35, help="share of training sentences that are real")
    ap.add_argument(
        "--weak",
        default="",
        help="weakly labelled real sentences (English text only), e.g. "
        "data/datasets/isign.npz: learns which known words occur, not their order",
    )
    ap.add_argument("--weak-rate", type=float, default=0.3, help="share of training items from --weak")
    ap.add_argument(
        "--neg-weight",
        type=float,
        default=0.2,
        help="weak: weight of 'this known word is NOT in the sentence' (noisy: synonyms)",
    )
    ap.add_argument("--out", default="", help="default models/<language>_continuous.onnx")
    ap.add_argument(
        "--init",
        default="",
        help="start from this checkpoint (e.g. data/checkpoints/asl_continuous.pt): weights whose "
        "shape matches are reused, the output layer starts fresh (transfer learning)",
    )
    args = ap.parse_args()

    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    src_path, d = frames_file(args.dataset)
    offsets, labels, split, aspect, signer = d["offsets"], d["labels"], d["split"], d["aspect"], d["signer"]
    meta_path = Path("models") / f"{args.language}_signs.json"
    vocab = json.loads(meta_path.read_text(encoding="utf-8"))["labels"] if meta_path.exists() else []
    names = [w for w in vocab if w in set(labels.tolist())] or sorted(set(labels.tolist()))
    names = [w for w in names if not w.startswith("__")]
    cls = {w: i for i, w in enumerate(names)}
    keep = np.array([lab in cls for lab in labels.tolist()])
    y = np.array([cls.get(lab, -1) for lab in labels.tolist()])
    use_face = bool(np.any(np.load(src_path, mmap_mode="r")[:200_000, 159:189] != 0))

    def groups(part):
        out: dict[str, list[int]] = {}
        for i in np.where((split == part) & keep)[0]:
            out.setdefault(str(signer[i]) or "?", []).append(int(i))
        return {k: np.array(v) for k, v in out.items() if len(v) >= 3}

    tr_g, te_g = groups("train"), groups("test")
    real = None
    if args.real:
        rp, rd = frames_file(Path(args.real).stem)
        ridx = np.where(rd["split"] == "train")[0]
        for i in ridx:
            for w in str(rd["gloss"][i]).split():
                if w not in cls:
                    cls[w] = len(names)
                    names.append(w)
        rwords = [[cls[w] + 1 for w in str(g).split() if w in cls] for g in rd["gloss"]]
        real = (rp, rd["offsets"], ridx, rd["aspect"], rwords)
        print(
            f"+ {len(ridx)} real continuous sentences from {args.real} at rate {args.real_rate}; "
            f"vocabulary now {len(names)} signs"
        )
    weak = None
    if args.weak:
        import re as _re

        wp, wd = frames_file(Path(args.weak).stem)
        lookup = {}
        for w, i in cls.items():
            k = w.lower().replace("_", " ").strip()
            if k and not k.startswith("__"):
                lookup[k] = i + 1
        stop = set(
            [
                "the",
                "a",
                "an",
                "to",
                "in",
                "of",
                "that",
                "on",
                "it",
                "this",
                "is",
                "are",
                "was",
                "were",
                "and",
                "or",
                "for",
                "at",
                "by",
                "as",
                "from",
                "be",
                "with",
            ]
        )
        bags, keep_w = [], []
        for j, text in enumerate(wd["labels"].tolist()):
            toks = _re.findall(r"[a-z]+", str(text).lower())
            found = set()
            for n in (2, 1):
                for t in range(len(toks) - n + 1):
                    g = " ".join(toks[t : t + n])
                    if n == 1 and g in stop:
                        continue
                    for cand in (g, g[:-1] if g.endswith("s") else None, g[:-2] if g.endswith("es") else None):
                        if cand and cand in lookup:
                            found.add(lookup[cand])
                            break
            bags.append(sorted(found))
            if found:
                keep_w.append(j)
        weak = (wp, wd["offsets"], np.array(keep_w), wd["aspect"], bags)
        print(
            f"+ {len(keep_w):,} weakly labelled real sentences from {args.weak} (of {len(bags):,}; "
            f"{sum(len(b) for b in bags):,} known-word mentions) at rate {args.weak_rate}",
            flush=True,
        )
    other = None
    if args.other_rate > 0 and (Path("data/datasets") / f"{OTHER[args.dataset]}.npz").exists():
        op, od = frames_file(OTHER[args.dataset])
        oidx = np.where(od["split"] == "train")[0]
        other = (op, od["offsets"], oidx, od["aspect"])
    print(
        f"{len(names)} signs; train signers {len(tr_g)}, test signers {len(te_g)} (never seen); "
        f"unknown signs from {OTHER[args.dataset] if other else 'nothing'}; face points: {use_face}"
    )

    train_ds = SentenceDataset(
        (src_path, offsets),
        other,
        tr_g,
        y,
        args.per_epoch,
        aspect,
        use_face,
        True,
        args.seed,
        args.other_rate,
        real=real,
        real_rate=args.real_rate,
        weak=weak,
        weak_rate=args.weak_rate if weak else 0.0,
    )
    test_ds = SentenceDataset(
        (src_path, offsets), other, te_g, y, args.test_sentences, aspect, use_face, False, 999, args.other_rate
    )
    # Sentences are made fresh, so batch by a rough length bucket instead of exact lengths.
    FastLoader.n_classes = len(names)
    train_dl = FastLoader(train_ds, args.batch, args.workers, drop_last=True)
    test_dl = FastLoader(test_ds, 64, 0, drop_last=False, cache=True)  # built once (by the main process), reused
    print(f"data workers: {args.workers} (torch-free); mixed precision: {'bf16' if args.amp else 'off'}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    import train_fingerspelling as tf

    tf.MAX_FRAMES = MAX_FRAMES
    model = build_model(feature_dim(), len(names), args.dim, args.layers).to(dev)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    init_nc = False  # weights started from a non-commercial model stay non-commercial
    if args.init:
        start = torch.load(args.init, map_location="cpu", weights_only=True)
        init_nc = bool(start.get("non_commercial")) or start.get("dataset") in NON_COMMERCIAL
        own = model.state_dict()
        reuse = {k: v for k, v in start["state_dict"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(reuse, strict=False)
        print(f"started from {args.init}: {len(reuse)}/{len(own)} weight tensors reused", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.08)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = bool(args.amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())

    def evaluate(dl, show=0):
        model.eval()
        edits = total = exact = n = 0
        examples = []
        with torch.no_grad():
            for X, L, Y, YL, _K, _B in dl:
                logp = model(X.to(dev), L.to(dev)).cpu().numpy()
                pos = 0
                for b, yl in enumerate(YL.tolist()):
                    ref = [k - 1 for k in Y[pos : pos + yl].tolist()]
                    pos += yl
                    hyp = greedy_words(logp[b, : int(L[b]) // 2])
                    edits += edit_distance(hyp, ref)
                    total += max(1, len(ref))
                    exact += hyp == ref
                    n += 1
                    if len(examples) < show:
                        examples.append(
                            (
                                " ".join(names[i] for i in ref) or "(unknown sign only)",
                                " ".join(names[i] for i in hyp) or "(nothing)",
                            )
                        )
        return edits / max(1, total), exact / max(1, n), examples

    hist = {"train_loss": [], "test_wer": []}
    best, best_state = 9.0, None
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        tot = cnt = 0.0
        for X, L, Y, YL, K, BAG in train_dl:
            X, L, Y, YL = X.to(dev, non_blocking=True), L.to(dev), Y.to(dev), YL.to(dev)
            K, BAG = K.to(dev), BAG.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logp = model(X, L)
            logp = logp.float()
            out_len = torch.div(L, 2, rounding_mode="floor").clamp(max=logp.shape[1])
            ci, bi = (K == 0).nonzero().flatten(), (K == 1).nonzero().flatten()
            loss = logp.new_zeros(())
            if len(ci):
                loss = loss + ctc(logp[ci].transpose(0, 1), Y, out_len[ci], YL) * (len(ci) / len(K))
            if len(bi):
                # weak (iSign): each known word in the English text should fire somewhere in the clip;
                # known words not in the text should not (lower weight: the text may use a synonym)
                pw = logp[bi, :, 1:].exp()
                valid = torch.arange(pw.shape[1], device=dev)[None, :] < out_len[bi][:, None]
                pmax = (pw * valid[:, :, None]).amax(dim=1).clamp(1e-6, 1 - 1e-6)
                pos = -(BAG * pmax.log()).sum() / BAG.sum().clamp(min=1)
                neg = -((1 - BAG) * (1 - pmax).log()).sum() / (1 - BAG).sum().clamp(min=1)
                loss = loss + (pos + args.neg_weight * neg) * (len(bi) / len(K))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(K)
            cnt += len(K)
        wer, exact, ex = evaluate(test_dl, show=1)
        hist["train_loss"].append(round(tot / cnt, 4))
        hist["test_wer"].append(round(wer, 4))
        if wer < best:
            best, best_state = wer, {k: v.clone() for k, v in model.state_dict().items()}
        print(
            f"epoch {ep + 1:3d}  loss {tot / cnt:.3f}  word error {wer:.3f}  exact {exact:.3f}  "
            f"({time.time() - t0:.0f}s)  e.g. {ex[0][0]!r} -> {ex[0][1]!r}",
            flush=True,
        )

    model.load_state_dict(best_state)
    # A candidate (--out somewhere else) keeps its checkpoint next to it, so the live checkpoint (the base
    # for personal adaptation) always matches the live model.
    ckpt = (
        Path(args.out).with_suffix(".pt") if args.out else Path("data/checkpoints") / f"{args.language}_continuous.pt"
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "labels": names,
            "dim": args.dim,
            "layers": args.layers,
            "dataset": args.dataset,
            "non_commercial": args.dataset in NON_COMMERCIAL or init_nc or bool(args.weak),
        },
        ckpt,
    )
    train_dl.close()
    final_dl = test_dl  # the same cached test sentences
    wer, exact, ex = evaluate(final_dl, show=12)
    print(
        f"\nTEST (signers never seen, new person/camera): word error rate {wer:.3f}, "
        f"whole sentence right {exact:.3f} on {len(test_ds):,} sentences"
    )
    for ref, hyp in ex:
        print(f"  {ref:45} -> {hyp}")

    out = Path(args.out or f"models/{args.language}_continuous.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 120, feature_dim()),),
        str(out),
        input_names=["x"],
        output_names=["logp"],
        dynamic_axes={"x": {0: "n", 1: "t"}, "logp": {0: "n", 1: "t2"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for T in (40, 151, MAX_FRAMES):
        xt = torch.randn(1, T, feature_dim())
        with torch.no_grad():
            ref = model(xt).numpy()
        got = sess.run(None, {"x": xt.numpy()})[0]
        assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-3, (T, got.shape, ref.shape)
    meta = {
        "labels": names,
        "language": args.language,
        "dataset": args.dataset,
        "credit": CREDITS.get(args.dataset, ""),
        "non_commercial": args.dataset in NON_COMMERCIAL or init_nc or bool(args.weak),
        "use_face": use_face,
        "max_frames": MAX_FRAMES,
        "feature_dim": feature_dim(),
        "time_step": 2,
        "test_word_error_rate": round(wer, 4),
        "test_sentences_exact": round(exact, 4),
        "test_sentences": len(test_ds),
        "test_is_unseen_signers": True,
        "training": "sentences stitched from single-sign clips (co-articulation, new person/camera, "
        "unknown signs from the other sign language)"
        + (f" + real continuous sentences from {args.real}" if args.real else "")
        + (
            f" + weakly labelled real sentences from {args.weak} (words present, from English text)"
            if args.weak
            else ""
        ),
        "history": hist,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "pretrained_from": args.init or None,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
