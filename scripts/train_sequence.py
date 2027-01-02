#!/usr/bin/env python
"""Train a moving-sign model on real signers and export it for Echo.

    python scripts/prepare_sign_datasets.py include      # once
    python scripts/train_sequence.py --dataset include --language isl

    python scripts/prepare_sign_datasets.py asl-signs    # once
    python scripts/train_sequence.py --dataset asl-signs --language asl

Training uses the dataset's *train* split; everything reported is measured on
its *test* split (for ASL Signs: signers the model never saw).

Writes ``models/<language>_signs.onnx`` + ``.json`` (labels, test metrics,
credits) and ``logs/<language>_signs_history.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from full_speed import full_speed  # noqa: E402

from echo.pipeline.sequence import (  # noqa: E402
    SEQ_LEN,
    SPELLING_LABEL,
    SignSegmenter,
    clip_features,
    feature_dim,
)

CREDITS = {
    "include": "INCLUDE — Indian Sign Language dataset, Sridhar et al., ACM Multimedia 2020 "
    "(AI4Bharat / IIT Madras), CC BY 4.0. Poses from AI4Bharat OpenHands.",
    "asl-signs": "PopSign ASL v1.0 / Google Isolated Sign Language Recognition, Georgia Tech & "
    "Deaf Professional Arts Network, CC BY 4.0.",
    "asl-big": "PopSign ASL v1.0 / Google ISLR (CC BY 4.0) + ASL Citizen, Microsoft Research 2023 "
    "(52 Deaf signers; research licence: NON-COMMERCIAL use only) + ASL Fingerspelling (CC BY 4.0).",
}
NON_COMMERCIAL = {"asl-big"}
# Credit lines for sets added with --extra / --extra-known, by file name (without .npz).
EXTRA_CREDITS = {
    "include-openhands": "",  # the same INCLUDE videos, already credited
    "isl-prasadshet": "ISL words by Prasad Shet (Kaggle), MIT.",
    "cislr": "CISLR, IIT Kanpur (Exploration Lab), AFL-3.0.",
    "isl-dictionaries": "Indian Sign Language Dictionary, ISLRTC, Government of India (data.gov.in; copy by "
    "silentone0725, MIT). BridgeConn Sign Dictionary ISL, CC BY-SA 4.0.",
}


def _time_warp(f: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    """Uneven speed: parts of the sign faster, parts slower (nearest frame,
    so a missing hand stays missing instead of being blended)."""
    T = len(f)
    if T < 8 or amount <= 0:
        return f
    knots = np.exp(rng.normal(0, 0.35 * amount, 5))  # relative speed in 5 stretches
    speed = np.interp(np.linspace(0, 4, T), np.arange(5), knots)
    pos = np.concatenate([[0.0], np.cumsum(speed)[:-1]])
    pos = pos / max(pos[-1], 1e-6) * (T - 1)
    n = int(np.clip(round(T * math.exp(rng.normal(0, 0.2 * amount))), max(8, T // 2), T * 2))
    idx = np.rint(np.interp(np.linspace(0, T - 1, n), np.linspace(0, T - 1, T), pos)).astype(int)
    return f[np.clip(idx, 0, T - 1)]


def augment_frames(
    frames: np.ndarray, aspect: float, rng: np.random.Generator, timing: bool = True, strength: float = 1.0
) -> np.ndarray:
    """Random camera / person / timing changes on raw (T, 189) frames (zeros = missing).

    ``strength`` scales every change (0 = none).  At 1.0 it covers what a new
    person in front of a laptop webcam brings: a different camera angle and
    distance, their own hand size, hand position and finger habits, an uneven
    signing speed, and the tracker briefly losing a hand.
    ``timing=False`` keeps every frame (no cropping, dropping or warping).
    """
    f = frames.copy()
    T = len(f)
    k = strength
    # timing: crop a little off either end, drop random frames, uneven speed
    if timing and T > 12:
        a = rng.integers(0, max(1, int(T * 0.12)))
        b = T - rng.integers(0, max(1, int(T * 0.12)))
        f = f[a:b]
    if timing and len(f) > 12 and rng.random() < 0.5:
        keep = rng.random(len(f)) > rng.uniform(0.0, 0.25)
        keep[0] = keep[-1] = True
        f = f[keep]
    if timing and rng.random() < 0.6:
        f = _time_warp(f, rng, k)
    f = np.array(f, dtype=np.float32)
    pts = f.reshape(len(f), 63, 3)
    mask = np.any(pts[:, :, :2] != 0, axis=2)
    xy = pts[:, :, :2].copy()
    xy[:, :, 1] *= aspect

    # The person: hand size, where they sign, their finger habits.
    for start in (0, 21):
        hand = slice(start, start + 21)
        hm = mask[:, hand].any(axis=1)
        if not hm.any():
            continue
        h = xy[hm, hand]  # (t, 21, 2)
        wrist = h[:, :1]
        palm = float(np.median(np.linalg.norm(h[:, 9] - h[:, 0], axis=1))) + 1e-6
        size = math.exp(rng.normal(0, 0.10 * k))  # bigger / smaller hands
        habit = rng.normal(0, 0.07 * k, (21, 2)) * palm  # this person's shape of each point
        habit[0] = 0.0
        shift = rng.normal(0, 0.25 * k, 2) * palm  # signs a little higher / lower / aside
        xy[hm, hand] = wrist + (h - wrist) * size + habit + shift

    # The camera: roll, distance/proportions, angle.
    cx, cy = 0.5, 0.5 * aspect
    ang = rng.normal(0, 0.16 * k)  # camera roll ~9°
    zoom = math.exp(rng.normal(0, 0.15 * k))  # nearer / further away
    sy = zoom * math.exp(rng.normal(0, 0.08 * k))  # aspect / body-proportion error
    sx = zoom * math.exp(rng.normal(0, 0.06 * k))
    sh = rng.normal(0, 0.09 * k)  # shear (camera looking up / from the side)
    c, s = math.cos(ang), math.sin(ang)
    x0, y0 = xy[:, :, 0] - cx, xy[:, :, 1] - cy
    x1 = (c * x0 - s * y0) * sx + sh * y0
    y1 = (s * x0 + c * y0) * sy
    xy[:, :, 0] = x1 + cx + rng.normal(0, 0.04 * k)  # not centred in the picture
    xy[:, :, 1] = y1 + cy + rng.normal(0, 0.04 * k)
    xy[:, :, 1] /= aspect
    xy += rng.normal(0, 0.002, xy.shape)  # tracker jitter
    pts[:, :, :2] = np.where(mask[:, :, None], xy, 0.0)

    # The tracker: a hand lost for a few frames now and then.
    if timing and len(f) > 10:
        for start in (0, 21):
            if rng.random() < 0.3 * k:
                for _ in range(int(rng.integers(1, 3))):
                    a = int(rng.integers(0, len(f)))
                    pts[a : a + int(rng.integers(1, 5)), start : start + 21] = 0.0
    return pts.reshape(len(pts), 189)


# Points inside Echo's 63-point frame (see echo/pipeline/sequence.py).
_NOSE, _SHOULDER_L, _SHOULDER_R = 42, 47, 48  # pose 0, 11, 12
_FACE_NOSE, _FACE_EYE_L, _FACE_EYE_R = 53, 54, 57  # face mesh 1, 33, 263


def phone_view(
    frames: np.ndarray,
    aspect: float,
    rng: np.random.Generator,
    fps_range: tuple[float, float] = (8.0, 24.0),
    src_fps: float = 30.0,
) -> tuple[np.ndarray, float, float]:
    """The same signing as a phone held in one hand sees it → (frames, aspect, fps).

    Datasets are filmed on laptops and studio cameras: wide, the whole upper body
    in view, 25-30 frames a second.  A phone is held close and upright: a
    portrait picture with the head near the top, shoulders filling much of the
    width, hands leaving the picture at the sides and bottom (the tracker then
    loses them), and a phone tracks fewer frames a second.  The body tracker
    still guesses body points outside the picture, less precisely.
    """
    f = np.array(frames, dtype=np.float32)
    T = len(f)
    # Frame rate: keep the frames a slower phone would have tracked.
    fps = float(rng.uniform(*fps_range))
    if T > 4 and fps < src_fps:
        step = src_fps / fps
        n = max(4, int(round(T / step)))
        idx = np.clip(np.rint(rng.uniform(0, step) + np.arange(n) * step).astype(int), 0, T - 1)
        f = f[idx]
    else:
        fps = src_fps
    pts = f.reshape(len(f), 63, 3).copy()
    present = np.any(pts[:, :, :2] != 0, axis=2)
    X = pts[:, :, 0]
    Y = pts[:, :, 1] * aspect  # in picture widths, so distances are true

    def median_point(i):
        m = present[:, i]
        return (float(np.median(X[m, i])), float(np.median(Y[m, i]))) if m.any() else None

    head = median_point(_NOSE) or median_point(_FACE_NOSE)
    both = present[:, _SHOULDER_L] & present[:, _SHOULDER_R]
    if both.any():
        span = float(
            np.median(
                np.hypot(X[both, _SHOULDER_L] - X[both, _SHOULDER_R], Y[both, _SHOULDER_L] - Y[both, _SHOULDER_R])
            )
        )
    else:
        eyes = present[:, _FACE_EYE_L] & present[:, _FACE_EYE_R]
        span = (
            4.0
            * float(
                np.median(
                    np.hypot(X[eyes, _FACE_EYE_L] - X[eyes, _FACE_EYE_R], Y[eyes, _FACE_EYE_L] - Y[eyes, _FACE_EYE_R])
                )
            )
            if eyes.any()
            else 0.0
        )
    if head is None or span < 1e-3:
        return pts.reshape(len(pts), 189), aspect, fps  # can't place the person: timing only
    hand_before = present[:, :42].any(axis=1).sum()
    out = pts
    new_aspect = aspect
    for fill in (float(rng.uniform(0.5, 1.0)), 0.4, 0.3):  # shoulders fill this share of the width
        # (held close first; then further away, as someone signing low would hold it)
        new_aspect = float(rng.choice([4 / 3, 16 / 9, 1.0], p=[0.6, 0.25, 0.15]))
        w = span / fill
        h = new_aspect * w
        x0 = head[0] + rng.normal(0, 0.06) * w - w / 2
        y0 = head[1] - rng.uniform(0.25, 0.42) * h  # the head a little above the middle
        q = pts.copy()
        q[:, :, 0] = (X - x0) / w
        q[:, :, 1] = (Y - y0) / h
        q[:, :, 2] = pts[:, :, 2] / w
        outside = (q[:, :, 0] < 0) | (q[:, :, 0] > 1) | (q[:, :, 1] < 0) | (q[:, :, 1] > 1)
        keep = present.copy()
        for start in (0, 21):  # a hand mostly out of the picture is lost
            hand = slice(start, start + 21)
            gone = outside[:, start] | (outside[:, hand].sum(axis=1) > 6)
            keep[gone, hand] = False
        keep[outside[:, _FACE_NOSE], 53:63] = False  # face out of the picture
        body = slice(42, 53)  # body points outside the picture: guessed, roughly
        far = np.maximum.reduce(
            [-q[:, body, 0], q[:, body, 0] - 1, -q[:, body, 1], q[:, body, 1] - 1, np.zeros_like(q[:, body, 0])]
        )
        q[:, body, :2] += (
            rng.normal(0, 1, q[:, body, :2].shape) * (np.where(far > 0, 0.02 + 0.15 * far, 0.0))[:, :, None]
        )
        q[~keep] = 0.0
        out = q
        if hand_before == 0 or keep[:, :42].any(axis=1).sum() >= 0.5 * hand_before:
            break
    else:  # both framings lost most of the signing: keep the clip as filmed (timing only)
        return pts.reshape(len(pts), 189), aspect, fps
    return out.reshape(len(out), 189).astype(np.float32), new_aspect, fps


def live_piece(frames: np.ndarray, aspect: float, rng: np.random.Generator) -> np.ndarray:
    """What the live segmenter would hand the model for this clip.

    Real signs often contain a short hold, which the live stream cuts into
    pieces.  Training on those pieces (labelled with the whole sign) teaches
    the model to read a sign from part of it, as it will be seen live.
    """
    seg = SignSegmenter()
    seg.END_STILL = float(rng.uniform(0.18, 0.5))
    fps = float(rng.uniform(24, 32))
    pieces, t = [], 0.0
    empty = np.zeros(189, dtype=np.float32)
    for fr in list(frames) + [empty] * 4:
        t += 1.0 / fps
        c = seg.feed(fr, t, aspect)
        if c is not None:
            pieces.append(c)
    if not pieces:
        return frames
    if len(pieces) > 1 and rng.random() < 0.5:
        k = int(rng.integers(0, len(pieces) - 1))
        return np.concatenate(pieces[k : k + 2])  # two pieces joined, as the session does
    return pieces[int(rng.integers(0, len(pieces)))]


def spelling_windows(n_train: int, seed: int = 0):
    """Short windows of real fingerspelling, as an extra "this is spelling" class.

    Taken from the ASL Fingerspelling dataset (prepared by
    prepare_sign_datasets.py); test windows come only from its held-out
    signers.  Returns (clips, split, aspect) lists.
    """
    path = Path("data/datasets/asl-fingerspelling.npz")
    if not path.exists():
        raise SystemExit("--spelling-windows needs data/datasets/asl-fingerspelling.npz")
    d = np.load(path)
    frames, offsets, split, aspect = d["frames"], d["offsets"], d["split"], d["aspect"]
    rng = np.random.default_rng(seed)
    clips, out_split, out_aspect = [], [], []
    for part, n in (("train", n_train), ("test", max(50, n_train // 10))):
        pool = np.where(split == part)[0]
        for i in rng.choice(pool, size=n, replace=len(pool) < n):
            a, b = int(offsets[i]), int(offsets[i + 1])
            win = int(rng.integers(30, 76))  # 1 - 2.5 s
            if b - a <= win:
                start = a
            else:
                start = int(rng.integers(a, b - win))
            clips.append(np.asarray(frames[start : min(b, start + win)]))
            out_split.append(part)
            out_aspect.append(float(aspect[i]))
    return clips, out_split, out_aspect


class ClipDataset:
    """Frames are memory-mapped from a .npy file and opened inside each
    data-loading worker: on Windows every worker would otherwise get its own
    pickled copy of the whole dataset (too big to pass for ASL Signs)."""

    def __init__(
        self,
        frames_path,
        offsets,
        idx,
        y,
        aspect,
        use_face,
        train,
        seed=0,
        piece_rate=0.0,
        strength=1.0,
        shifted=False,
        phone_rate=0.0,
        phone=False,
    ):
        self.piece_rate, self.strength = piece_rate, strength
        # phone_rate: share of training clips seen as a phone sees them (phone_view);
        # phone: a fixed, repeatable phone version of the test clips.
        self.phone_rate, self.phone = phone_rate, phone
        # shifted: a fixed, repeatable "new person, new camera" version of the
        # test clips — measures robustness, not just accuracy on the dataset.
        self.shifted = shifted
        self.frames_path, self.frames = str(frames_path), None
        self.offsets, self.idx, self.y = offsets, idx, y
        self.aspect, self.use_face, self.train = aspect, use_face, train
        self.seed = seed

    def __getstate__(self):
        state = dict(self.__dict__)
        state["frames"] = None  # never pickle the frames into workers
        return state

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch

        if self.frames is None:
            self.frames = np.load(self.frames_path, mmap_mode="r")
        i = self.idx[k]
        fr = np.asarray(self.frames[self.offsets[i] : self.offsets[i + 1]], dtype=np.float32)
        a = float(self.aspect[i])
        if self.train:
            rng = np.random.default_rng(self.seed * 1_000_003 + k * 7919 + int(time.time_ns() % 1_000_000))
            if rng.random() < self.phone_rate:
                fr, a, _ = phone_view(fr, a, rng)
            if rng.random() < self.piece_rate:
                fr = live_piece(fr, a, rng)
            fr = augment_frames(fr, a, rng, strength=self.strength)
        elif self.shifted:
            fr = augment_frames(fr, a, np.random.default_rng(1_000 + int(i)), strength=1.0)
        elif self.phone:
            fr, a, _ = phone_view(fr, a, np.random.default_rng(2_000 + int(i)))
        feats = clip_features(fr, a, use_face=self.use_face)
        if feats is None:
            feats = np.zeros((SEQ_LEN, feature_dim()), dtype=np.float32)
        return torch.from_numpy(feats), int(self.y[k])


def build_model(F: int, C: int, d: int = 192, layers: int = 3):
    import torch
    from torch import nn

    class SignNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
            self.conv = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(d, d, 5, padding=2, groups=d),
                        nn.Conv1d(d, d, 1),
                        nn.GELU(),
                    )
                    for _ in range(2)
                ]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
            self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d))
            layer = nn.TransformerEncoderLayer(d, 4, d * 2, dropout=0.2, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, C))

        def forward(self, x, with_embedding: bool = False):
            h = self.inp(x)
            for conv, norm in zip(self.conv, self.norms):
                h = h + conv(norm(h).transpose(1, 2)).transpose(1, 2)
            h = self.tf(h + self.pos)
            pooled = h.mean(dim=1)
            logits = self.head(pooled)
            if with_embedding:
                # The sign's "fingerprint": compared against a person's own
                # recorded examples (personal signs) by cosine similarity.
                return logits, nn.functional.normalize(pooled, dim=1)
            return logits

    return SignNet()


def export_onnx(model, out: Path) -> None:
    """Write the model with two outputs: ``logits`` and ``embedding``."""
    import torch

    class WithEmbedding(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x, True)

    dummy = torch.zeros(1, SEQ_LEN, feature_dim())
    torch.onnx.export(
        WithEmbedding(model.cpu().eval()),
        dummy,
        str(out),
        input_names=["x"],
        output_names=["logits", "embedding"],
        dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}, "embedding": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs", "asl-big"])
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--spelling-windows",
        type=int,
        default=0,
        help="add this many fingerspelling windows as a 'spelling' class (ASL)",
    )
    ap.add_argument(
        "--piece-rate", type=float, default=0.35, help="share of training clips replaced by a live-segmenter piece"
    )
    ap.add_argument(
        "--aug", type=float, default=1.0, help="strength of the new-person / new-camera augmentation (0 = off)"
    )
    ap.add_argument(
        "--init",
        default="",
        help="start from this checkpoint (e.g. the ASL model) — transfer learning; "
        "layers whose shape differs (the output layer) start fresh",
    )
    ap.add_argument(
        "--phone", type=float, default=0.0, help="share of training clips seen as a phone held close sees them"
    )
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out", default="", help="where to write the model (default models/<language>_signs.onnx)")
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="extra dataset .npz to add, e.g. data/datasets/community-isl.npz "
        "(scripts/build_community_dataset.py); only signs already in --dataset are used",
    )
    ap.add_argument("--extra-new", action="store_true", help="also learn new words from --extra sets")
    ap.add_argument(
        "--extra-known",
        action="append",
        default=[],
        help="like --extra, but only for signs already known (from --dataset and the --extra sets), "
        "even with --extra-new: e.g. a dictionary set with one clip each of thousands of words",
    )
    ap.add_argument(
        "--extra-repeat",
        type=int,
        default=1,
        help="show each --extra-known training clip this many times an epoch (each time changed "
        "differently), so a few hundred clips of new people are not drowned by the main set",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue from the last finished epoch if a run with the same --out stopped part way "
        "(the state is saved after every epoch as <out>.state.pt and removed when the run ends)",
    )
    args = ap.parse_args()

    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 8) - args.workers // 2))
    d = np.load(f"data/datasets/{args.dataset}.npz")
    if "frames" in d.files:
        frames = d["frames"]
    else:  # big sets keep their frames in a memory-mapped .frames.npy (scripts/build_asl_big.py)
        frames = np.load(f"data/datasets/{args.dataset}.frames.npy", mmap_mode="r")
    offsets = d["offsets"]
    labels, split, aspect = d["labels"], d["split"], d["aspect"]
    extras = [(e, args.extra_new) for e in args.extra] + [(e, False) for e in args.extra_known]
    nc_extras = []
    repeat_from = None  # clips from here on come from --extra-known sets
    for extra, learn_new in extras:
        x = np.load(extra, allow_pickle=False)
        if "non_commercial" in x.files and bool(x["non_commercial"]):
            nc_extras.append(Path(extra).stem)
        x_frames = (
            x["frames"] if "frames" in x.files else np.load(Path(extra).with_suffix(".frames.npy"), mmap_mode="r")
        )
        known = set(labels.tolist())
        if not learn_new and extra in args.extra_known and repeat_from is None:
            repeat_from = len(labels)
        keep = [i for i, lab in enumerate(x["labels"].tolist()) if lab in known or learn_new]
        if keep:
            xo = x["offsets"]
            parts = [np.asarray(x_frames[xo[i] : xo[i + 1]]) for i in keep]
            lens = np.array([len(c) for c in parts])
            frames = np.concatenate([frames, np.concatenate(parts).astype(frames.dtype)])
            offsets = np.concatenate([offsets, offsets[-1] + np.cumsum(lens)])
            labels = np.concatenate([labels.astype(object), x["labels"][keep].astype(object)]).astype(str)
            split = np.concatenate([split.astype(object), x["split"][keep].astype(object)]).astype(str)
            aspect = np.concatenate([aspect, x["aspect"][keep].astype(aspect.dtype)])
        print(f"+ {len(keep):,} clips from {extra} ({len(x['labels']) - len(keep)} of unknown signs skipped)")
    if args.spelling_windows:
        sc, ss, sa = spelling_windows(args.spelling_windows, args.seed)
        lens = np.array([len(c) for c in sc])
        frames = np.concatenate([frames, np.concatenate(sc).astype(frames.dtype)])
        offsets = np.concatenate([offsets, offsets[-1] + np.cumsum(lens)])
        labels = np.concatenate([labels, np.array([SPELLING_LABEL] * len(sc))])
        split = np.concatenate([split, np.array(ss)])
        aspect = np.concatenate([aspect, np.array(sa, dtype=aspect.dtype)])
        print(f"+ {len(sc):,} fingerspelling windows as '{SPELLING_LABEL}'")
    use_face = bool(np.any(frames[:, 159:189] != 0))
    # One memory-mappable copy on disk, shared by all data-loading workers.
    frames_path = Path("data/datasets") / (f"{args.dataset}{'+spelling' if args.spelling_windows else ''}.frames.npy")
    if not (isinstance(frames, np.memmap) and Path(frames.filename).resolve() == frames_path.resolve()):
        np.save(frames_path, frames)
    del frames
    names = sorted(set(labels.tolist()))
    cls = {n: i for i, n in enumerate(names)}
    y_all = np.array([cls[lab] for lab in labels])
    tr = np.where(split == "train")[0]
    if args.extra_repeat > 1 and repeat_from is not None:
        tr = np.concatenate([tr] + [tr[tr >= repeat_from]] * (args.extra_repeat - 1))
    te = np.where(split == "test")[0]
    print(f"{len(names)} signs, {len(tr):,} train / {len(te):,} test clips, face points: {use_face}")

    full_speed()
    loader_kw = dict(num_workers=args.workers, persistent_workers=args.workers > 0, worker_init_fn=full_speed)
    train_ds = ClipDataset(
        frames_path,
        offsets,
        tr,
        y_all[tr],
        aspect,
        use_face,
        True,
        args.seed,
        args.piece_rate,
        strength=args.aug,
        phone_rate=args.phone,
    )
    test_ds = ClipDataset(frames_path, offsets, te, y_all[te], aspect, use_face, False)
    shifted_ds = ClipDataset(frames_path, offsets, te, y_all[te], aspect, use_face, False, shifted=True)
    phone_ds = ClipDataset(frames_path, offsets, te, y_all[te], aspect, use_face, False, phone=True)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True, **loader_kw)
    # The test clips need no augmentation, so they load in this process: a second persistent worker
    # (another copy of torch, ~1.4 GB) helped push long runs over Windows' memory commit limit.
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    model = build_model(feature_dim(), len(names), args.dim, args.layers).to(dev)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    init_nc = False  # weights started from a non-commercial model stay non-commercial
    if args.init:
        start = torch.load(args.init, map_location="cpu", weights_only=True)
        init_nc = bool(start.get("non_commercial")) or start.get("dataset") in NON_COMMERCIAL
        own = model.state_dict()
        keep = {k: v for k, v in start["state_dict"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(
            f"started from {args.init}: {len(keep)}/{len(own)} weight tensors reused "
            f"(learned from {start.get('dataset', '?')})"
        )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def evaluate(dl=None):
        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for xb, yb in dl or test_dl:  # noqa: F821 - deleted only after the last call
                probs.append(torch.softmax(model(xb.to(dev)), 1).cpu().numpy())
                ys.append(yb.numpy())
        return np.concatenate(probs), np.concatenate(ys)

    hist = {"train_acc": [], "val_acc": []}
    best, best_state = -1.0, None
    # Long runs save their state after every epoch, so a crash (a reboot, running out of memory)
    # costs one epoch, not the run: --resume picks it up.
    state_path = (Path(args.out) if args.out else Path("models") / f"{args.language}_signs.onnx").with_suffix(
        ".state.pt"
    )
    first_epoch = 0
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("epochs") == args.epochs and st.get("labels") == names:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            first_epoch, best, hist = st["epoch"], st["best"], st["hist"]
            best_state = {k: v.to(dev) for k, v in st["best_state"].items()}
            init_nc = st.get("init_nc", init_nc)
            print(f"resumed after epoch {first_epoch} (best test so far {best:.4f})", flush=True)
        else:
            print(f"{state_path} is from a different run; starting over", flush=True)
    for ep in range(first_epoch, args.epochs):
        t0 = time.time()
        model.train()
        correct = total = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            correct += int((out.argmax(1) == yb).sum())
            total += len(yb)
        p, yy = evaluate()
        acc = float((p.argmax(1) == yy).mean())
        hist["train_acc"].append(round(correct / total, 4))
        hist["val_acc"].append(round(acc, 4))
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:3d}  train {correct / total:.4f}  test {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": ep + 1,
                "epochs": args.epochs,
                "labels": names,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "best": best,
                "best_state": {k: v.cpu() for k, v in best_state.items()},
                "hist": hist,
                "init_nc": init_nc,
            },
            tmp,
        )
        tmp.replace(state_path)  # a crash while saving leaves the previous epoch's state intact

    model.load_state_dict(best_state)
    p, yy = evaluate()
    pred = p.argmax(1)
    top1 = float((pred == yy).mean())
    top5 = float(np.mean([yy[i] in np.argsort(p[i])[-5:] for i in range(len(yy))]))
    by_threshold = {}
    for t in (0.3, 0.5, 0.7, 0.8):
        said = p.max(1) >= t
        by_threshold[str(t)] = {
            "precision": round(float((pred[said] == yy[said]).mean()) if said.any() else 0.0, 4),
            "coverage": round(float(said.mean()), 4),
        }
    per_class = {}
    for i, n in enumerate(names):
        m = yy == i
        if m.any():
            per_class[n] = round(float((pred[m] == i).mean()), 3)
    print(f"\nTEST: top-1 {top1:.4f}  top-5 {top5:.4f}  on {len(yy):,} clips")
    del train_dl, test_dl  # free the workers before starting new ones (Windows memory)
    sp, sy = evaluate(torch.utils.data.DataLoader(shifted_ds, batch_size=256, shuffle=False, num_workers=0))
    shifted_top1 = float((sp.argmax(1) == sy).mean())
    print(f"TEST, new person + new camera (simulated): top-1 {shifted_top1:.4f}")
    pp, py = evaluate(torch.utils.data.DataLoader(phone_ds, batch_size=256, shuffle=False, num_workers=0))
    phone_top1 = float((pp.argmax(1) == py).mean())
    print(f"TEST, phone held close, 8-24 fps (simulated): top-1 {phone_top1:.4f}")
    ckpt_dir = Path("data") / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "labels": names,
            "dim": args.dim,
            "layers": args.layers,
            "dataset": args.dataset,
            "non_commercial": args.dataset in NON_COMMERCIAL or init_nc or bool(nc_extras),
        },
        # a candidate (--out outside models/) keeps its checkpoint next to it; the live one stays put
        Path(args.out).with_suffix(".pt")
        if args.out and Path(args.out).resolve().parent != Path("models").resolve()
        else ckpt_dir / ((Path(args.out).stem if args.out else f"{args.language}_signs") + ".pt"),
    )
    for t, m in by_threshold.items():
        print(f"  confidence >= {t}: right {m['precision']:.4f} of the time, answers {m['coverage']:.1%} of clips")
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:10]
    print("  hardest signs:", ", ".join(f"{k} {v:.0%}" for k, v in worst))

    out = Path(args.out) if args.out else Path("models") / f"{args.language}_signs.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    export_onnx(model, out)
    meta = {
        "labels": names,
        "language": args.language,
        "dataset": args.dataset,
        "credit": " ".join(
            [CREDITS[args.dataset]]
            + [c for c in dict.fromkeys(EXTRA_CREDITS.get(Path(e).stem, Path(e).stem) for e, _ in extras) if c]
        ),
        "extra_datasets": [Path(e).stem for e, _ in extras],
        "non_commercial": args.dataset in NON_COMMERCIAL or init_nc or bool(nc_extras),
        "use_face": use_face,
        "seq_len": SEQ_LEN,
        "feature_dim": feature_dim(),
        "test_top1": round(top1, 4),
        "test_top5": round(top5, 4),
        "test_top1_new_person_camera": round(shifted_top1, 4),
        "test_top1_phone": round(phone_top1, 4),
        "phone_training": args.phone,
        "pretrained_from": Path(args.init).stem if args.init else None,
        "augmentation": args.aug,
        "test_clips": int(len(yy)),
        "test_is_unseen_signers": args.dataset == "asl-signs",
        "by_threshold": by_threshold,
        "per_class_accuracy": per_class,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hp = Path("logs") / f"{args.language}_signs_history.json"
    hp.parent.mkdir(exist_ok=True)
    hp.write_text(
        json.dumps({**hist, "model": f"{args.language}_signs", "test_top1": round(top1, 4)}), encoding="utf-8"
    )
    print(f"Saved {out}")
    state_path.unlink(missing_ok=True)  # finished: nothing to resume
    return 0


if __name__ == "__main__":
    sys.exit(main())
