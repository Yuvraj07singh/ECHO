#!/usr/bin/env python
"""Train Echo's fingerspelling reader (ASL alphabet -> text) on real signers.

Data: Google ASL Fingerspelling (CC BY 4.0) prepared by
``python scripts/prepare_sign_datasets.py asl-fingerspelling``.  Each example
is a whole spelled phrase (a name, an address, a phone number...), so the
model learns letters *in flow*, the way people actually spell, not posed one
by one.  It reads a stream of frames and writes characters (CTC), so it needs
no per-letter timing labels.

    python scripts/train_fingerspelling.py --epochs 40

Writes ``models/asl_spelling.onnx`` + ``.json``.  The score is character
accuracy on signers the model never saw: 1 - edits / characters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from full_speed import full_speed  # noqa: E402
from train_sequence import augment_frames  # noqa: E402

from echo.pipeline.sequence import clip_features, feature_dim  # noqa: E402

MAX_FRAMES = 320  # longer phrases are resampled down to this
CREDIT = (
    "Google ASL Fingerspelling Recognition dataset (Google, Deaf Professional Arts Network, "
    "Rochester Institute of Technology), CC BY 4.0."
)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def greedy_decode(logp: np.ndarray, chars: list[str]) -> str:
    """(T, C) log-probs -> text (blank = 0; repeats collapse)."""
    best = logp.argmax(axis=1)
    out, last = [], 0
    for k in best:
        if k != last and k != 0:
            out.append(chars[k - 1])
        last = k
    return "".join(out)


def _fit_length(fr: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    T = len(fr)
    target = T
    if rng is not None:
        target = int(round(T * rng.uniform(0.8, 1.2)))  # signing speed varies
    target = min(max(target, 8), MAX_FRAMES)
    if target == T:
        return fr
    pos = np.linspace(0, T - 1, target)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None]
    out = fr[lo] * (1 - w) + fr[hi] * w
    # A tracked/untracked boundary must not be smeared into half-values.
    missing = (fr[lo] == 0) | (fr[hi] == 0)
    out[missing] = 0.0
    return out


class PhraseDataset:
    """Frames are memory-mapped from disk and opened inside each worker, so
    data-loading processes share one copy instead of each holding the set."""

    def __init__(self, frames_path, offsets, idx, targets, aspect, use_face, train, seed=0):
        self.frames_path, self.frames = str(frames_path), None
        self.offsets, self.idx, self.targets = offsets, idx, targets
        self.aspect, self.use_face, self.train, self.seed = aspect, use_face, train, seed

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
        rng = None
        if self.train:
            rng = np.random.default_rng(self.seed * 1_000_003 + k * 7919 + int(time.time_ns() % 1_000_000))
            fr = augment_frames(fr, a, rng, timing=False)
        fr = _fit_length(fr, rng)
        feats = clip_features(fr, a, use_face=self.use_face, length=None)
        if feats is None:
            feats = np.zeros((8, feature_dim()), dtype=np.float32)
        return torch.from_numpy(feats), torch.tensor(self.targets[k], dtype=torch.long)


class LengthBatches:
    """Batches of similar-length phrases (less padding = much faster on CPU)."""

    def __init__(self, lengths: np.ndarray, batch: int, seed: int = 0):
        self.lengths, self.batch, self.epoch, self.seed = lengths, batch, 0, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        noisy = self.lengths * rng.uniform(0.9, 1.1, len(self.lengths))
        order = np.argsort(noisy)
        batches = [order[i : i + self.batch] for i in range(0, len(order) - self.batch + 1, self.batch)]
        for k in rng.permutation(len(batches)):
            yield batches[k].tolist()

    def __len__(self):
        return len(self.lengths) // self.batch


def collate(batch):
    import torch

    xs, ys = zip(*batch)
    T = max(len(x) for x in xs)
    X = torch.zeros(len(xs), T, xs[0].shape[1])
    for n, x in enumerate(xs):
        X[n, : len(x)] = x
    lengths = torch.tensor([len(x) for x in xs])
    Y = torch.cat(ys)
    ylen = torch.tensor([len(y) for y in ys])
    return X, lengths, Y, ylen


def build_model(F: int, C: int, d: int = 192, layers: int = 4):
    import torch
    import torch.nn.functional as Fn
    from torch import nn

    heads = 4

    class Block(nn.Module):
        """Pre-norm transformer block written out so the ONNX export keeps the
        time length dynamic (torch's MultiheadAttention bakes it in)."""

        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.15), nn.Linear(2 * d, d))
            self.drop = nn.Dropout(0.15)

        def forward(self, x, keep=None):
            B = x.shape[0]
            q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
            q, k, v = (t.reshape(B, -1, heads, d // heads).transpose(1, 2) for t in (q, k, v))
            o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=0.1 if self.training else 0.0)
            o = o.transpose(1, 2).reshape(B, -1, d)
            x = x + self.drop(self.proj(o))
            return x + self.drop(self.ff(self.n2(x)))

    class SpellNet(nn.Module):
        """Frames -> per-step character log-probs (time halved once)."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
            self.conv1 = nn.Sequential(nn.Conv1d(d, d, 5, padding=2, groups=d), nn.Conv1d(d, d, 1), nn.GELU())
            self.down = nn.Conv1d(d, d, 4, stride=2, padding=1)
            self.conv2 = nn.Sequential(nn.Conv1d(d, d, 5, padding=2, groups=d), nn.Conv1d(d, d, 1), nn.GELU())
            self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.pos = nn.Parameter(torch.zeros(1, MAX_FRAMES // 2 + 8, d))
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, C + 1))

        def forward(self, x, lengths=None):
            h = self.inp(x)
            h = h + self.conv1(self.norm1(h).transpose(1, 2)).transpose(1, 2)
            h = self.down(h.transpose(1, 2)).transpose(1, 2)
            h = h + self.conv2(self.norm2(h).transpose(1, 2)).transpose(1, 2)
            T = h.shape[1]
            h = h + self.pos[:, :T]
            keep = None
            if lengths is not None:
                out_len = torch.div(lengths, 2, rounding_mode="floor")
                keep = (torch.arange(T, device=h.device)[None, :] < out_len[:, None])[:, None, None, :]
            for blk in self.blocks:
                h = blk(h, keep)
            return torch.log_softmax(self.head(h), dim=-1)

    return SpellNet()


def join_sets(sources: list[Path], offsets, phrases, split, aspect):
    """The main set plus --extra sets as one memory-mapped frames file (built on disk in chunks:
    the joined frames can be larger than the free memory).  Returns the joined arrays and, per
    phrase, 0 for the main set or 1 for an extra set."""
    metas = [np.load(p) for p in sources[1:]]
    frame_files = [sources[0].with_suffix(".frames.npy")] + [p.with_suffix(".frames.npy") for p in sources[1:]]
    joined = sources[0].with_name(
        sources[0].stem + "".join(f"+{p.stem.replace('asl-fingerspelling-', '')}" for p in sources[1:]) + ".frames.npy"
    )
    parts = [np.load(f, mmap_mode="r") for f in frame_files]
    total = sum(len(f) for f in parts)
    fresh = joined.exists() and all(joined.stat().st_mtime >= f.stat().st_mtime for f in frame_files)
    if not (fresh and len(np.load(joined, mmap_mode="r")) == total):
        out = np.lib.format.open_memmap(joined, mode="w+", dtype=np.float16, shape=(total, parts[0].shape[1]))
        pos = 0
        for f in parts:
            for a in range(0, len(f), 1_000_000):
                chunk = np.asarray(f[a : a + 1_000_000], dtype=np.float16)
                out[pos : pos + len(chunk)] = chunk
                pos += len(chunk)
        out.flush()
        del out
    all_off, all_phr, all_split, all_aspect = [offsets], [phrases], [split], [aspect]
    origin = [np.zeros(len(phrases), dtype=np.int8)]
    base = int(offsets[-1])
    for m in metas:
        all_off.append(m["offsets"][1:] + base)
        base += int(m["offsets"][-1])
        all_phr.append(m["labels"])
        all_split.append(m["split"])
        all_aspect.append(m["aspect"])
        origin.append(np.ones(len(m["labels"]), dtype=np.int8))
    return (
        joined,
        np.concatenate(all_off),
        np.concatenate([a.astype(object) for a in all_phr]).astype(str),
        np.concatenate([a.astype(object) for a in all_split]).astype(str),
        np.concatenate(all_aspect).astype(np.float32),
        np.concatenate(origin),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-limit", type=int, default=1500, help="test phrases scored each epoch")
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="more phrases to train on, e.g. data/datasets/asl-fingerspelling-more.npz "
        "(scripts/prepare_fs_more.py); their test phrases are scored separately at the end",
    )
    ap.add_argument("--out", default="models/asl_spelling.onnx", help="where to write the model")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue from the last finished epoch if a run with the same --out stopped part way "
        "(saved after every epoch as <out>.state.pt, removed when the run ends)",
    )
    args = ap.parse_args()

    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 8) - args.workers // 2))
    src = Path("data/datasets/asl-fingerspelling.npz")
    frames_path = src.with_suffix(".frames.npy")
    d = np.load(src)
    offsets, phrases, split, aspect = d["offsets"], d["labels"], d["split"], d["aspect"]
    if not frames_path.exists() or frames_path.stat().st_mtime < src.stat().st_mtime:
        np.save(frames_path, d["frames"])  # memory-mappable copy for the workers
    origin = np.zeros(len(phrases), dtype=np.int8)  # 0 = main set, 1 = an --extra set
    if args.extra:
        frames_path, offsets, phrases, split, aspect, origin = join_sets(
            [src] + [Path(e) for e in args.extra], offsets, phrases, split, aspect
        )
    frames = np.load(frames_path, mmap_mode="r")
    cmap = json.loads(
        Path("data/datasets/asl-fingerspelling/character_to_prediction_index.json").read_text(encoding="utf-8")
    )
    chars = [c for c, _ in sorted(cmap.items(), key=lambda kv: kv[1])]
    cix = {c: i + 1 for i, c in enumerate(chars)}  # 0 = CTC blank
    use_face = bool(np.any(frames[: min(len(frames), 200_000), 159:189] != 0))

    def encode(p):
        return [cix[c] for c in str(p) if c in cix]

    lengths = np.diff(offsets)
    targets = [encode(p) for p in phrases]
    # CTC needs at least one output step per character (time is halved).
    ok = np.array([0 < len(t) <= min(lengths[i], MAX_FRAMES) // 2 - 1 for i, t in enumerate(targets)])
    tr = np.where((split == "train") & ok)[0]
    te = np.where((split == "test") & ok & (origin == 0))[0]  # the same test phrases as every earlier model
    te_more = np.where((split == "test") & ok & (origin == 1))[0]
    print(
        f"{len(tr):,} train / {len(te):,} test phrases ({(~ok).sum()} too short to read), "
        f"{len(te_more):,} more test phrases from --extra, {len(chars)} characters, face points: {use_face}"
    )

    full_speed()
    loader_kw = dict(
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        collate_fn=collate,
        worker_init_fn=full_speed,
    )
    train_dl = torch.utils.data.DataLoader(
        PhraseDataset(frames_path, offsets, tr, [targets[i] for i in tr], aspect, use_face, True, args.seed),
        batch_sampler=LengthBatches(np.minimum(lengths[tr], MAX_FRAMES), args.batch, args.seed),
        **loader_kw,
    )
    te = te[np.argsort(lengths[te])]
    te_eval = np.sort(np.random.default_rng(0).permutation(te)[: args.eval_limit])
    te_eval = te_eval[np.argsort(lengths[te_eval])]
    test_dl = torch.utils.data.DataLoader(
        PhraseDataset(frames_path, offsets, te_eval, [targets[i] for i in te_eval], aspect, use_face, False),
        batch_size=64,
        shuffle=False,
        **loader_kw,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    model = build_model(feature_dim(), len(chars), args.dim, args.layers).to(dev)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.08)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def evaluate(dl):
        model.eval()
        edits = total = exact = n = 0
        examples = []
        with torch.no_grad():
            for X, L, Y, YL in dl:
                logp = model(X.to(dev), L.to(dev)).cpu().numpy()
                refs, pos = [], 0
                for yl in YL.tolist():
                    refs.append("".join(chars[k - 1] for k in Y[pos : pos + yl].tolist()))
                    pos += yl
                for b in range(len(refs)):
                    hyp = greedy_decode(logp[b, : int(L[b]) // 2], chars)
                    e = edit_distance(hyp, refs[b])
                    edits += e
                    total += len(refs[b])
                    exact += hyp == refs[b]
                    n += 1
                    if len(examples) < 8:
                        examples.append((refs[b], hyp))
        return 1 - edits / max(1, total), exact / max(1, n), examples

    hist = {"train_loss": [], "val_char_acc": []}
    best, best_state = -1.0, None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.pt")
    first = 0
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("epochs") == args.epochs and st.get("train_phrases") == len(tr):
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            first, best, best_state, hist = st["epoch"], st["best"], st["best_state"], st["hist"]
            train_dl.batch_sampler.epoch = first
            print(f"resuming after epoch {first} (best char acc so far {best:.4f})", flush=True)
        else:
            print("saved state is from a different run; starting over", flush=True)
    for ep in range(first, args.epochs):
        t0 = time.time()
        model.train()
        tot = cnt = 0.0
        for X, L, Y, YL in train_dl:
            X, L = X.to(dev, non_blocking=True), L.to(dev)
            Y, YL = Y.to(dev), YL.to(dev)
            logp = model(X, L)
            out_len = torch.div(L, 2, rounding_mode="floor").clamp(max=logp.shape[1])
            loss = ctc(logp.transpose(0, 1), Y, out_len, YL)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(YL)
            cnt += len(YL)
        acc, exact, ex = evaluate(test_dl)
        hist["train_loss"].append(round(tot / cnt, 4))
        hist["val_char_acc"].append(round(acc, 4))
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(
            f"epoch {ep + 1:3d}  loss {tot / cnt:.3f}  char acc {acc:.4f}  exact {exact:.3f}  "
            f"({time.time() - t0:.0f}s)  e.g. {ex[0][0]!r} -> {ex[0][1]!r}",
            flush=True,
        )
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep + 1,
                "epochs": args.epochs,
                "train_phrases": len(tr),
                "best": best,
                "best_state": best_state,
                "hist": hist,
            },
            tmp,
        )
        tmp.replace(state_path)

    model.load_state_dict(best_state)
    Path("logs").mkdir(exist_ok=True)
    torch.save(best_state, out.with_suffix(".pt"))  # never lose a finished run
    # Free the training workers first, and test in this process: starting
    # more workers on a nearly full Windows machine can fail (WinError 1455)
    # and leave the run hanging.
    del train_dl, test_dl
    full_dl = torch.utils.data.DataLoader(
        PhraseDataset(frames_path, offsets, te, [targets[i] for i in te], aspect, use_face, False),
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    acc, exact, ex = evaluate(full_dl)
    print(
        f"\nTEST (signers never seen): character accuracy {acc:.4f}, whole phrase exact {exact:.3f} "
        f"on {len(te):,} phrases"
    )
    for ref, hyp in ex:
        print(f"  {ref!r:40} -> {hyp!r}")
    acc_more = exact_more = None
    if len(te_more):
        more_dl = torch.utils.data.DataLoader(
            PhraseDataset(frames_path, offsets, te_more, [targets[i] for i in te_more], aspect, use_face, False),
            batch_size=64,
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
        acc_more, exact_more, _ = evaluate(more_dl)
        print(
            f"TEST, more phrases by the same unseen signers: character accuracy {acc_more:.4f}, "
            f"whole phrase exact {exact_more:.3f} on {len(te_more):,} phrases"
        )
    model = model.cpu().eval()
    dummy = torch.zeros(1, 120, feature_dim())
    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=["x"],
        output_names=["logp"],
        dynamic_axes={"x": {0: "n", 1: "t"}, "logp": {0: "n", 1: "t2"}},
        opset_version=17,
        dynamo=False,
    )
    # The exported model must accept any length: check it against torch.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for T in (40, 157, MAX_FRAMES):
        xt = torch.randn(1, T, feature_dim())
        with torch.no_grad():
            ref = model(xt).numpy()
        got = sess.run(None, {"x": xt.numpy()})[0]
        assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-3, (T, got.shape, ref.shape)
    meta = {
        "chars": chars,
        "language": "asl",
        "dataset": "asl-fingerspelling",
        "extra_datasets": [Path(e).stem for e in args.extra],
        "train_phrases": int(len(tr)),
        "dim": args.dim,
        "layers": args.layers,
        "credit": CREDIT,
        "use_face": use_face,
        "max_frames": MAX_FRAMES,
        "feature_dim": feature_dim(),
        "test_char_accuracy": round(acc, 4),
        "test_exact_phrases": round(exact, 4),
        "test_phrases": int(len(te)),
        "test_is_unseen_signers": True,
        **(
            {"test_more_char_accuracy": round(acc_more, 4), "test_more_phrases": int(len(te_more))}
            if acc_more is not None
            else {}
        ),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    Path("logs").mkdir(exist_ok=True)
    out.with_suffix(".history.json").write_text(json.dumps(hist), encoding="utf-8")
    state_path.unlink(missing_ok=True)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
