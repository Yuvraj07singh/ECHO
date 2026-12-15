#!/usr/bin/env python
"""Teach the fluent reader *your* signing (personal adaptation).

Uses what you recorded on /contribute (``data/custom``):

* **My own sign** takes: single signs.  New words join the vocabulary; known
  words learn your way of signing them.  They are mixed into fluent sentences
  with the dataset's signs, so Echo learns them *inside* flowing signing.
* **My sentence** takes: whole sentences, e.g. "my name Y-U-V-R-A-J".  Spelled
  parts (letters joined by ``-``) are left to the fingerspelling reader.

Always starts from the base model (``data/checkpoints/<lang>_continuous.pt``),
so re-running after recording more takes never stacks old adaptations.
Ordinary sentences from the dataset stay in the mix so Echo doesn't forget
everyone else's signing; the new model is only saved if general accuracy
(signers never seen) stays within ``--max-general-loss`` of the base.

    python scripts/adapt_continuous.py --language asl
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from echo.pipeline.personal import cut_signs  # noqa: E402
from echo.pipeline.sequence import clip_features, feature_dim  # noqa: E402
from train_continuous import (MAX_FRAMES, OTHER, SentenceDataset, edit_distance, frames_file,  # noqa: E402
                              greedy_words, make_sentence)
from train_sequence import augment_frames  # noqa: E402

SPELLED = re.compile(r"^([A-Za-z]-)+[A-Za-z]$")  # Y-U-V-R-A-J


def key(word: str) -> str:
    return "".join(ch for ch in str(word).lower() if ch not in "_- ")


def sentence_words(label: str) -> list[str]:
    """The signed words of a sentence label (spelled names left out)."""
    return [w.lower() for w in str(label).replace("_", " ").split() if not SPELLED.match(w)]


def load_personal(custom_dir: Path, language: str):
    """[(kind, label or words, frames, aspect, group)] from the person's recordings."""
    out = []
    for jp in sorted(custom_dir.glob("*.json")):
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(meta.get("language", "asl")).lower() != language:
            continue
        q = meta.get("quality")
        if isinstance(q, dict) and q.get("ok") is False:
            continue
        npy = custom_dir / Path(str(meta.get("npy_file", ""))).name
        if not npy.exists():
            continue
        fr = np.load(npy).astype(np.float32)
        if fr.ndim != 2 or fr.shape[1] != 189:
            continue
        a = float(meta.get("video_aspect") or 0.75)
        label = str(meta.get("label", "")).strip()
        if meta.get("kind") == "sentence":
            words = sentence_words(label)
            if words:
                out.append(("sentence", words, fr, a, " ".join(words)))
        else:
            clips = cut_signs(fr, a)
            if clips:
                clip = max(clips, key=len)
                out.append(("sign", label.lower().replace(" ", "_"), clip, a, label.lower()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    ap.add_argument("--custom", default=str(ROOT / "data/custom"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-general-loss", type=float, default=0.03,
                    help="largest allowed rise in word error on signers never seen")
    ap.add_argument("--check-sentences", type=int, default=300)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import torch
    from torch import nn

    import train_fingerspelling as tf
    from train_fingerspelling import build_model, collate

    tf.MAX_FRAMES = MAX_FRAMES
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    lang = args.language
    ckpt_path = ROOT / "data/checkpoints" / f"{lang}_continuous.pt"
    model_path = ROOT / "models" / f"{lang}_continuous.onnx"
    base_meta = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    names: list[str] = list(ck["labels"])
    base_n = len(names)
    by_key = {key(w): i for i, w in enumerate(names)}

    personal = load_personal(Path(args.custom), lang)
    if not personal:
        print(f"No {lang.upper()} recordings in {args.custom} yet: record signs or sentences on /contribute.")
        return 1

    def word_id(w: str) -> int:
        k = key(w)
        if k not in by_key:
            by_key[k] = len(names)
            names.append(w)
        return by_key[k]

    items = []
    for kind, lab, fr, a, group in personal:
        ids = [word_id(w) for w in (lab if kind == "sentence" else [lab])]
        items.append({"kind": kind, "ids": ids, "frames": fr, "aspect": a, "group": group})
    new_words = names[base_n:]
    # Hold one take of everything recorded 2+ times back for the check.
    groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        groups.setdefault(it["group"], []).append(i)
    held = {g[-1] for g in groups.values() if len(g) >= 2}
    train_items = [it for i, it in enumerate(items) if i not in held]
    check_items = [it for i, it in enumerate(items) if i in held]
    print(f"{len(items)} takes ({sum(it['kind'] == 'sentence' for it in items)} sentences); "
          f"{len(groups)} different signs/sentences; new words: {new_words or 'none'}; "
          f"{len(check_items)} takes held back to check")

    # --- the base dataset (so Echo keeps everyone else's signing) ----------
    dataset = base_meta.get("dataset", "include" if lang == "isl" else "asl-signs")
    src_path, d = frames_file(dataset)
    labels, split, signer = d["labels"], d["split"], d["signer"]
    cls = {w: i for i, w in enumerate(names[:base_n])}
    y = np.array([cls.get(lab, -1) for lab in labels.tolist()])
    use_face = bool(ck.get("use_face", base_meta.get("use_face", True)))

    def groups_of(part):
        g: dict[str, list[int]] = {}
        for i in np.where((split == part) & (y >= 0))[0]:
            g.setdefault(str(signer[i]) or "?", []).append(int(i))
        return {k: np.array(v) for k, v in g.items() if len(v) >= 3}

    other = None
    if (ROOT / "data/datasets" / f"{OTHER[dataset]}.npz").exists():
        op, od = frames_file(OTHER[dataset])
        other = (op, od["offsets"], np.where(od["split"] == "train")[0], od["aspect"])
    general = SentenceDataset((src_path, d["offsets"]), other, groups_of("train"), y, 10**9, d["aspect"],
                              use_face, True, args.seed)
    test = SentenceDataset((src_path, d["offsets"]), other, groups_of("test"), y, args.check_sentences,
                           d["aspect"], use_face, False, 999)
    test_set = [test.sample(k) for k in range(args.check_sentences)]
    data_frames = np.load(src_path, mmap_mode="r")
    pool = np.where((split == "train") & (y >= 0))[0]

    def dataset_clip(rng):
        i = int(rng.choice(pool))
        return (np.asarray(data_frames[d["offsets"][i]:d["offsets"][i + 1]], dtype=np.float32),
                float(d["aspect"][i]), int(y[i]) + 1)

    signs = [it for it in train_items if it["kind"] == "sign"]
    sentences = [it for it in train_items if it["kind"] == "sentence"]

    def personal_sentence(rng, its=None):
        """A take of the person's own sentence, or their signs flowing among dataset signs."""
        if sentences and (not signs or rng.random() < 0.5):
            it = sentences[int(rng.integers(len(sentences)))]
            fr = augment_frames(it["frames"], it["aspect"], rng, timing=True, strength=0.5)
            return fr, it["aspect"], [k + 1 for k in it["ids"]]
        clips, aspects, words = [], [], []
        n = int(rng.integers(1, 5))
        mine = set(rng.choice(n, size=int(rng.integers(1, min(n, 2) + 1)), replace=False).tolist())
        for j in range(n):
            if j in mine:
                it = signs[int(rng.integers(len(signs)))]
                clips.append(it["frames"])
                aspects.append(it["aspect"])
                words.append(it["ids"][0] + 1)
            else:
                fr, a, w = dataset_clip(rng)
                clips.append(fr)
                aspects.append(a)
                words.append(w)
        # the person's camera is the reference body, so their clips keep their place
        order = sorted(range(n), key=lambda j: j not in mine)
        first = order[0]
        clips = [clips[first]] + [c for j, c in enumerate(clips) if j != first]
        aspects = [aspects[first]] + [x for j, x in enumerate(aspects) if j != first]
        words = [words[first]] + [w for j, w in enumerate(words) if j != first]
        fr = make_sentence(clips, aspects, rng)
        return augment_frames(fr, aspects[0], rng, timing=False, strength=0.5), aspects[0], words

    def to_item(fr, a, words):
        if len(fr) > MAX_FRAMES:
            fr = fr[np.round(np.linspace(0, len(fr) - 1, MAX_FRAMES)).astype(int)]
        feats = clip_features(fr, a, use_face=use_face, length=None) if len(fr) >= 8 else None
        if feats is None or len(words) > len(feats) // 2 - 1:
            return None
        return torch.from_numpy(feats), torch.tensor(words, dtype=torch.long)

    # --- model: the base, with room for the new words -----------------------
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(feature_dim(), len(names), ck["dim"], ck["layers"])
    own = model.state_dict()
    state = dict(ck["state_dict"])
    for k in ("head.2.weight", "head.2.bias"):
        old = state[k]
        new = own[k].clone()
        new[:old.shape[0]] = old
        if old.shape[0] < new.shape[0]:
            if k.endswith("weight"):
                new[old.shape[0]:] = old[1:].mean(0, keepdim=True)  # like an average word
            else:
                new[old.shape[0]:] = old[1:].mean() - 2.0  # start unsure
        state[k] = new
    model.load_state_dict(state)
    model.to(dev)
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    def run(fr_list):
        model.eval()
        outs = []
        with torch.no_grad():
            for fr, a in fr_list:
                it = to_item(fr, a, [])
                if it is None:
                    outs.append([])
                    continue
                logp = model(it[0][None].to(dev)).cpu().numpy()[0]
                outs.append(greedy_words(logp))
        return outs

    def general_wer():
        hyps = run([(fr, a) for fr, a, _ in test_set])
        edits = sum(edit_distance(h, [w - 1 for w in ref]) for h, (_, _, ref) in zip(hyps, test_set))
        return edits / max(1, sum(max(1, len(r)) for _, _, r in test_set))

    check_rng = np.random.default_rng(123)
    check_set = []
    for it in check_items:
        if it["kind"] == "sentence":
            check_set.append((it["frames"], it["aspect"], [k + 1 for k in it["ids"]]))
        else:  # the held-back take, flowing among signs of people never seen
            fr0, a0, _ = test.sample(int(check_rng.integers(10**6)))
            fr = make_sentence([it["frames"]], [it["aspect"]], check_rng)
            check_set.append((np.concatenate([fr, fr0]) if len(fr0) else fr, it["aspect"],
                              [it["ids"][0] + 1]))

    def personal_caught():
        if not check_set:
            return None
        hyps = run([(fr, a) for fr, a, _ in check_set])
        hit = tot = 0
        for h, (_, _, ref) in zip(hyps, check_set):
            want = [w - 1 for w in ref]
            tot += len(want)
            hit += sum(1 for w in want if w in h)
        return hit / max(1, tot)

    before_general, before_mine = general_wer(), personal_caught()
    print(f"before: word error on signers never seen {before_general:.3f}; "
          f"your held-back takes caught {before_mine if before_mine is None else round(before_mine, 3)}", flush=True)

    # --- fine-tune ----------------------------------------------------------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    k = 0
    for step in range(args.steps):
        model.train()
        batch = []
        while len(batch) < args.batch:
            k += 1
            if rng.random() < 0.5:
                it = to_item(*personal_sentence(rng))
            else:
                it = to_item(*general.sample(k))
            if it is not None:
                batch.append(it)
        X, L, Y, YL = collate(batch)
        X, L, Y, YL = X.to(dev), L.to(dev), Y.to(dev), YL.to(dev)
        logp = model(X, L)
        out_len = torch.div(L, 2, rounding_mode="floor").clamp(max=logp.shape[1])
        loss = ctc(logp.transpose(0, 1), Y, out_len, YL)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}/{args.steps}  loss {float(loss):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    after_general, after_mine = general_wer(), personal_caught()
    print(f"after:  word error on signers never seen {after_general:.3f}; "
          f"your held-back takes caught {after_mine if after_mine is None else round(after_mine, 3)}")
    report = {
        "takes": len(items), "sentences": sum(it["kind"] == "sentence" for it in items),
        "new_words": new_words, "steps": args.steps,
        "general_word_error_before": round(before_general, 4), "general_word_error_after": round(after_general, 4),
        "held_back_takes_caught_before": None if before_mine is None else round(before_mine, 4),
        "held_back_takes_caught_after": None if after_mine is None else round(after_mine, 4),
        "adapted_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    if after_general - before_general > args.max_general_loss:
        print(f"NOT saved: general accuracy dropped too much ({before_general:.3f} -> {after_general:.3f}).")
        print(json.dumps(report))
        return 2
    if args.no_save:
        print(json.dumps(report))
        return 0

    # --- save (the base checkpoint stays as it is) --------------------------
    backup = ROOT / "data/old_models" / (time.strftime("%Y-%m-%d_%H%M") + "-before-personal")
    backup.mkdir(parents=True, exist_ok=True)
    for suffix in (".onnx", ".json"):
        shutil.copy2(model_path.with_suffix(suffix), backup / model_path.with_suffix(suffix).name)
    model = model.cpu().eval()
    tmp = model_path.with_name(model_path.stem + ".adapting.onnx")
    torch.onnx.export(model, (torch.zeros(1, 120, feature_dim()),), str(tmp), input_names=["x"],
                      output_names=["logp"], dynamic_axes={"x": {0: "n", 1: "t"}, "logp": {0: "n", 1: "t2"}},
                      opset_version=17, dynamo=False)
    meta = dict(base_meta)
    meta["labels"] = names
    meta["personal"] = report
    tmp.replace(model_path)
    model_path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "labels": names, "dim": ck["dim"], "layers": ck["layers"]},
               ROOT / "data/checkpoints" / f"{lang}_continuous_personal.pt")
    print(f"saved {model_path} (previous one in {backup})")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
