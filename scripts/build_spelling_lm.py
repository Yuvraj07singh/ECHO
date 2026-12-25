#!/usr/bin/env python
"""Build the fingerspelling reader's language model (``models/asl_spelling_lm.json``).

The spelling reader sees hands; this adds what text is likely, the way a
person reading messy handwriting uses words they know.  A character n-gram
model learns from:

* the training phrases of Google's ASL Fingerspelling set (addresses, phone
  numbers, web addresses, names), minus any phrase that is also in the test
  set, so the test stays honest;
* every English word Echo knows as a sign (ASL and ISL vocabularies), so
  ordinary words and names get help too.

The LM weight is tuned on half of the unseen test signers and the result is
reported on the other half.

    python scripts/build_spelling_lm.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo.pipeline.ctc_lm import NGramLM, beam_decode  # noqa: E402
from echo.pipeline.sequence import clip_features  # noqa: E402
from echo.pipeline.spelling import SpellingModel  # noqa: E402

ORDER = 6
BEAM = 12
MIN_COUNT = 3


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def vocabulary_words(models: Path) -> list[str]:
    words: set[str] = set()
    for name in ("asl_signs", "isl_signs", "isl_dictionary", "asl_continuous", "isl_continuous"):
        p = models / f"{name}.json"
        if p.exists():
            for w in json.loads(p.read_text(encoding="utf-8")).get("labels", []):
                w = str(w).replace("_", " ").strip().lower()
                if w and not w.startswith("<"):
                    words.add(w)
    return sorted(words)


def main() -> int:
    models = ROOT / "models"
    model = SpellingModel(models / "asl_spelling.onnx")
    chars = model.chars
    cset = set(chars)
    src = ROOT / "data" / "datasets" / "asl-fingerspelling.npz"
    d = np.load(src)
    offsets, phrases, split, signer, aspect = d["offsets"], d["labels"], d["split"], d["signer"], d["aspect"]
    frames = np.load(src.with_suffix(".frames.npy"), mmap_mode="r")

    te = np.where(split == "test")[0]
    test_phrases = {str(phrases[i]) for i in te}
    train_text = [str(p) for p, s in zip(phrases, split) if s == "train" and str(p) not in test_phrases]
    vocab = vocabulary_words(models)
    # Long letter patterns seen fewer than 3 times are dropped: a third of the size, same accuracy.
    lm = NGramLM.train(([c for c in p if c in cset] for p in train_text + vocab), ORDER, chars).pruned(MIN_COUNT)
    print(f"LM: order {ORDER}, {len(train_text):,} training phrases + {len(vocab):,} sign words")

    logits, refs, sig = [], [], []
    for i in te:
        fr = np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float32)
        if len(fr) > model.max_frames:
            fr = fr[np.linspace(0, len(fr) - 1, model.max_frames).round().astype(int)]
        feats = clip_features(fr, float(aspect[i]), use_face=model.use_face, length=None)
        if feats is None or len(feats) < 8:
            continue
        logits.append(model.session.run(None, {model.input_name: feats[None]})[0][0])
        refs.append("".join(c for c in str(phrases[i]) if c in cset))
        sig.append(str(signer[i]))

    signers = sorted(set(sig))
    dev_signers = set(np.random.default_rng(0).permutation(signers)[: len(signers) // 2])
    dev = [k for k in range(len(refs)) if sig[k] in dev_signers]
    test = [k for k in range(len(refs)) if sig[k] not in dev_signers]

    def greedy(lp: np.ndarray) -> str:
        out, last = [], 0
        for k in lp.argmax(1):
            if k != last and k != 0:
                out.append(chars[k - 1])
            last = k
        return "".join(out)

    def score(idx, decode) -> tuple[float, float]:
        e = n = exact = 0
        for k in idx:
            h = decode(logits[k])
            e += edit_distance(h, refs[k])
            n += len(refs[k])
            exact += h == refs[k]
        return 1 - e / max(1, n), exact / max(1, len(idx))

    def with_lm(a: float, b: float):
        def decode(lp: np.ndarray) -> str:
            g = greedy(lp)
            if len(g) < 2:  # as in SpellingModel.read: context never invents a spelling
                return g
            return "".join(chars[k] for k in beam_decode(lp, chars, lm, a, b, BEAM)[0])

        return decode

    best = None
    for a, b in itertools.product([0.2, 0.3, 0.4, 0.5], [1.0, 1.5, 2.0, 2.5]):
        acc = score(dev, with_lm(a, b))
        if best is None or acc[0] > best[0][0]:
            best = (acc, a, b)
    _, alpha, beta = best
    g_acc, g_exact = score(test, greedy)
    l_acc, l_exact = score(test, with_lm(alpha, beta))
    print(f"tuned on {len(dev)} phrases: alpha {alpha}, beta {beta}")
    print(
        f"test ({len(test)} phrases, {len(signers) - len(dev_signers)} unseen signers): "
        f"letters {g_acc:.4f} -> {l_acc:.4f}, whole phrases {g_exact:.3f} -> {l_exact:.3f}"
    )

    out = models / "asl_spelling_lm.json"
    lm.to_json(
        out,
        alpha=alpha,
        beta=beta,
        beam=BEAM,
        sources="Google ASL Fingerspelling training phrases (CC BY 4.0) and Echo's sign vocabularies",
        test_char_accuracy_greedy=round(g_acc, 4),
        test_char_accuracy=round(l_acc, 4),
        test_exact_phrases_greedy=round(g_exact, 4),
        test_exact_phrases=round(l_exact, 4),
        test_phrases=len(test),
        test_is_unseen_signers=True,
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
