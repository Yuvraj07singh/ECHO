"""Context for CTC readers: an n-gram language model and a prefix beam search.

A CTC reader on its own picks the likeliest symbol at every moment
("greedy"), with no idea which letters or signs usually go together.  Here
the reader's evidence is combined with a language model, the way a person
reading messy handwriting uses what words are likely: "www.goo?le.com" is
almost certainly a g.

The language model is a Witten-Bell interpolated n-gram over tokens
(characters for fingerspelling), small enough to store as JSON next to the
ONNX model.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

BOS = "<s>"
EOS = "</s>"


class NGramLM:
    """Witten-Bell interpolated n-gram model over string tokens."""

    def __init__(self, order: int, vocab: Sequence[str], counts: dict[str, dict[str, int]]) -> None:
        self.order = order
        self.vocab = list(vocab)
        self.V = len(self.vocab) + 1  # + EOS
        self.counts = counts  # context (tokens joined by \x1f) -> {next token: count}
        self._tot = {c: sum(n.values()) for c, n in counts.items()}
        self._types = {c: len(n) for c, n in counts.items()}
        self._cache: dict[tuple[tuple[str, ...], str], float] = {}

    @classmethod
    def train(cls, sequences: Iterable[Sequence[str]], order: int, vocab: Sequence[str]) -> NGramLM:
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for seq in sequences:
            toks = [BOS] * (order - 1) + list(seq) + [EOS]
            for i in range(order - 1, len(toks)):
                for k in range(order):  # contexts of length 0..order-1
                    ctx = "\x1f".join(toks[i - k : i])
                    counts[ctx][toks[i]] += 1
        return cls(order, vocab, {c: dict(n) for c, n in counts.items()})

    def pruned(self, min_total: int = 2, keep_short: int = 2) -> NGramLM:
        """Drop long contexts seen fewer than *min_total* times (most of the size, little of the value)."""
        keep = {
            c: n
            for c, n in self.counts.items()
            if (c.count("\x1f") + 1 if c else 0) <= keep_short or sum(n.values()) >= min_total
        }
        return NGramLM(self.order, self.vocab, keep)

    def logp(self, context: Sequence[str], token: str) -> float:
        """Natural-log probability of *token* after *context*."""
        ctx = tuple(context[-(self.order - 1) :]) if self.order > 1 else ()
        if len(ctx) < self.order - 1:
            ctx = (BOS,) * (self.order - 1 - len(ctx)) + ctx
        key = (ctx, token)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = 1.0 / self.V
        for k in range(0, self.order):  # shortest context first, then refine
            c = "\x1f".join(ctx[len(ctx) - k :]) if k else ""
            nxt = self.counts.get(c)
            if not nxt:
                continue
            tot, types = self._tot[c], self._types[c]
            lam = tot / (tot + types)
            p = lam * nxt.get(token, 0) / tot + (1 - lam) * p
        lp = math.log(max(p, 1e-12))
        if len(self._cache) < 500_000:
            self._cache[key] = lp
        return lp

    def to_json(self, path: str | Path, **extra) -> None:
        Path(path).write_text(
            json.dumps(
                {"order": self.order, "vocab": self.vocab, "counts": self.counts, **extra}, separators=(",", ":")
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path: str | Path) -> NGramLM:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(int(d["order"]), d["vocab"], d["counts"])


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_decode(
    logp: np.ndarray,
    symbols: Sequence[str],
    lm: NGramLM | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
    beam: int = 12,
    prune: float = -7.0,
    with_spans: bool = False,
):
    """CTC prefix beam search with shallow LM fusion.

    *logp* is (T, 1 + len(symbols)) log-probabilities, index 0 = blank.
    Returns the best label sequence (indices into *symbols*) and its acoustic
    log-probability per step.  ``alpha`` weighs the language model, ``beta``
    rewards each emitted symbol (balances the LM's preference for short text).
    With ``with_spans``, also returns each symbol's (first, last) time step,
    for readers that need to know *when* a sign happened.
    """
    T = logp.shape[0]
    # prefix -> (log p ending in blank, log p ending in non-blank), plus LM score of the prefix
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, -math.inf]}
    lm_score: dict[tuple[int, ...], float] = {(): 0.0}
    spans: dict[tuple[int, ...], tuple[tuple[int, int], ...]] = {(): ()}

    def lm_step(prefix: tuple[int, ...], k: int) -> float:
        if lm is None:
            return 0.0
        return alpha * lm.logp([symbols[i] for i in prefix], symbols[k]) + beta

    for t in range(T):
        row = logp[t]
        cand = [k for k in np.nonzero(row[1:] > prune)[0] + 1]
        nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            # stay: blank
            e = nxt[prefix]
            e[0] = _lse(e[0], total + float(row[0]))
            last = prefix[-1] + 1 if prefix else None
            for k in cand:
                lk = float(row[k])
                if k == last:
                    # repeat without blank collapses into the same prefix
                    e = nxt[prefix]
                    e[1] = _lse(e[1], pnb + lk)
                    if with_spans and spans[prefix]:
                        spans[prefix] = spans[prefix][:-1] + ((spans[prefix][-1][0], t),)
                    # a blank in between makes it a new, doubled symbol
                    new = prefix + (k - 1,)
                    if new not in lm_score:
                        lm_score[new] = lm_score[prefix] + lm_step(prefix, k - 1)
                        spans[new] = spans[prefix] + ((t, t),)
                    e2 = nxt[new]
                    e2[1] = _lse(e2[1], pb + lk)
                else:
                    new = prefix + (k - 1,)
                    if new not in lm_score:
                        lm_score[new] = lm_score[prefix] + lm_step(prefix, k - 1)
                        spans[new] = spans[prefix] + ((t, t),)
                    e2 = nxt[new]
                    e2[1] = _lse(e2[1], total + lk)
        ranked = sorted(nxt.items(), key=lambda kv: _lse(*kv[1]) + lm_score[kv[0]], reverse=True)
        beams = dict(ranked[:beam])

    def final(item):
        prefix, (pb, pnb) = item
        s = _lse(pb, pnb) + lm_score[prefix]
        if lm is not None:
            s += alpha * lm.logp([symbols[i] for i in prefix], EOS)
        return s

    best_prefix, (pb, pnb) = max(beams.items(), key=final)
    if with_spans:
        return list(best_prefix), _lse(pb, pnb) / max(1, T), list(spans[best_prefix])
    return list(best_prefix), _lse(pb, pnb) / max(1, T)
