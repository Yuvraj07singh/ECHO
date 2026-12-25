"""Context for CTC readers (echo.pipeline.ctc_lm)."""

from __future__ import annotations

import math

import numpy as np

from echo.pipeline.ctc_lm import NGramLM, beam_decode

SYMBOLS = list("abglo")


def _frames(spec):
    """spec: one {symbol: prob} per frame ('-' = blank) -> (T, 1 + len(SYMBOLS)) log-probs."""
    out = np.full((len(spec), 1 + len(SYMBOLS)), 1e-4)
    for t, probs in enumerate(spec):
        for sym, p in probs.items():
            out[t, 0 if sym == "-" else 1 + SYMBOLS.index(sym)] = p
    out /= out.sum(1, keepdims=True)
    return np.log(out)


def _text(ids):
    return "".join(SYMBOLS[i] for i in ids)


def test_without_context_it_reads_like_greedy_and_keeps_double_letters():
    lp = _frames([{"g": 0.9}, {"o": 0.9}, {"-": 0.9}, {"o": 0.9}, {"-": 0.9}, {"l": 0.9}])
    ids, _ = beam_decode(lp, SYMBOLS, lm=None)
    assert _text(ids) == "gool"


def test_context_settles_a_letter_the_hand_left_unclear():
    lm = NGramLM.train(["google", "goal", "log", "bag"] * 20, order=4, vocab=SYMBOLS)
    # g o o (g or a? the hand is 55/45 for "a") l e  -> only "google"-like text makes sense
    spec = [
        {"g": 0.9},
        {"-": 0.9},
        {"o": 0.9},
        {"-": 0.9},
        {"o": 0.9},
        {"-": 0.9},
        {"a": 0.5, "g": 0.4},
        {"-": 0.9},
        {"l": 0.9},
    ]
    lp = _frames(spec)
    assert _text(beam_decode(lp, SYMBOLS, lm=None)[0]) == "gooal"
    assert _text(beam_decode(lp, SYMBOLS, lm=lm, alpha=1.0, beta=0.5)[0]) == "googl"


def test_language_model_probabilities_are_normalised():
    lm = NGramLM.train(["abba", "baba", "gogo"], order=3, vocab=SYMBOLS)
    for ctx in ([], ["a"], ["a", "b"], ["o", "o"]):
        total = sum(math.exp(lm.logp(ctx, s)) for s in SYMBOLS + ["</s>"])
        assert abs(total - 1.0) < 1e-6
    small = NGramLM.train(["abba"] * 3 + ["gol"], order=3, vocab=SYMBOLS).pruned(min_total=2, keep_short=1)
    assert len(small.counts) < len(NGramLM.train(["abba"] * 3 + ["gol"], order=3, vocab=SYMBOLS).counts)
