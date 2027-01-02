"""ISL fingerspelling letters, sentence recordings and personal adaptation helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from echo.pipeline.letters import LETTER_FEATURE_DIM, LettersModel, hands_from_frame, mirror, two_hand_features
from echo.pipeline.sequence import load_word_prior, word_weights
from echo.pipeline.spelling import read_spelled, word_like

ROOT = Path(__file__).resolve().parents[1]


def _hand(cx, cy, s=0.05, spread=1.0):
    rng = np.random.default_rng(int(cx * 1000))
    base = rng.normal(0, 1, (21, 2)).astype(np.float32) * s * spread
    base[0] = 0
    base[[5, 9, 13, 17]] = np.array([[-1, -2], [0, -2.2], [1, -2], [2, -1.6]], np.float32) * s
    return base + np.array([cx, cy], np.float32)


def test_features_and_mirror():
    p = np.stack([_hand(0.3, 0.5), _hand(0.6, 0.5)])[None]
    pr = np.array([[True, True]])
    f = two_hand_features(p, pr)
    assert f.shape == (1, LETTER_FEATURE_DIM) and np.isfinite(f).all()
    mp, mpr = mirror(p, pr)
    # still ordered left-to-right after the flip, and flipping twice gives the original
    assert mp[0, 0, :, 0].mean() < mp[0, 1, :, 0].mean()
    back, _ = mirror(mp, mpr)
    assert np.allclose(back, p)
    one = two_hand_features(np.stack([_hand(0.4, 0.5), np.zeros((21, 2), np.float32)])[None], np.array([[True, False]]))
    assert np.all(one[0, 252:504] == 0)  # the missing hand contributes nothing


def test_hands_from_frame_orders_left_to_right():
    f = np.zeros(189, np.float32)
    f[0:63] = np.concatenate([_hand(0.7, 0.5), np.zeros((21, 1))], 1).reshape(-1)  # "left" slot, right of picture
    f[63:126] = np.concatenate([_hand(0.2, 0.5), np.zeros((21, 1))], 1).reshape(-1)
    pts, pr = hands_from_frame(f, 0.75)
    assert pr.all() and pts[0, :, 0].mean() < pts[1, :, 0].mean()


def test_spell_reads_held_letters_in_order(monkeypatch):
    path = ROOT / "models" / "isl_letters.npz"
    if not path.exists():
        pytest.skip("no ISL letters model")
    m = LettersModel(path)
    a, b, c = m.labels.index("r"), m.labels.index("a"), m.labels.index("v")
    # R held 10 frames, a moving gap, A held 3 frames (too short), V held 9, A held 8
    idx = np.array([a] * 10 + [-1] * 5 + [b] * 3 + [-1] * 4 + [c] * 9 + [-1] * 3 + [b] * 8)
    monkeypatch.setattr(m, "track", lambda frames, aspect: (idx, np.full(len(idx), 0.9, np.float32)))
    assert m.spell(np.zeros((len(idx), 189), np.float32), 0.75) == ("RVA", pytest.approx(0.9))
    monkeypatch.setattr(m, "track", lambda frames, aspect: (np.full(20, -1), np.zeros(20, np.float32)))
    assert m.spell(np.zeros((20, 189), np.float32), 0.75) is None


class _Held:
    """A held-letter reader that saw ``word`` held, filling ``share`` of the time."""

    labels = list("abcdefghijklmnopqrstuvwxyz")

    def __init__(self, word, share):
        self.probs = np.full((len(word), 26), 0.1 / 25, np.float32)
        self.probs[np.arange(len(word)), [self.labels.index(c) for c in word]] = 0.9
        self.share = share

    def held(self, frames, aspect):
        return self.probs, self.share


class _Flowing:
    lm = None

    def read(self, frames, aspect, use_lm=True, letters_only=False):
        assert letters_only and len(frames) <= 330
        return "flow", 0.8


def test_spell_mode_reads_held_letters_and_flowing_ones():
    frames = np.zeros((600, 189), np.float32)
    assert read_spelled(_Flowing(), _Held("cop", 0.7), frames, 0.75, True) == ("COP", pytest.approx(0.9))
    assert read_spelled(_Flowing(), _Held("cop", 0.7), frames, 0.75, False)[0] == "COP"
    assert read_spelled(_Flowing(), _Held("c", 0.2), frames, 0.75, True) == ("flow", 0.8)  # mostly moving
    assert read_spelled(_Flowing(), None, frames, 0.75, True) == ("flow", 0.8)
    assert read_spelled(None, _Held("", 0.0), frames, 0.75, True) is None


def test_only_word_like_spelling_is_said_unasked():
    for good in ("RAM", "priya sharma", "YUVRAJ"):
        assert word_like(good), good
    for bad in ("", "881 2", "320-30", "VKR", "N", "A BCDFGH"):
        assert not word_like(bad), bad


def test_everyday_words_weigh_more(tmp_path):
    (tmp_path / "word_prior.json").write_text('{"prior": {"hello": 5.3, "napkin": 2.5}}', encoding="utf-8")
    w = word_weights(["hello", "napkin", "never counted"], load_word_prior(tmp_path))
    assert w[0] > 1 > w[1] and w[2] == 1
    assert load_word_prior(tmp_path / "missing") == {}


@pytest.mark.parametrize("language", ["asl", "isl"])
def test_a_hand_seen_for_one_frame_is_no_letter(language):
    m = LettersModel.load(ROOT / "models", language)
    if m is None:
        pytest.skip(f"no {language} letters model")
    f = np.zeros((1, 189), np.float32)
    f[0, 63:126] = np.concatenate([_hand(0.5, 0.5), np.zeros((21, 1))], 1).reshape(-1)
    for n in (1, 2, 3):
        assert m.spell(np.repeat(f, n, 0), 0.75) is None
        assert len(m.held(np.repeat(f, n, 0), 0.75)[0]) == 0


def test_sentence_words_leave_spelled_names_out():
    sys.path.insert(0, str(ROOT / "scripts"))
    from adapt_continuous import sentence_words

    assert sentence_words("my name Y-U-V-R-A-J") == ["my", "name"]
    assert sentence_words("thank_you  very much") == ["thank", "you", "very", "much"]


def test_quality_allows_long_sentences():
    from echo.data.quality import assess

    fr = np.zeros((240, 189), np.float32)  # 8 s
    rng = np.random.default_rng(0)
    fr[:, 63:126] = 0.4 + rng.normal(0, 0.01, (240, 63))
    fr[:, 126 + 15 : 126 + 21] = 0.5  # shoulders
    codes = lambda q: {i["code"] for i in q["issues"]}  # noqa: E731
    assert "too_long" in codes(assess(fr))
    assert "too_long" not in codes(assess(fr, sentence=True))


def test_personal_signs_skip_sentences(tmp_path):
    from echo.pipeline.personal import PersonalSigns

    class Model:
        has_embedding, use_face = True, False

        def predict(self, feats):
            raise AssertionError("a sentence must not become a personal sign")

    np.save(tmp_path / "s.npy", np.full((60, 189), 0.4, np.float32))
    (tmp_path / "s.json").write_text(
        json.dumps({"label": "my name", "language": "asl", "kind": "sentence", "npy_file": "s.npy"}), encoding="utf-8"
    )
    assert PersonalSigns(tmp_path).load({"asl": Model()}) == 0


def test_adapt_endpoint_needs_admin_on_public_servers():
    from fastapi.testclient import TestClient

    from echo.api.app import create_app

    app = create_app("config.yaml", overrides={"api": {"review_required": True, "admin_token": "secret-token"}})
    with TestClient(app) as client:
        assert client.post("/api/personal/adapt", json={"language": "asl"}).status_code == 401
        assert client.get("/api/personal/adapt").status_code == 401
