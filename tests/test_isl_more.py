"""New ISL sources: words are matched by meaning, and test recordings never reach training."""

import numpy as np

import scripts.prepare_isl_more as more
from scripts.fetch_isl_more import bridge_word, word


def test_dictionary_names_map_to_words_but_not_to_other_meanings():
    assert word("Adult_(Sign_2) (1)") == "adult"
    assert word("House_Home") == "house"
    assert word("Abacus - English") == "abacus"
    assert word("Ball_(Cricket)") is None


def _clip(seed: int, n: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.zeros((n, 189), np.float32)
    f[:, :126] = 0.5
    pose = np.tile(rng.uniform(0.3, 0.7, (1, 11, 3)), (n, 1, 1))
    pose[:, 5, :2], pose[:, 6, :2] = (0.6, 0.5), (0.4, 0.5)
    pose[:, 7:] += np.cumsum(rng.normal(0, 0.02, (n, 4, 3)), axis=0)
    f[:, 126:159] = pose.reshape(n, 33)
    return f


def _save(folder, name, clips, labels, split):
    np.save(folder / f"{name}.frames.npy", np.concatenate(clips).astype(np.float16))
    np.savez(
        folder / f"{name}.npz",
        offsets=np.r_[0, np.cumsum([len(c) for c in clips])],
        labels=np.array(labels),
        split=np.array(split),
        aspect=np.ones(len(clips), np.float32),
    )


def test_a_copy_of_a_test_clip_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(more, "DATA", tmp_path)
    test_clip, other = _clip(1), _clip(2)
    copy = test_clip + np.random.default_rng(3).normal(0, 0.001, test_clip.shape) * (test_clip != 0)
    _save(tmp_path, "cislr", [test_clip], ["tea"], ["test"])
    _save(tmp_path, "isl-gov", [copy, other], ["tea", "tea"], ["train", "train"])
    _save(tmp_path, "isl-bridge", [_clip(4)], ["cat"], ["test"])
    more.signs()
    d = np.load(tmp_path / "isl-dictionaries.npz")
    assert d["labels"].tolist() == ["tea", "cat"]
    assert d["signer"].tolist() == ["isl-gov", "isl-bridge"]


def test_bridgeconn_words():
    assert bridge_word({"transcript": {"text": "Causes 1"}}) == "causes"
    assert bridge_word({"transcript": {"text": "home"}}) == "house"
    assert bridge_word({"project": "no transcript"}) is None
