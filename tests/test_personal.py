"""A person's own recorded signs (echo.pipeline.personal)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from echo.pipeline.personal import PersonalSigns, cut_signs
from echo.pipeline.realtime import RealtimePipeline
from echo.pipeline.sequence import SequenceModel
from tests.test_pipeline import _camera_clock

FIXTURE = Path(__file__).with_name("fixtures") / "isl_clips.npz"


def _record(custom: Path, label: str, frames: np.ndarray, n: int, aspect: float) -> None:
    custom.mkdir(parents=True, exist_ok=True)
    empty = np.zeros((10, 189), dtype=np.float32)
    for k in range(n):
        take = np.concatenate([empty, frames, empty]).astype(np.float32)
        name = f"{label}_{k}"
        np.save(custom / f"{name}.npy", take)
        (custom / f"{name}.json").write_text(
            json.dumps(
                {
                    "label": label,
                    "language": "isl",
                    "npy_file": f"{name}.npy",
                    "video_aspect": aspect,
                }
            ),
            encoding="utf-8",
        )


def _model():
    model = SequenceModel.load("models", "isl")
    if model is None or not model.has_embedding or not FIXTURE.exists():
        pytest.skip("ISL model with embeddings not available")
    return model


def test_recording_is_cut_into_signs():
    clips = np.load(FIXTURE)
    name = [n for n in clips.files if n != "aspect"][0]
    frames = clips[name].astype(np.float32)
    empty = np.zeros((10, 189), dtype=np.float32)
    take = np.concatenate([empty, frames, empty, frames, empty])
    assert 1 <= len(cut_signs(take, float(clips["aspect"]))) <= 4


def test_taught_word_is_recognised_and_others_are_not(tmp_path, monkeypatch):
    """Teach a brand-new word from two takes; Echo then says it — and only for that sign."""
    _model()
    clips = np.load(FIXTURE)
    names = [n for n in clips.files if n != "aspect"]
    aspect = float(clips["aspect"])
    taught, other = names[0], names[1]
    _record(tmp_path / "custom", "my_sign", clips[taught], 2, aspect)

    _camera_clock(monkeypatch)
    pipeline = RealtimePipeline(
        model_path=None, config={"paths": {"custom_data_dir": str(tmp_path / "custom")}}, translate=False
    )
    try:
        assert pipeline._personal.counts.get("isl", {}).get("my_sign", 0) >= 2
        s = pipeline.create_session(language="isl")
        s.update_settings(video_aspect=aspect)
        empty = np.zeros(189, dtype=np.float32)

        def sign(frames):
            said = []
            for f in list(frames.astype(np.float32)) + [empty] * 20:
                r = s.process_landmarks(f)
                if r["commit"]:
                    said.append(r["prediction"])
            return said

        assert sign(clips[taught]) == ["my_sign"]
        assert "my_sign" not in sign(clips[other])
        s.close()
    finally:
        pipeline.cleanup()


def test_no_recordings_means_no_personal_matches(tmp_path):
    model = _model()
    ps = PersonalSigns(tmp_path / "nothing")
    assert ps.load({"isl": model}) == 0
    assert ps.match("isl", np.ones(8, dtype=np.float32)) is None
