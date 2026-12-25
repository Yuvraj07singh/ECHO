"""Community recordings -> training set (scripts/build_community_dataset.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "isl_clips.npz"


def _save(src: Path, name: str, label: str, frames: np.ndarray, **meta) -> None:
    empty = np.zeros((10, 189), dtype=np.float32)
    np.save(src / f"{name}.npy", np.concatenate([empty, frames, empty]).astype(np.float32))
    (src / f"{name}.json").write_text(
        json.dumps(
            {
                "label": label,
                "language": "isl",
                "npy_file": f"{name}.npy",
                "video_aspect": 0.75,
                **meta,
            }
        ),
        encoding="utf-8",
    )


def test_only_shared_good_known_signs_are_used(tmp_path):
    if not FIXTURE.exists() or not (ROOT / "models" / "isl_signs.json").exists():
        pytest.skip("ISL model or fixture not available")
    clips = np.load(FIXTURE)
    loud = clips["loud"].astype(np.float32)
    src = tmp_path / "custom"
    src.mkdir()
    _save(src, "a", "Loud", loud, shared=True, contributor="asha")  # used (label matched loosely)
    _save(src, "b", "loud", loud, shared=True, contributor="ravi")  # used
    _save(src, "c", "loud", loud, shared=False)  # private: skipped
    _save(src, "d", "my_name_sign", loud, shared=True)  # unknown sign: skipped
    _save(src, "e", "loud", loud, shared=True, quality={"ok": False, "score": 20})  # failed check
    _save(src, "f", "loud", np.zeros_like(loud), shared=True)  # no hands: skipped

    out = tmp_path / "community.npz"
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_community_dataset.py"),
            "--language",
            "isl",
            "--source",
            str(src),
            "--models",
            str(ROOT / "models"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    d = np.load(out)
    assert d["labels"].tolist() == ["loud", "loud"]
    assert sorted(d["signer"].tolist()) == ["asha", "ravi"]
    assert d["offsets"][-1] == len(d["frames"]) and d["frames"].shape[1] == 189
    assert set(d["split"].tolist()) <= {"train", "test"}
    assert "not shared" in r.stdout and "failed quality check" in r.stdout
