"""Shared test configuration.

Tests marked ``models`` need the trained models in ``models/`` (see models/README.md).
They are skipped, with the reason shown, when those files are not present.
"""

from __future__ import annotations

from pathlib import Path

import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REQUIRED_MODELS = ("handshape.npz", "asl_signs.onnx", "isl_signs.onnx")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "models: needs the trained models in models/ (see models/README.md)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = [name for name in REQUIRED_MODELS if not (MODELS_DIR / name).exists()]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"needs the trained models ({', '.join(missing)} missing); see models/README.md")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)
