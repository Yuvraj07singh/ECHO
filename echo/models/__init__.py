"""echo.models — Neural network architectures (LSTM + Attention).

Imports are lazy so the server can start without PyTorch installed.
"""

from __future__ import annotations

_IMPORTS = {
    "EchoLSTM": "echo.models.lstm_classifier",
    "Trainer": "echo.models.trainer",
    "export_to_onnx": "echo.models.exporter",
    "verify_onnx": "echo.models.exporter",
    "OnnxInferenceEngine": "echo.models.exporter",
}

__all__ = list(_IMPORTS)


def __getattr__(name: str):
    """Import a public symbol on first access."""
    if name not in _IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(_IMPORTS[name]), name)
