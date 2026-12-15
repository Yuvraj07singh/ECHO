"""
echo.core — Core processing components
========================================

Landmark extraction, preprocessing, sequence buffering, and camera I/O.

Imports are lazy so that ``import echo.core`` succeeds even when
heavy dependencies (OpenCV, MediaPipe) are not yet installed.
"""

from __future__ import annotations


def __getattr__(name: str):
    """Lazy-import public symbols on first access."""
    _imports = {
        "LandmarkExtractor": "echo.core.landmark_extractor",
        "Preprocessor": "echo.core.preprocessor",
        "SequenceBuffer": "echo.core.sequence_buffer",
        "CameraHandler": "echo.core.camera",
    }
    if name in _imports:
        import importlib

        module = importlib.import_module(_imports[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LandmarkExtractor",
    "Preprocessor",
    "SequenceBuffer",
    "CameraHandler",
]
