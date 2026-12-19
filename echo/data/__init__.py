"""echo.data — Data loading, augmentation, and dataset utilities.

Imports are lazy: the server only needs the community store and collector, and
must start without the training stack (PyTorch, scikit-learn) installed.
"""

from __future__ import annotations

_IMPORTS = {
    "ComposeAugmentation": "echo.data.augmentation",
    "NoiseAugmentation": "echo.data.augmentation",
    "SpatialAugmentation": "echo.data.augmentation",
    "TemporalAugmentation": "echo.data.augmentation",
    "DataCollector": "echo.data.collector",
    "SignLanguageDataset": "echo.data.dataset",
    "get_data_loaders": "echo.data.dataset",
    "download_include": "echo.data.downloader",
    "download_wlasl": "echo.data.downloader",
    "generate_synthetic_data": "echo.data.downloader",
}

__all__ = list(_IMPORTS)


def __getattr__(name: str):
    """Import a public symbol on first access."""
    if name not in _IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(_IMPORTS[name]), name)
