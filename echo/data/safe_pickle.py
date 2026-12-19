"""Load pickles that may only contain plain data and NumPy arrays.

Third-party datasets (e.g. AI4Bharat's INCLUDE poses) ship as ``.pkl``.
A normal ``pickle.load`` can run arbitrary code, so this unpickler only
allows the handful of classes needed to rebuild NumPy arrays.
"""

from __future__ import annotations

import io
import pickle
from typing import Any

import numpy as np

def _reconstruct():
    try:
        from numpy._core.multiarray import _reconstruct as r  # NumPy 2
    except ImportError:  # pragma: no cover - NumPy 1
        from numpy.core.multiarray import _reconstruct as r
    return r


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
        }:
            return _reconstruct()
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module == "builtins" and name in {"dict", "list", "tuple", "set", "frozenset"}:
            return {"dict": dict, "list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[name]
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def load_numpy_pickle(data: bytes) -> Any:
    """Unpickle *data*, allowing only NumPy arrays and builtin containers."""
    return _NumpyOnlyUnpickler(io.BytesIO(data)).load()
