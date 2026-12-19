"""
echo.data.downloader — Dataset metadata downloader & synthetic data generator
==============================================================================

Provides helpers to fetch public sign-language dataset metadata (WLASL,
INCLUDE) and to generate structured synthetic landmark data for rapid
pipeline testing without real videos.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "download_wlasl",
    "download_include",
    "generate_synthetic_data",
]


# ======================================================================
# WLASL
# ======================================================================

# The WLASL JSON glossary hosted on the author's GitHub repo.
_WLASL_GLOSSARY_URL = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)


def download_wlasl(
    output_dir: str | Path,
    num_classes: int = 100,
) -> dict[str, Any]:
    """Download WLASL dataset metadata (JSON glossary).

    Parameters
    ----------
    output_dir : str | Path
        Directory where files are saved.
    num_classes : int
        Limit the glossary to the first *num_classes* entries
        (sorted alphabetically by gloss).  Set ``0`` for all.

    Returns
    -------
    dict
        ``{"glossary_path": str, "num_classes": int, "labels": list[str]}``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    glossary_path = output_dir / "wlasl_glossary.json"

    try:
        import urllib.request

        logger.info("Downloading WLASL glossary from %s …", _WLASL_GLOSSARY_URL)
        urllib.request.urlretrieve(_WLASL_GLOSSARY_URL, str(glossary_path))
        logger.info("Saved → %s", glossary_path)
    except Exception as exc:
        logger.warning("Download failed (%s). Creating placeholder glossary.", exc)
        # Create a small placeholder so downstream code can still run.
        _create_placeholder_wlasl(glossary_path, num_classes)

    # Parse and trim
    with open(glossary_path, "r", encoding="utf-8") as fh:
        glossary: list[dict] = json.load(fh)

    glossary.sort(key=lambda g: g.get("gloss", ""))
    if num_classes > 0:
        glossary = glossary[:num_classes]

    labels = [entry.get("gloss", f"class_{i}") for i, entry in enumerate(glossary)]

    # Save label map
    label_map_path = output_dir / "wlasl_label_map.json"
    label_map = {label: idx for idx, label in enumerate(labels)}
    with open(label_map_path, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)

    info_path = output_dir / "wlasl_info.txt"
    with open(info_path, "w", encoding="utf-8") as fh:
        fh.write("WLASL Dataset — Metadata Only\n")
        fh.write("=" * 40 + "\n\n")
        fh.write(f"Classes downloaded: {len(labels)}\n")
        fh.write(f"Glossary file:     {glossary_path.name}\n")
        fh.write(f"Label map file:    {label_map_path.name}\n\n")
        fh.write(
            "NOTE: Actual video files are very large. To download them,\n"
            "visit https://github.com/dxli94/WLASL and follow the\n"
            "instructions in the README to request access to the full\n"
            "WLASL video dataset.\n"
        )

    logger.info("WLASL metadata ready — %d classes", len(labels))
    return {
        "glossary_path": str(glossary_path),
        "num_classes": len(labels),
        "labels": labels,
    }


def _create_placeholder_wlasl(path: Path, num_classes: int) -> None:
    """Write a minimal placeholder glossary."""
    sample_glosses = [
        "book", "drink", "computer", "before", "chair", "clothes",
        "dog", "door", "eat", "family", "fine", "friend", "go",
        "happy", "hello", "help", "house", "like", "man", "more",
        "mother", "name", "need", "no", "nothing", "people", "please",
        "school", "sister", "sorry", "thank_you", "time", "want",
        "what", "who", "woman", "work", "wrong", "yes", "you",
    ]
    glossary = []
    for i in range(max(num_classes, 20)):
        gloss = sample_glosses[i] if i < len(sample_glosses) else f"sign_{i}"
        glossary.append({
            "gloss": gloss,
            "instances": [
                {"video_id": f"placeholder_{i}_0", "split": "train"},
                {"video_id": f"placeholder_{i}_1", "split": "val"},
            ],
        })
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(glossary, fh, indent=2)


# ======================================================================
# INCLUDE (Indian Sign Language)
# ======================================================================

_INCLUDE_META_URL = (
    "https://raw.githubusercontent.com/AI4Bharat/INCLUDE/master/data/include_labels.json"
)


def download_include(
    output_dir: str | Path,
) -> dict[str, Any]:
    """Download INCLUDE (ISL) dataset metadata.

    Parameters
    ----------
    output_dir : str | Path
        Directory where files are saved.

    Returns
    -------
    dict
        ``{"label_path": str, "num_classes": int, "labels": list[str]}``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_path = output_dir / "include_labels.json"

    try:
        import urllib.request

        logger.info("Downloading INCLUDE label map from %s …", _INCLUDE_META_URL)
        urllib.request.urlretrieve(_INCLUDE_META_URL, str(label_path))
        logger.info("Saved → %s", label_path)
    except Exception as exc:
        logger.warning("Download failed (%s). Creating placeholder.", exc)
        _create_placeholder_include(label_path)

    with open(label_path, "r", encoding="utf-8") as fh:
        label_data = json.load(fh)

    # Normalise — accept both list and dict formats
    if isinstance(label_data, dict):
        labels = list(label_data.keys())
    elif isinstance(label_data, list):
        labels = [
            entry if isinstance(entry, str) else entry.get("label", f"class_{i}")
            for i, entry in enumerate(label_data)
        ]
    else:
        labels = [f"isl_class_{i}" for i in range(50)]

    label_map_path = output_dir / "include_label_map.json"
    label_map = {label: idx for idx, label in enumerate(labels)}
    with open(label_map_path, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)

    info_path = output_dir / "include_info.txt"
    with open(info_path, "w", encoding="utf-8") as fh:
        fh.write("INCLUDE (ISL) Dataset — Metadata Only\n")
        fh.write("=" * 40 + "\n\n")
        fh.write(f"Classes downloaded: {len(labels)}\n")
        fh.write(f"Label file:        {label_path.name}\n")
        fh.write(f"Label map file:    {label_map_path.name}\n\n")
        fh.write(
            "NOTE: To obtain the full INCLUDE video dataset,\n"
            "visit https://github.com/AI4Bharat/INCLUDE and follow\n"
            "the instructions to download videos from their hosting.\n"
        )

    logger.info("INCLUDE metadata ready — %d classes", len(labels))
    return {
        "label_path": str(label_path),
        "num_classes": len(labels),
        "labels": labels,
    }


def _create_placeholder_include(path: Path) -> None:
    """Write a minimal placeholder INCLUDE label set."""
    labels = {f"isl_sign_{i}": i for i in range(50)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2)


# ======================================================================
# Synthetic data
# ======================================================================


def generate_synthetic_data(
    output_dir: str | Path,
    num_samples: int = 500,
    num_classes: int = 20,
    seq_len: int = 30,
    feature_dim: int = 189,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate random but structured landmark sequences for testing.

    Each class gets a unique *class centre* (a random feature vector) so
    that sequences within a class are correlated, making the synthetic
    dataset useful for verifying that the training pipeline can overfit.

    Parameters
    ----------
    output_dir : str | Path
        Directory where ``.npy`` sequence files and ``labels.json`` are
        saved.
    num_samples : int
        Total number of sequences to generate.
    num_classes : int
        Number of distinct sign classes.
    seq_len : int
        Number of frames per sequence.
    feature_dim : int
        Feature vector length (should match landmark config, default 189).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        ``{"output_dir": str, "num_samples": int, "num_classes": int,
        "labels": list[str], "sequences_path": str, "labels_path": str}``
    """
    rng = np.random.RandomState(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- class centres (prototypes) ---
    class_centres = rng.randn(num_classes, feature_dim).astype(np.float32) * 0.3
    label_names = [f"sign_{i}" for i in range(num_classes)]

    all_sequences: list[np.ndarray] = []
    all_labels: list[int] = []

    samples_per_class = num_samples // num_classes
    remainder = num_samples % num_classes

    for cls_idx in range(num_classes):
        n = samples_per_class + (1 if cls_idx < remainder else 0)
        for _ in range(n):
            # Base: class centre broadcast across time
            seq = np.tile(class_centres[cls_idx], (seq_len, 1))
            # Add smooth temporal variation (cumulative noise)
            temporal_noise = rng.randn(seq_len, feature_dim).astype(np.float32) * 0.05
            temporal_noise = np.cumsum(temporal_noise, axis=0)
            # Add random per-frame jitter
            jitter = rng.randn(seq_len, feature_dim).astype(np.float32) * 0.02
            seq = seq + temporal_noise + jitter
            all_sequences.append(seq)
            all_labels.append(cls_idx)

    # Shuffle
    order = rng.permutation(len(all_sequences))
    all_sequences = [all_sequences[i] for i in order]
    all_labels = [int(all_labels[i]) for i in order]

    # Save as single .npy arrays
    sequences_arr = np.stack(all_sequences, axis=0)  # (N, seq_len, feature_dim)
    labels_arr = np.array(all_labels, dtype=np.int64)

    seq_path = output_dir / "sequences.npy"
    lbl_path = output_dir / "labels.npy"
    np.save(str(seq_path), sequences_arr)
    np.save(str(lbl_path), labels_arr)

    # Label map
    label_map = {name: idx for idx, name in enumerate(label_names)}
    label_map_path = output_dir / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)

    logger.info(
        "Generated %d synthetic sequences (%d classes) → %s",
        len(all_sequences),
        num_classes,
        output_dir,
    )

    return {
        "output_dir": str(output_dir),
        "num_samples": len(all_sequences),
        "num_classes": num_classes,
        "labels": label_names,
        "sequences_path": str(seq_path),
        "labels_path": str(lbl_path),
    }
