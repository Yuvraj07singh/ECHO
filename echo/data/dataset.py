"""PyTorch Dataset and DataLoader utilities for sign language landmark sequences."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class SignLanguageDataset(Dataset):
    """Dataset of preprocessed landmark sequences stored as ``.npy`` files.

    Expected directory layout (one of two conventions)::

        data_dir/
        ├── sequences.npy   # (N, seq_len, features)
        ├── labels.npy      # (N,)
        └── label_map.json  # {class_name: int_index, …}

    **or** per-class folders::

        data_dir/
        ├── hello/
        │   ├── 0001.npy    # (seq_len, features)
        │   └── …
        ├── thanks/
        │   └── …
        └── label_map.json

    Parameters
    ----------
    data_dir : str or Path
        Root directory containing the data.
    language : str
        ``"asl"`` or ``"isl"`` — used to locate a language-specific sub-folder
        (``data_dir/asl/`` or ``data_dir/isl/``) when it exists; otherwise
        ``data_dir`` itself is used.
    seq_len : int
        Expected sequence length (default 30).
    feature_dim : int
        Expected per-frame feature dimension (default 189).
    transform : callable or None
        Optional augmentation / transform applied to each sequence tensor.
    """

    def __init__(
        self,
        data_dir: str | Path,
        language: str = "asl",
        seq_len: int = 30,
        feature_dim: int = 189,
        transform=None,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.language = language.lower()
        self.transform = transform

        root = Path(data_dir)
        lang_root = root / self.language
        self.root = lang_root if lang_root.is_dir() else root

        self.sequences: np.ndarray  # (N, seq_len, features)
        self.labels: np.ndarray  # (N,)
        self.label_map: dict[str, int] = {}

        self._load_data()

    # ------------------------------------------------------------------ #
    #  Loaders
    # ------------------------------------------------------------------ #
    def _load_data(self) -> None:
        seq_path = self.root / "sequences.npy"
        if seq_path.exists():
            self._load_flat()
        else:
            self._load_per_class()

    def _load_flat(self) -> None:
        self.sequences = np.load(self.root / "sequences.npy").astype(np.float32)
        self.labels = np.load(self.root / "labels.npy").astype(np.int64)

        label_map_path = self.root / "label_map.json"
        if label_map_path.exists():
            with open(label_map_path) as f:
                self.label_map = json.load(f)

        logger.info(
            "Loaded flat dataset: %d samples, %d classes (%s)",
            len(self.sequences),
            len(set(self.labels.tolist())),
            self.language.upper(),
        )

    def _load_per_class(self) -> None:
        sequences_list: list[np.ndarray] = []
        labels_list: list[int] = []

        class_dirs = sorted(
            [d for d in self.root.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )
        if not class_dirs:
            raise FileNotFoundError(
                f"No data found in {self.root}. Expected sequences.npy or class folders."
            )

        for idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            self.label_map[class_name] = idx
            npy_files = sorted(class_dir.glob("*.npy"))
            for npy_file in npy_files:
                seq = np.load(npy_file).astype(np.float32)
                # Pad / truncate to fixed seq_len
                if seq.shape[0] < self.seq_len:
                    pad = np.zeros(
                        (self.seq_len - seq.shape[0], seq.shape[1]), dtype=np.float32
                    )
                    seq = np.concatenate([seq, pad], axis=0)
                elif seq.shape[0] > self.seq_len:
                    seq = seq[: self.seq_len]
                sequences_list.append(seq)
                labels_list.append(idx)

        self.sequences = np.stack(sequences_list)
        self.labels = np.array(labels_list, dtype=np.int64)

        # Save label_map
        label_map_path = self.root / "label_map.json"
        if not label_map_path.exists():
            with open(label_map_path, "w") as f:
                json.dump(self.label_map, f, indent=2)

        logger.info(
            "Loaded per-class dataset: %d samples, %d classes (%s)",
            len(self.sequences),
            len(self.label_map),
            self.language.upper(),
        )

    # ------------------------------------------------------------------ #
    #  Dataset interface
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        seq = torch.from_numpy(self.sequences[idx])  # (seq_len, features)
        label = int(self.labels[idx])

        if self.transform is not None:
            seq = self.transform(seq)

        return seq, label

    @property
    def num_classes(self) -> int:
        return len(set(self.labels.tolist()))

    @property
    def inverse_label_map(self) -> dict[int, str]:
        """Return index → class name mapping."""
        return {v: k for k, v in self.label_map.items()}


# ---------------------------------------------------------------------- #
#  DataLoader factory
# ---------------------------------------------------------------------- #
def get_data_loaders(
    data_dir: str | Path,
    batch_size: int = 32,
    val_split: float = 0.15,
    test_split: float = 0.10,
    language: str = "asl",
    seq_len: int = 30,
    feature_dim: int = 189,
    num_workers: int = 0,
    transform=None,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create stratified train / val / test DataLoaders.

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    dataset = SignLanguageDataset(
        data_dir=data_dir,
        language=language,
        seq_len=seq_len,
        feature_dim=feature_dim,
        transform=transform,
    )

    n = len(dataset)
    indices = list(range(n))
    labels = dataset.labels

    # First split: train+val vs test
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_split,
        stratify=labels,
        random_state=seed,
    )

    # Second split: train vs val (relative to remaining)
    relative_val = val_split / (1 - test_split)
    train_val_labels = labels[train_val_idx]
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        stratify=train_val_labels,
        random_state=seed,
    )

    logger.info(
        "Split: train=%d, val=%d, test=%d (total=%d)",
        len(train_idx),
        len(val_idx),
        len(test_idx),
        n,
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    train_loader = DataLoader(
        Subset(dataset, train_idx), shuffle=True, drop_last=True, **loader_kwargs
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx), shuffle=False, **loader_kwargs
    )
    test_loader = DataLoader(
        Subset(dataset, test_idx), shuffle=False, **loader_kwargs
    )

    return train_loader, val_loader, test_loader
