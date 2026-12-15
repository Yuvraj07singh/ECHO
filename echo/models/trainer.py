"""Training pipeline for EchoLSTM sign language classifier."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)

logger = logging.getLogger(__name__)


class Trainer:
    """Full training / evaluation pipeline for :class:`EchoLSTM`.

    Parameters
    ----------
    model : nn.Module
        The model to train (typically :class:`EchoLSTM`).
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    config : dict
        Training hyper-parameters.  Expected keys (all have sensible defaults):
        ``lr``, ``epochs``, ``patience``, ``label_smoothing``, ``max_grad_norm``,
        ``checkpoint_dir``, ``log_dir``.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # Hyper-parameters
        self.lr: float = config.get("lr", 1e-3)
        self.epochs: int = config.get("epochs", 100)
        self.patience: int = config.get("patience", 15)
        self.label_smoothing: float = config.get("label_smoothing", 0.1)
        self.max_grad_norm: float = config.get("max_grad_norm", 1.0)

        # Directories
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "data/checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(config.get("log_dir", "logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Loss
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        # Optimiser
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        # Scheduler — OneCycleLR across all epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.lr,
            steps_per_epoch=len(self.train_loader),
            epochs=self.epochs,
        )

        # Mixed precision
        self.scaler = GradScaler("cuda", enabled=(self.device.type == "cuda"))

        # Training state
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }
        self.best_val_acc: float = 0.0
        self.epochs_without_improvement: int = 0
        self.current_epoch: int = 0

    # ------------------------------------------------------------------ #
    #  Training loop
    # ------------------------------------------------------------------ #
    def train(self) -> dict[str, list[float]]:
        """Execute the full training loop.

        Returns
        -------
        history : dict mapping metric name → list of per-epoch values.
        """
        logger.info(
            "Starting training for %d epochs on %s", self.epochs, self.device
        )
        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc = self._validate(epoch)

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            logger.info(
                "Epoch %d/%d — train_loss=%.4f  train_acc=%.4f  "
                "val_loss=%.4f  val_acc=%.4f",
                epoch,
                self.epochs,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )

            # --- Early stopping / checkpointing ---
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.epochs_without_improvement = 0
                self.save_checkpoint(
                    self.checkpoint_dir / "best_model.pt", is_best=True
                )
                logger.info("  ↑ New best val_acc=%.4f — checkpoint saved.", val_acc)
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    logger.info(
                        "Early stopping triggered after %d epochs without improvement.",
                        self.patience,
                    )
                    break

        elapsed = time.time() - start_time
        logger.info(
            "Training complete in %.1fs.  Best val_acc=%.4f", elapsed, self.best_val_acc
        )

        # Persist history
        self._save_history()
        return self.history

    # ------------------------------------------------------------------ #
    #  Single epoch helpers
    # ------------------------------------------------------------------ #
    def _train_one_epoch(self, epoch: int) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.epochs} [train]",
            leave=False,
        )
        for sequences, labels in pbar:
            sequences = sequences.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(sequences)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item() * sequences.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / total:.4f}")

        return total_loss / total, correct / total

    def _validate(self, epoch: int) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch}/{self.epochs} [val]  ",
            leave=False,
        )
        with torch.no_grad():
            for sequences, labels in pbar:
                sequences = sequences.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                    logits, _ = self.model(sequences)
                    loss = self.criterion(logits, labels)

                total_loss += loss.item() * sequences.size(0)
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / total:.4f}")

        return total_loss / total, correct / total

    # ------------------------------------------------------------------ #
    #  Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        data_loader: Optional[DataLoader] = None,
        label_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Compute detailed evaluation metrics.

        Returns
        -------
        dict with accuracy, top5_accuracy, per_class_report, confusion_matrix.
        """
        loader = data_loader or self.val_loader
        self.model.eval()

        all_preds: list[int] = []
        all_labels: list[int] = []
        all_probs: list[np.ndarray] = []

        with torch.no_grad():
            for sequences, labels in tqdm(loader, desc="Evaluating", leave=False):
                sequences = sequences.to(self.device, non_blocking=True)
                logits, _ = self.model(sequences)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds = logits.argmax(dim=-1).cpu().tolist()

                all_preds.extend(preds)
                all_labels.extend(labels.tolist())
                all_probs.append(probs)

        all_probs_np = np.concatenate(all_probs, axis=0)

        acc = accuracy_score(all_labels, all_preds)

        # Top-5 accuracy (handle case where num_classes < 5)
        k = min(5, all_probs_np.shape[1])
        top5_acc = top_k_accuracy_score(
            all_labels, all_probs_np, k=k, labels=list(range(all_probs_np.shape[1]))
        )

        per_class = classification_report(
            all_labels,
            all_preds,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(all_labels, all_preds).tolist()

        metrics = {
            "accuracy": round(acc, 4),
            "top5_accuracy": round(top5_acc, 4),
            "per_class_report": per_class,
            "confusion_matrix": cm,
        }

        logger.info("Evaluation — acc=%.4f  top5_acc=%.4f", acc, top5_acc)
        print(
            classification_report(
                all_labels,
                all_preds,
                target_names=label_names,
                zero_division=0,
            )
        )

        return metrics

    # ------------------------------------------------------------------ #
    #  Checkpointing
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: str | Path, is_best: bool = False) -> None:
        """Save model + optimiser + scheduler + training state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "history": self.history,
            "config": self.config,
            "is_best": is_best,
        }
        torch.save(checkpoint, path)
        logger.info("Checkpoint saved → %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore training state from a checkpoint file."""
        path = Path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        self.history = checkpoint.get("history", self.history)
        self.current_epoch = checkpoint.get("epoch", 0)

        logger.info(
            "Checkpoint loaded ← %s  (epoch %d, best_val_acc=%.4f)",
            path,
            self.current_epoch,
            self.best_val_acc,
        )

    # ------------------------------------------------------------------ #
    #  History persistence
    # ------------------------------------------------------------------ #
    def _save_history(self) -> None:
        path = self.log_dir / "training_history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        logger.info("Training history saved → %s", path)
