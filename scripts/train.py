#!/usr/bin/env python3
"""Training entry-point for ECHO sign language recognition.

Usage::

    python scripts/train.py --data_dir data/processed --epochs 50
    python scripts/train.py --config config.yaml --checkpoint data/checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
import torch

# Ensure project root is on sys.path so `echo` package is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echo.models.lstm_classifier import EchoLSTM
from echo.models.trainer import Trainer
from echo.models.exporter import export_to_onnx, verify_onnx
from echo.data.dataset import get_data_loaders
from echo.data.augmentation import (
    ComposeAugmentation,
    TemporalAugmentation,
    SpatialAugmentation,
    NoiseAugmentation,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the EchoLSTM sign-language recognition model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default="data/processed",
        help="Root directory containing preprocessed landmark data.",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file.",
    )
    p.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    p.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from.",
    )
    p.add_argument(
        "--language",
        type=str,
        default="asl",
        choices=["asl", "isl"],
        help="Sign language to train on.",
    )
    p.add_argument(
        "--export_onnx",
        action="store_true",
        help="Export best model to ONNX after training.",
    )
    p.add_argument(
        "--no_augment",
        action="store_true",
        help="Disable data augmentation.",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker processes.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return p.parse_args()


def load_config(path: str) -> dict:
    """Load YAML config, returning empty dict if file is missing."""
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    args = parse_args()

    # ----- Logging -----
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("train")

    # ----- Seed -----
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ----- Config -----
    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})

    # CLI overrides
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr

    batch_size = train_cfg.get("batch_size", 32)
    seq_len = model_cfg.get("sequence_length", 30)
    feature_dim = model_cfg.get("feature_dim", 189)
    data_dir = args.data_dir or paths_cfg.get("data_dir", "data/processed")
    checkpoint_dir = paths_cfg.get("checkpoint_dir", "data/checkpoints")

    logger.info("Configuration: %s", json.dumps({**model_cfg, **train_cfg}, indent=2, default=str))

    # ----- Augmentation -----
    transform = None
    if not args.no_augment:
        transform = ComposeAugmentation(
            [
                TemporalAugmentation(p=0.5),
                SpatialAugmentation(p=0.5),
                NoiseAugmentation(p=0.3),
            ]
        )
        logger.info("Data augmentation enabled.")

    # ----- Data -----
    logger.info("Loading data from %s (language=%s)…", data_dir, args.language)
    train_loader, val_loader, test_loader = get_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=train_cfg.get("val_split", train_cfg.get("validation_split", 0.15)),
        test_split=train_cfg.get("test_split", 0.10),
        language=args.language,
        seq_len=seq_len,
        feature_dim=feature_dim,
        num_workers=args.num_workers,
        transform=transform,
        seed=args.seed,
    )

    # Determine num_classes directly from loaded dataset
    dataset_obj = train_loader.dataset.dataset
    num_classes = dataset_obj.num_classes
    logger.info("Classes: %d", num_classes)

    # ----- Model -----
    model = EchoLSTM(
        num_classes=num_classes,
        input_dim=feature_dim,
        seq_len=seq_len,
        lstm1_hidden=model_cfg.get("lstm_hidden", 256),
        lstm2_hidden=model_cfg.get("lstm_hidden", 256) // 2,
        num_heads=model_cfg.get("attention_heads", 4),
        dropout_lstm=model_cfg.get("dropout", 0.3),
        dropout_fc=model_cfg.get("dropout_fc", 0.4),
    )
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model created — %s parameters", f"{total_params:,}")

    # ----- Trainer -----
    trainer_config = {
        "lr": train_cfg.get("lr", train_cfg.get("learning_rate", 1e-3)),
        "epochs": train_cfg.get("epochs", 100),
        "patience": train_cfg.get("patience", 15),
        "label_smoothing": train_cfg.get("label_smoothing", 0.1),
        "max_grad_norm": train_cfg.get("max_grad_norm", train_cfg.get("gradient_clip", 1.0)),
        "checkpoint_dir": checkpoint_dir,
        "log_dir": paths_cfg.get("log_dir", "logs"),
    }
    trainer = Trainer(model, train_loader, val_loader, trainer_config)

    # Resume from checkpoint
    if args.checkpoint:
        logger.info("Resuming from checkpoint: %s", args.checkpoint)
        trainer.load_checkpoint(args.checkpoint)

    # ----- Train -----
    logger.info("Starting training…")
    history = trainer.train()

    # ----- Evaluation on test set -----
    logger.info("Evaluating on test set…")
    dataset_obj = train_loader.dataset.dataset  # unwrap Subset → SignLanguageDataset
    label_names = None
    if dataset_obj.label_map:
        inv = dataset_obj.inverse_label_map
        label_names = [inv.get(i, str(i)) for i in range(num_classes)]

    metrics = trainer.evaluate(test_loader, label_names=label_names)

    print("\n" + "=" * 60)
    print(f"  Test Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  Test Top-5 Accuracy: {metrics['top5_accuracy']:.4f}")
    print("=" * 60)

    # Save metrics
    metrics_path = Path(trainer_config["log_dir"]) / "test_metrics.json"
    # Convert numpy types for JSON serialisation
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Test metrics saved → %s", metrics_path)

    # ----- ONNX export -----
    if args.export_onnx:
        onnx_path = Path(paths_cfg.get("model_dir", "models")) / "echo_model.onnx"
        # Load best checkpoint first
        best_ckpt = Path(checkpoint_dir) / "best_model.pt"
        if best_ckpt.exists():
            trainer.load_checkpoint(best_ckpt)
        export_to_onnx(model, onnx_path, seq_len=seq_len, feature_dim=feature_dim)
        verify_onnx(onnx_path)
        logger.info("ONNX model exported and verified → %s", onnx_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
