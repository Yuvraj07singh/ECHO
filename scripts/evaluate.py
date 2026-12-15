#!/usr/bin/env python3
"""Evaluation and benchmark script for trained EchoLSTM / ONNX models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echo.data.dataset import get_data_loaders
from echo.models.lstm_classifier import EchoLSTM
from echo.models.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained ECHO model.")
    p.add_argument("--checkpoint", type=str, default="data/checkpoints/best_model.pt")
    p.add_argument("--data_dir", type=str, default="data/processed")
    p.add_argument("--language", type=str, default="asl", choices=["asl", "isl"])
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = {}
    if Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    model_cfg = cfg.get("model", {})
    seq_len = model_cfg.get("sequence_length", 30)
    feature_dim = model_cfg.get("feature_dim", 189)

    train_loader, val_loader, test_loader = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        language=args.language,
        seq_len=seq_len,
        feature_dim=feature_dim,
    )
    dataset_obj = train_loader.dataset.dataset
    num_classes = dataset_obj.num_classes

    model = EchoLSTM(
        num_classes=num_classes,
        input_dim=feature_dim,
        seq_len=seq_len,
        lstm1_hidden=model_cfg.get("lstm_hidden", 256),
        lstm2_hidden=model_cfg.get("lstm_hidden", 256) // 2,
        num_heads=model_cfg.get("attention_heads", 4),
    )

    trainer = Trainer(model, train_loader, val_loader, {"epochs": 1})
    trainer.load_checkpoint(args.checkpoint)

    inv = dataset_obj.inverse_label_map
    label_names = [inv.get(i, str(i)) for i in range(num_classes)] if inv else None
    metrics = trainer.evaluate(test_loader, label_names=label_names)

    # Latency benchmark
    dummy = torch.randn(1, seq_len, feature_dim, device=trainer.device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model(dummy)
        t0 = time.perf_counter()
        for _ in range(100):
            model(dummy)
        if trainer.device.type == "cuda":
            torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) / 100 * 1000

    metrics["avg_inference_ms"] = round(avg_ms, 3)
    print(f"\nAccuracy: {metrics['accuracy']:.4f} | Top-5: {metrics['top5_accuracy']:.4f} | Latency: {avg_ms:.2f} ms")
    Path("logs").mkdir(exist_ok=True)
    Path("logs/eval_results.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
