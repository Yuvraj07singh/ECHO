#!/usr/bin/env python3
"""Export a trained EchoLSTM checkpoint to ONNX and verify with ONNX Runtime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echo.models.exporter import export_to_onnx, verify_onnx
from echo.models.lstm_classifier import EchoLSTM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export EchoLSTM checkpoint to ONNX.")
    p.add_argument("--checkpoint", type=str, default="data/checkpoints/best_model.pt")
    p.add_argument("--output", type=str, default="models/echo_model.onnx")
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--num_classes", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = {}
    if Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    model_cfg = cfg.get("model", {})
    seq_len = model_cfg.get("sequence_length", 30)
    feature_dim = model_cfg.get("feature_dim", 189)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    # Infer num_classes from final layer weight shape if not specified
    num_classes = args.num_classes or state_dict["fc3.weight"].shape[0]

    model = EchoLSTM(
        num_classes=num_classes,
        input_dim=feature_dim,
        seq_len=seq_len,
        lstm1_hidden=model_cfg.get("lstm_hidden", 256),
        lstm2_hidden=model_cfg.get("lstm_hidden", 256) // 2,
        num_heads=model_cfg.get("attention_heads", 4),
    )
    model.load_state_dict(state_dict)

    out_path = export_to_onnx(model, args.output, seq_len=seq_len, feature_dim=feature_dim)
    verify_onnx(out_path)
    print(f"Exported and verified ONNX model at {out_path}")

    # The server reads <model>.labels.json to turn class indices into words.
    label_map = ckpt.get("label_map") if isinstance(ckpt, dict) else None
    if label_map:
        import json

        labels_path = Path(out_path).with_suffix(".labels.json")
        labels_path.write_text(
            json.dumps({str(k): v for k, v in label_map.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote label map to {labels_path}")
    else:
        print("WARNING: checkpoint has no label_map — the server will report class_<n> labels.")


if __name__ == "__main__":
    main()
