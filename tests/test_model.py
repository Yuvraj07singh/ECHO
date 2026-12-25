"""Tests for EchoLSTM, Trainer, Augmentation, and ONNX export."""

import numpy as np
import torch

from echo.data.augmentation import ComposeAugmentation, NoiseAugmentation, SpatialAugmentation, TemporalAugmentation
from echo.models.exporter import OnnxInferenceEngine, export_to_onnx, verify_onnx
from echo.models.lstm_classifier import EchoLSTM


def test_echo_lstm_forward_and_predict():
    model = EchoLSTM(num_classes=12, input_dim=189, seq_len=30)
    x = torch.randn(4, 30, 189)
    logits, attn = model(x)
    assert logits.shape == (4, 12)
    assert attn.shape == (4, 4, 30, 30)

    pred = model.predict(x[0], top_k=3, label_map={0: "hello", 1: "thanks"})
    assert "class_idx" in pred
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top_k"]) == 3


def test_augmentations_preserve_shape():
    seq = torch.randn(30, 189)
    aug = ComposeAugmentation(
        [
            TemporalAugmentation(p=1.0),
            SpatialAugmentation(p=1.0),
            NoiseAugmentation(p=1.0),
        ]
    )
    out = aug(seq)
    assert out.shape == (30, 189)
    assert torch.all(torch.isfinite(out))


def test_onnx_export_and_inference(tmp_path):
    model = EchoLSTM(num_classes=8, input_dim=189, seq_len=30)
    onnx_file = tmp_path / "test_echo.onnx"
    export_to_onnx(model, onnx_file, seq_len=30, feature_dim=189)
    assert onnx_file.exists()
    assert verify_onnx(onnx_file)

    engine = OnnxInferenceEngine(onnx_file, providers=["CPUExecutionProvider"])
    res = engine(np.random.randn(30, 189).astype(np.float32), top_k=3)
    assert 0 <= res["class_idx"] < 8
    assert len(res["top_k"]) == 3
