"""ONNX export, verification, and inference utilities for EchoLSTM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def export_to_onnx(
    model: nn.Module,
    path: str | Path,
    seq_len: int = 30,
    feature_dim: int = 189,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch model to ONNX format.

    Parameters
    ----------
    model : nn.Module
        Trained model (e.g. :class:`EchoLSTM`).
    path : str or Path
        Destination ``.onnx`` file path.
    seq_len : int
        Temporal sequence length (default 30).
    feature_dim : int
        Per-frame feature dimension (default 189).
    opset_version : int
        ONNX opset version.

    Returns
    -------
    Path to the saved ONNX model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, seq_len, feature_dim, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        str(path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits", "attn_weights"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "attn_weights": {0: "batch_size"},
        },
    )
    logger.info("ONNX model exported → %s", path)
    return path


def verify_onnx(path: str | Path) -> bool:
    """Load an ONNX model and run basic structural verification.

    Returns ``True`` when the model loads and a dummy inference succeeds.
    """
    import onnx
    import onnxruntime as ort

    path = str(path)

    # Structural check
    onnx_model = onnx.load(path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model structure verified ✓")

    # Runtime check with dummy input
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    input_meta = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in input_meta.shape]
    dummy = np.random.randn(*shape).astype(np.float32)
    outputs = sess.run(None, {input_meta.name: dummy})
    logger.info(
        "ONNX runtime inference verified ✓  output shapes: %s",
        [o.shape for o in outputs],
    )
    return True


class OnnxInferenceEngine:
    """Fast ONNX-based inference wrapper using ``onnxruntime``.

    Parameters
    ----------
    model_path : str or Path
        Path to an exported ``.onnx`` model file.
    providers : list[str] or None
        ONNX Runtime execution providers.  Defaults to
        ``["CUDAExecutionProvider", "CPUExecutionProvider"]``.
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: Optional[list[str]] = None,
    ):
        import onnxruntime as ort

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        logger.info(
            "OnnxInferenceEngine ready — providers=%s, inputs=%s, outputs=%s",
            self.session.get_providers(),
            self.input_name,
            self.output_names,
        )

    def __call__(
        self,
        x: np.ndarray,
        top_k: int = 5,
        label_map: Optional[dict[int, str]] = None,
    ) -> dict:
        """Run inference on a numpy array.

        Parameters
        ----------
        x : np.ndarray
            Input of shape ``(seq_len, features)`` or ``(batch, seq_len, features)``.
        top_k : int
            Number of top predictions to return.
        label_map : dict or None
            Optional mapping from class index to label string.

        Returns
        -------
        dict with ``class_idx``, ``confidence``, ``top_k`` predictions.
        """
        if x.ndim == 2:
            x = np.expand_dims(x, axis=0)
        x = x.astype(np.float32)

        outputs = self.session.run(self.output_names, {self.input_name: x})
        logits = outputs[0]  # (batch, num_classes)

        # Softmax
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)

        results = []
        for b in range(probs.shape[0]):
            indices = np.argsort(probs[b])[::-1][:top_k]
            confs = probs[b][indices]
            top_preds = []
            for idx, conf in zip(indices, confs):
                name = label_map[int(idx)] if label_map and int(idx) in label_map else int(idx)
                top_preds.append((name, round(float(conf), 4)))

            results.append(
                {
                    "class_idx": int(indices[0]),
                    "confidence": round(float(confs[0]), 4),
                    "top_k": top_preds,
                }
            )

        return results[0] if len(results) == 1 else results
