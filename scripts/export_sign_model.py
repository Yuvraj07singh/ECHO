#!/usr/bin/env python
"""Re-export a trained sign-model checkpoint as ONNX (logits + embedding).

    python scripts/export_sign_model.py --ckpt data/checkpoints/isl_aug.pt \
        --meta data/candidates/isl_aug.json --out models/isl_signs.onnx

Copies the metadata (labels, test scores, credits) next to the new model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_sequence import build_model, export_onnx  # noqa: E402

from echo.pipeline.sequence import feature_dim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", required=True, help="the .json written next to the trained model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = build_model(feature_dim(), len(ck["labels"]), ck["dim"], ck["layers"])
    model.load_state_dict(ck["state_dict"])
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    if meta["labels"] != ck["labels"]:
        raise SystemExit("checkpoint and metadata labels differ")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out} (+ embedding output)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
