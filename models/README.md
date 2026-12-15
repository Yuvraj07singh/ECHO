# Trained models

The trained models (~100 MB of ONNX files plus their `.json` test results) are not stored in this Git repository.
They are published with Echo's Hugging Face Space. Download them into this folder:

```bash
pip install huggingface_hub
hf download yuvraj167/echo --repo-type space --include "models/*" --local-dir .
```

| File | What it is |
|---|---|
| `asl_signs.onnx`, `isl_signs.onnx` | one sign at a time |
| `asl_continuous.onnx`, `isl_continuous.onnx` | signs in a row (CTC reader) |
| `asl_spelling.onnx` | ASL fingerspelling reader |
| `handshape.npz`, `isl_letters.npz` | still hand shapes and ISL letters |
| `isl_dictionary.npz` | 4,758-word ISL dictionary (one-shot hints) |
| `*_sign_demos.npz` | replays for the sign dictionary page |
| `*.json` | labels, training data, licence flags and test results for each model |

Models marked `"non_commercial": true` learned from data licensed for non-commercial use only.

The browser hand tracker (`web/vendor/mediapipe/`) is part of the repository. To retrain models yourself,
see [docs/training.md](../docs/training.md).
