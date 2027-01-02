# Trained models

The trained models (~100 MB of ONNX files plus their `.json` test results) are not stored in this Git repository.
They are published on this repository's `deploy` branch (the build the live demo runs). From the project folder:

```bash
git fetch --depth 1 origin deploy
git checkout origin/deploy -- models
git restore --staged models     # keep them out of your commits (models/ is ignored)
```

| File | What it is |
|---|---|
| `asl_signs.onnx`, `isl_signs.onnx` | one sign at a time |
| `asl_continuous.onnx`, `isl_continuous.onnx` | signs in a row (CTC reader) |
| `asl_spelling.onnx` | ASL fingerspelling reader |
| `asl_spelling_lm.json` | letter context for the spelling reader (`scripts/build_spelling_lm.py`) |
| `handshape.npz`, `isl_letters.npz`, `asl_letters.npz` | still hand shapes and letters held still |
| `word_prior.json` | how often each word is said (`scripts/build_word_prior.py`; FrequencyWords, CC BY-SA 4.0) |
| `isl_dictionary.npz` | 4,758-word ISL dictionary (one-shot hints) |
| `*_sign_demos.npz` | replays for the sign dictionary page |
| `*.json` | labels, training data, licence flags and test results for each model |

Models marked `"non_commercial": true` learned from data licensed for non-commercial use only.

The browser hand tracker (`web/vendor/mediapipe/`) is part of the repository. To retrain models yourself,
see [docs/training.md](../docs/training.md).
