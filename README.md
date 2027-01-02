# Echo

Real-time sign language translation in the browser. Echo turns American Sign Language (ASL) and
Indian Sign Language (ISL) into text and speech, and turns speech into live captions, so a signer and
a hearing person can hold a conversation with nothing more than a laptop or phone camera.

[![CI](https://github.com/Yuvraj07singh/ECHO/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuvraj07singh/ECHO/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![Live demo](https://img.shields.io/badge/demo-yuvraj167--echo.static.hf.space-black.svg)](https://yuvraj167-echo.static.hf.space)

[Live demo](https://yuvraj167-echo.static.hf.space) |
[Server version](https://echo-sign.onrender.com) |
[Documentation](docs/README.md) |
[Model card](docs/model-card.md) |
[Changelog](CHANGELOG.md)

> [!NOTE]
> Echo is a research prototype. It makes mistakes and is not a substitute for a qualified sign
> language interpreter, particularly in medical, legal or emergency settings.

## Overview

Most sign language technology is built for ASL, and very little open data exists for Indian Sign
Language, which is used by millions of people. Echo supports both, and is designed around three
constraints:

- **Private by default.** Hand tracking runs on the user's device. Only landmark coordinates are sent
  to the server; camera video never leaves the browser.
- **Works on ordinary hardware.** Any recent laptop or phone browser. No installation, account or
  special camera is required, and the app can be installed to the home screen.
- **Adapts to each signer.** Users can teach Echo their own signs and correct its mistakes. What it
  learns stays in their own browser.

## Features

| Area | Capability |
|---|---|
| Recognition | 2,930 ASL signs and 314 ISL signs, one at a time or several in a row |
| Fingerspelling | Letters appear as the user spells; the word is spoken when the hands come down |
| Language | Sign order rearranged into English; facial grammar marks yes/no and *wh*- questions |
| Speech and translation | Output spoken and translated into 12 languages; speech captioned for the signer |
| Personalisation | Teach a new sign in three takes; one-tap correction teaches the signer's own variant |
| Conversation aids | One-tap phrases in the listener's language, typed speech, transcript export |
| Sign dictionary | Every sign replayed by a real signer, with a practice mode that checks the user |
| Platforms | Desktop and phone browsers, with a phone layout built for one-handed use; installable as a progressive web app |

## Performance

All figures are measured on held-out data, never on examples seen in training. Real-world accuracy
with an ordinary webcam is lower, especially for continuous signing. See the
[model card](docs/model-card.md) for test sets, methodology and known limitations.

| Language | Task | Result |
|---|---|---|
| ISL | Isolated signs (314) | 98.3% top-1 on INCLUDE; 39.9% on clips from another dataset (CISLR) |
| ISL | Continuous signing, real videos of unseen signers | 36% of words recovered; 47% precision |
| ASL | Isolated signs (2,930) | 69.7% top-1, 87.7% top-5 |
| ASL | Fingerspelling, unseen signers | 61% character accuracy |
| ASL | Letters held still, unseen people | 91% |
| ISL | Letters in real spelling, an unseen signer | 85% |
| Both | Static hand shapes, 4,104 unseen people | 99.2% |

## Architecture

```mermaid
flowchart LR
    CAM[Camera] --> MP[MediaPipe tracking<br/>in the browser]
    MP -- "landmarks only" --> WS[FastAPI<br/>WebSocket]
    WS --> SG[Sign model]
    WS --> CR[Continuous reader<br/>CTC]
    WS --> FS[Fingerspelling reader<br/>CTC + letter LM]
    WS --> PS[Personal signs<br/>nearest neighbour]
    SG & CR & FS & PS --> SEN[Sentence builder<br/>and facial grammar]
    SEN --> OUT[Translation<br/>and speech]
    OUT --> UI[Browser]
```

1. **Tracking.** MediaPipe runs in Web Workers using WebAssembly and extracts 189 landmark
   coordinates per frame from the hands, upper body and face: Holistic on computers; on phones,
   separate hand, pose and face landmarkers in two threads side by side, which tracks several
   times as many frames a second.
2. **Recognition.** Convolution and Transformer networks, trained in PyTorch and served with ONNX
   Runtime, classify isolated signs, read continuous signing with CTC decoding, and read
   fingerspelling with a character language model. Each model also produces a 256-dimensional
   embedding that powers personal signs.
3. **Language.** Recognised glosses are reordered into English, combined with facial grammar,
   translated and spoken.

Details are in [docs/architecture.md](docs/architecture.md).

## Getting started

### Prerequisites

- Python 3.13
- A webcam and a recent version of Chrome, Edge or Safari

### Installation

```bash
git clone https://github.com/Yuvraj07singh/ECHO.git
cd ECHO
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The trained models (about 100 MB) are published on the `deploy` branch rather than stored in the main
history:

```bash
git fetch --depth 1 origin deploy
git checkout origin/deploy -- models
git restore --staged models
```

### Running

```bash
python scripts/run_server.py --port 8000
```

Then open <http://localhost:8000> and allow camera access. On Windows,
`scripts\start_windows.bat` starts the server and opens the browser.

| Route | Purpose |
|---|---|
| `/talk` | Two-way conversation: signing to speech, speech to captions |
| `/translator` | Signing to text and speech, with history and translations |
| `/signs` | Sign dictionary and practice |
| `/status` | Live server and model status |
| `/about` | Accuracy, privacy and credits |

## Development

```bash
pip install pytest ruff
python -m pytest                  # tests that need the models skip when models/ is empty
ruff check echo tests scripts
ruff format --check echo tests scripts
```

| Path | Contents |
|---|---|
| `echo/api/` | FastAPI application, routes, WebSocket protocol, abuse protection |
| `echo/pipeline/` | Real-time recognition: signs, continuous signing, fingerspelling, sentences |
| `echo/translation/` | Translation and text-to-speech |
| `echo/core/`, `echo/data/` | Landmark extraction, preprocessing, datasets, safe loading |
| `web/` | Front end: HTML, CSS, JavaScript and the in-browser MediaPipe runtime |
| `scripts/` | Training, evaluation, dataset preparation and deployment |
| `tests/` | Test suite |
| `docs/` | Architecture, API, deployment, training and model documentation |

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Deployment

The public demo is a static site on a free Hugging Face Space: hand tracking and sign recognition both
run in the visitor's browser (ONNX Runtime Web), so there is no server to sleep, scale or pay for. The
same pages also run against the Python server, which is deployed as a Docker container on Render's free
tier. Building the static site, self-hosting with Docker Compose, the public-server hardening settings
and every configuration option are covered in [docs/deployment.md](docs/deployment.md).

## Privacy and security

- Camera video is processed on the device. In the static demo, recognition runs on the device too;
  only recognised words leave it, for translation. The server version receives landmark coordinates
  only.
- The public server stores nothing a user signs. Personal signs are kept as embeddings in the user's
  own browser.
- The public server enforces per-visitor rate limits, session caps, request-size limits and a strict
  Content Security Policy.

To report a vulnerability, follow [SECURITY.md](SECURITY.md).

## Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System design, models and data flow |
| [API reference](docs/api_reference.md) | HTTP endpoints and the WebSocket protocol |
| [Deployment](docs/deployment.md) | Hosting, configuration and hardening |
| [Training](docs/training.md) | Datasets, training runs and evaluation |
| [Model card](docs/model-card.md) | Intended use, evaluation, limitations and data licences |

## Citation

If you use Echo in research, please cite it using the metadata in [CITATION.cff](CITATION.cff).

## License

The source code is released under the [MIT License](LICENSE).

The models are trained on public datasets with their own terms. Some, including ASL Citizen and
WLASL, permit **non-commercial use only**, and models trained on them carry a `non_commercial` flag.
The full list of datasets and licences is in the [model card](docs/model-card.md#training-data).

## Acknowledgements

Echo is built on the work of the Deaf signers and researchers behind INCLUDE, ISL-CSLTR, CISLR,
the ISLRTC and BridgeConn dictionaries, ISL-Fingerspelling, PopSign ASL, the Google ASL Fingerspelling
dataset, ASL Citizen, WLASL and HaGRID, and on FrequencyWords (OpenSubtitles 2018), MediaPipe,
ONNX Runtime, PyTorch and FastAPI.
