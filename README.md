<h1 align="center">🤟 Echo</h1>

<p align="center">
  <b>Sign language to speech, and speech to captions, in the browser.</b><br>
  American Sign Language (ASL) and Indian Sign Language (ISL).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/MediaPipe-in--browser-00A98F?logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/PyTorch-training-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX_Runtime-inference-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/status-experimental-orange" alt="Experimental">
</p>

<p align="center"><b>Live demo:</b> <a href="https://echo-sign.onrender.com">echo-sign.onrender.com</a> <i>(free server: the first visit after a quiet spell takes about a minute to wake up)</i></p>
<p align="center"><a href="docs/demo-script.md">Two-minute demo script</a></p>

---

Echo lets a signer and a hearing person talk. The signer signs to a webcam and Echo speaks the words out loud,
in English, Hindi or another language. The hearing person speaks and Echo shows live captions.

Almost every sign-language AI is built for ASL. Millions of people use **Indian Sign Language**, and there is very
little open ISL data, so Echo puts ISL first.

> **Experimental student project.** Echo makes mistakes and is not a substitute for a qualified interpreter.

## What it does

- **Reads signs in real time:** 2,930 ASL signs and 314 ISL signs, one at a time or several in a row without pausing.
- **Speaks and translates:** recognised signs become English sentences ("YOUR NAME WHAT" → "What is your name?"),
  spoken aloud and translated into 12 languages.
- **Reads the face as grammar:** raised eyebrows make a yes/no question, furrowed brows a *wh*-question.
- **Fingerspelling:** turn on *Spell A–Z* and the letters appear as you spell; the word is said when you
  lower your hands. ASL's moving alphabet (58% of letters right for signers it never saw) and the ISL alphabet.
- **Teach Echo your own signs:** type a word (your name, your town), sign it three times, and Echo
  recognises it from then on. Only the model's 256-number fingerprint of each take is kept, in your browser.
- **Learns from corrections:** when Echo reads a sign wrong (or misses it), tap the right word from its
  guesses. The transcript is fixed and Echo learns your version of that sign, in ASL and ISL, on phone or laptop.
- **Conversation mode:** the hearing person's speech becomes live captions for the signer.
- **Quick phrases:** one tap says "I am deaf", "Please write it down", "Say again" and more in the hearing
  person's language (built in for 12 languages, works offline), or type anything for Echo to say. Save a copy of
  the conversation as a text file; it is made in the browser and never sent anywhere.
- **Sign dictionary:** every sign replayed by a real signer, with a *try it* mode that checks your signing.
- **Private by design:** hand tracking runs in your browser, and only hand-position numbers reach the server, never video.

## How accurate is it?

These are measured on held-out test data, not hand-picked examples. With a real camera, expect lower numbers,
especially for signs in a row.

| | Task | Result | Test |
|---|---|---|---|
| ISL | One sign at a time (314 signs) | **98.5%** right first guess | INCLUDE test clips (some signers also appear in training) |
| ISL | Signs in a row, **real signing** | catches **36%** of known words; **47%** of what it says is right | 200 ISL-CSLTR sentence videos from people it never saw |
| ISL | Signs in a row, joined clips | whole sentence right **80%** | 300 sentences from unseen signers |
| ISL | Dictionary guess (4,758 words, one example each) | right word first **18%** (paper baseline 16.8%) | CISLR one-shot test |
| ASL | One sign at a time (2,930 signs) | **69.7%** right first guess, **87.7%** in top 5 | 26,601 test clips |
| ASL | Signs in a row, joined clips | whole sentence right **13%**; **82%** of what it says is right | 300 sentences from unseen signers |
| ASL | Fingerspelling, with letter context | **60%** of letters right (57% from the hands alone); whole phrase right **11.7%** (was 8.4%) | 694 phrases from 5 unseen signers |
| Both | Still hand shapes | **99.2%** | 169,093 hands of 4,104 unseen people (HaGRID) |

In short: single signs work well, signs in a row are hard, and real conversation is harder still.
The biggest limit is the small amount of open ISL data. The app's **About** page shows these numbers live from
the installed models.

## How it works

```mermaid
flowchart LR
    CAM[Webcam] --> MP[MediaPipe Holistic<br/>in the browser]
    MP -- "hand, pose & face points<br/>(no video)" --> WS[FastAPI<br/>WebSocket]
    WS --> HS[Hand-shape model<br/>still signs]
    WS --> SG[Sign model<br/>one sign at a time]
    WS --> CR[Continuous reader<br/>signs in a row, CTC]
    WS --> FS[Fingerspelling reader]
    HS & SG & CR & FS --> SEN[Sentence builder<br/>sign order → English,<br/>face → question]
    SEN --> TR[Translation]
    SEN --> TTS[Speech]
    TR & TTS --> UI[Browser]
```

1. **Tracking, in the browser.** MediaPipe Holistic (WebAssembly) finds 21 points on each hand, the upper body and a few
   face points. Only these numbers are sent to the server.
2. **Recognition, on the server.** Small convolution + Transformer networks, trained in PyTorch and run with ONNX Runtime:
   - a **sign model** for isolated signs;
   - a **continuous reader** trained with CTC loss on sentences stitched from real sign clips, so no pauses are needed;
   - a **fingerspelling reader**, which weighs what the hands show against likely text (a character
     language model with beam search), the way a person reads messy handwriting;
   - a **hand-shape model** for still signs (thumbs up, I love you, numbers).
3. **Language.** Sign order is rearranged into English, facial expression turns statements into questions,
   and the sentence is translated and spoken.

### Training highlights

- **Transfer learning:** the ISL models start from the large ASL models, which lifted real-signer ISL accuracy.
- **Context, tested honestly:** fingerspelling uses a 6-gram letter model learned from other phrases
  ([`build_spelling_lm.py`](scripts/build_spelling_lm.py)), tuned on half of the unseen signers and scored on the other half.
  The same idea for signs (learned from 118k iSign sentences), and averaging two differently trained readers, were
  tested too: together they caught 36% → 40% of words in real ISL sentences, but joined-sign sentences fell from 80%
  to 62% fully right (the context learned English word order, not ISL's). A reader must pass both tests, so neither
  is switched on ([`build_sign_lm.py`](scripts/build_sign_lm.py)).
- **Real-signer evaluation:** a new model is installed only if it beats the live one on signers it has never seen.
  ([`compare_isl_readers.py`](scripts/compare_isl_readers.py))
- **Augmentation** simulates new people and cameras: body size, camera angle, speed and missing hands.
- **Efficient data pipeline:** split-zip video reading, MediaPipe tracking on 12 CPU workers,
  memory-mapped datasets, and a torch-free data loader that is 2.4× faster than the PyTorch one.

The full lab notebook, with every dataset, experiment and command, is in [docs/training.md](docs/training.md).

## Run it yourself

Requires Python 3.13 (Windows, macOS or Linux) and a webcam.

```bash
git clone https://github.com/Yuvraj07singh/ECHO.git
cd ECHO
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # macOS/Linux: .venv/bin/pip
```

Download the trained models into `models/` (see [models/README.md](models/README.md)), then start the server:

```bash
.venv/Scripts/python scripts/run_server.py --port 8000      # or double-click start.bat on Windows
```

Open <http://localhost:8000>. Use Chrome, Edge or Safari, and allow the camera.

| Page | What it's for |
|---|---|
| `/talk` | Conversation: sign ↔ speech |
| `/translator` | Sign → text and speech, with history |
| `/signs` | Sign dictionary and practice |
| `/status` | Live server and model stats |
| `/about` | Accuracy, privacy and credits |

**Tests:** `python -m pytest -q` (73 tests; most need the trained models in `models/`).

## Project structure

```
echo/
  api/            FastAPI app, routes, WebSocket handler, About page data
  pipeline/       real-time recognition: sign, continuous, spelling, hand-shape, sentences, face
  translation/    translation (Google / MyMemory fallback) and text-to-speech
  core/           landmark extraction and preprocessing
  data/           community contributions, data collection, safe loading
  models/         first-generation BiLSTM (kept for older checkpoints)
web/              the website: HTML, CSS, JavaScript, in-browser MediaPipe
scripts/          training, evaluation, dataset preparation, deployment (build_space.py)
scripts/overnight/  unattended training pipelines (Git Bash on Windows)
tests/            pytest suite
docs/             training notes, API reference, architecture
docker/           self-hosting with Docker Compose
config.yaml       all settings
```

## Privacy

- Camera video never leaves the browser. Only hand, pose and face-point numbers are sent.
- Nothing you sign is stored on the public server: no accounts, no recordings. Signs you teach Echo
  are kept as fingerprints in your own browser and sent only to your own live session.
- Translation uses Google Translate or MyMemory, and live captions use the browser's speech recognition.

Details are on the app's **About** page.

The public server is rate-limited per visitor (requests, live sessions, minutes a day) and runs only
its own scripts; see [docs/architecture.md](docs/architecture.md#4-server-echoapi).

## Credits and licences

The code is under the [MIT License](LICENSE). The models learned from these datasets, with thanks to the
Deaf signers and researchers who made them:

- **ISL:** INCLUDE (AI4Bharat / IIT Madras, CC BY 4.0), ISL-CSLTR (CC BY 4.0), CISLR (IIT Kanpur, AFL-3.0), and
  Kaggle sets by prasadshet, swaptr, biswajit002 (MIT), eraakash (CC BY-SA 4.0), kartik2112 (ODbL 1.0), priyavshah (CC0).
- **ASL:** PopSign ASL / Google Isolated Sign Language Recognition (CC BY 4.0), Google ASL Fingerspelling (CC BY 4.0),
  ASL Citizen (Microsoft Research, **non-commercial**), WLASL (**non-commercial**).
- **Hand shapes:** HaGRID (CC BY-SA 4.0 variant).
- **Software:** MediaPipe (Apache 2.0), ONNX Runtime (MIT), FastAPI (MIT), PyTorch (BSD), Geist font (OFL).

Some models learned from data licensed for **non-commercial use only** (ASL Citizen, WLASL, and the models started
from them). Echo is a free, non-commercial project; those models must not be used commercially.
