# Echo: training notes and full reference

> The detailed lab notebook: every dataset, training run, evaluation and command, kept as it grew.
> For an overview, see the [main README](../README.md). Some early sections describe the first
> BiLSTM design (`echo/models/`), which no live model uses any more.

---

<p align="center">
  <h1 align="center">🤟 ECHO</h1>
  <p align="center">
    <strong>End-to-end Continuous Holistic Observer</strong><br>
    Real-time sign-language recognition &amp; translation
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-≥3.10-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/MediaPipe-Holistic-00A98F?logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Status">
</p>

---

## ✨ Features

| Category | Highlights |
|---|---|
| **Landmark Extraction** | MediaPipe Holistic — hands (42 landmarks), upper-body pose (11), face (10) → 189-dim vector per frame |
| **Hand-shape model** | MLP trained on 92k hands of real people (HaGRID); **99.2% accurate on 169k hands of 4,104 people it never saw**, with a `none` class so it stays quiet for non-signs |
| **Moving signs** | Real ASL (250) and ISL (262) words learned from public datasets of Deaf signers; a movement detector finds where each sign starts and ends |
| **Sign dictionary** | `/signs`: every sign replayed by a real signer, plus a *try it* mode that checks your signing |
| **Sentences** | Signs gather into a sentence that is spoken when you pause; sign order is put into English ("YOUR NAME WHAT" → "What is your name?"); optional natural wording by Claude |
| **The face as grammar** | Raised brows make a yes/no question, furrowed brows a wh-question; happy / sad / surprised / upset are read from the face, relative to each person's own resting face |
| **Fingerspelling** | Names and words without a sign, spelled letter by letter in ASL, read as text by a model trained on real signers spelling whole phrases |
| **Hold-to-speak** | A sign is spoken once, only after it is held steadily (5 frames / 0.4 s); hands cut off by the frame edge are ignored |
| **Sequence Modelling** | Bi-directional LSTM + Multi-Head Attention with configurable depth |
| **Multi-Language** | ASL (100 classes) + ISL (50 classes), extensible to any sign vocabulary |
| **Translation** | Recognised text → Hindi, Spanish, French, German, Japanese, Arabic via `deep-translator` |
| **Text-to-Speech** | Offline (`pyttsx3`) and cloud (`gTTS`) speech synthesis |
| **Real-Time API** | FastAPI + WebSocket server for live browser-based inference |
| **Conversation** | `/talk`: signs are spoken aloud, the hearing person's speech becomes live captions |
| **On-device tracking** | MediaPipe Holistic runs in the browser (WASM); only 189 numbers per frame are sent, never video |
| **Community dataset** | Consent-based ASL/ISL recordings, review queue, open CC BY 4.0 download |
| **ONNX Export** | Export trained models to ONNX for edge/mobile deployment |
| **Configurable** | Single `config.yaml` controls every hyperparameter and system setting |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Input
        CAM[🎥 Camera]
    end

    subgraph Core["echo.core"]
        LE[Landmark\nExtractor]
        PP[Preprocessor]
        SB[Sequence\nBuffer]
    end

    subgraph Models["echo.models"]
        LSTM[LSTM +\nAttention]
    end

    subgraph Translation["echo.translation"]
        TR[Translator]
        TTS[Text-to-Speech]
    end

    subgraph API["echo.api"]
        FA[FastAPI\nServer]
        WS[WebSocket]
    end

    subgraph Output
        WEB[🌐 Web UI]
        SPK[🔊 Speaker]
    end

    CAM --> LE --> PP --> SB --> LSTM
    LSTM --> TR --> TTS --> SPK
    LSTM --> FA --> WEB
    FA --> WS --> WEB
```

---

## 📁 Project Structure

```
ECHO/
├── config.yaml                 # Global configuration
├── pyproject.toml              # Build metadata & dependencies
├── requirements.txt            # Pinned dependencies
├── README.md
│
├── echo/                       # Main Python package
│   ├── __init__.py
│   ├── core/                   # Core processing
│   │   ├── landmark_extractor.py   # MediaPipe landmark extraction
│   │   ├── preprocessor.py         # Normalisation & feature engineering
│   │   ├── sequence_buffer.py      # Thread-safe sliding window
│   │   └── camera.py               # OpenCV camera handler
│   ├── models/                 # Neural network architectures
│   ├── data/                   # Dataset & data-loading utilities
│   ├── translation/            # Translation & TTS
│   ├── pipeline/               # End-to-end inference orchestration
│   └── api/                    # FastAPI server & WebSocket endpoints
│
├── web/                        # Front-end assets
├── scripts/                    # Training & utility scripts
├── data/
│   ├── raw/                    # Raw video / landmark data
│   ├── processed/              # Training-ready feature sequences
│   ├── custom/                 # User-recorded signs
│   └── checkpoints/            # Saved model checkpoints
├── tests/                      # Test suite
├── notebooks/                  # Jupyter notebooks
└── docs/                       # Documentation
```

---

## 🚀 Quick Start

### Prerequisites

- Python **≥ 3.10**
- A webcam (for live inference)
- (Optional) CUDA-capable GPU for training

### Installation

```bash
# Clone the repository
git clone https://github.com/echo-team/echo.git
cd echo

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# Install in editable mode
pip install -e .

# Or use the pinned requirements
pip install -r requirements.txt
```

### Verify Installation

```python
import echo
print(echo.__version__)  # 0.1.0

from echo.core import LandmarkExtractor, Preprocessor, SequenceBuffer, CameraHandler
print("All core modules imported successfully ✅")
```

---

## 📖 Usage

### Launch Web Application

```bash
python scripts/run_server.py
# Open http://localhost:8000 in your browser (or double-click start.bat on Windows)
#   /talk       — Two-way conversation: signs → speech, speech → live captions
#   /translator — Sign → text + translations, with a running transcript
#   /contribute — Copy a real signer (or teach your own sign); every take is checked
#   /review     — Approve contributions (needs ECHO_ADMIN_TOKEN)
#   /status     — Live server status & vocabulary
```

### Moving-sign models (real ASL and ISL words)

Most words in sign language are movements. Echo learns them from public
datasets of real signers (both **CC BY 4.0**):

| Language | Dataset | Signs | Clips |
|---|---|---|---|
| ISL | [INCLUDE](https://zenodo.org/record/4010759) (AI4Bharat / IIT Madras), poses from [OpenHands](https://zenodo.org/records/6674324) | 262 | 4,284 |
| ASL | [Google Isolated Sign Language Recognition / PopSign ASL v1.0](https://www.kaggle.com/competitions/asl-signs) (Georgia Tech, Deaf Professional Arts Network) | 250 | ~94,000 from 21 Deaf signers |

```bash
# ISL: download INCLUDE.zip from Zenodo record 6674324 into data/datasets/include/
python scripts/prepare_sign_datasets.py include
python scripts/train_sequence.py --dataset include --language isl
python scripts/evaluate_live.py --dataset include --language isl --fixture 6
python scripts/build_sign_demos.py --dataset include --language isl

# ASL: needs a Kaggle account that accepted the competition rules
kaggle competitions download -c asl-signs -p data/datasets/asl-signs
python scripts/prepare_sign_datasets.py asl-signs
python scripts/train_sequence.py --dataset asl-signs --language asl --spelling-windows 6000
python scripts/evaluate_live.py --dataset asl-signs --language asl --limit 3000
python scripts/build_sign_demos.py --dataset asl-signs --language asl
```

How it works live: a movement detector cuts the camera stream into single
signs (from when the hands start moving until they pause or drop), a small
transformer (1.1M parameters for ISL, 2.4M for ASL; ONNX, ~1–3 ms on a CPU) names the clip, and Echo
speaks only if it is confident and clearly ahead of the runner-up. Still hand
shapes keep using the hand-shape model below. `evaluate_live.py` streams every
held-out clip through that whole path and reports what Echo would actually say.

Real signs often pause partway, which cuts one sign into two pieces. A piece
is spoken at once only when the model is very sure of it; otherwise Echo waits
up to 0.8 s for the rest and reads the pieces together. The model is also
trained on the pieces the live detector really produces. When the hands drop
and nothing was said, everything since they came up is read as one sign (with
a stricter bar). A hand shape spoken just before a moving sign, in the same
raise of the hands, is withdrawn: it was that sign's starting shape.

The hand tracker sometimes loses fast hands for a few frames. A gap of up to
1/3 s inside a sign is not treated as the hands going down, so it can't turn
one sign into the same word twice.

Streamed through the full live path at 30 fps:

| | Right sign | Wrong sign | Silent | Right when it speaks | Whole-clip top-1 |
|---|---|---|---|---|---|
| **ISL** (INCLUDE, 816 held-out clips) | **90.6%** | 3.8% | 5.6% | **96.0%** | 97.7% (top-5 99.4%) |
| ↳ as a new person on a new camera | 87.9% | 3.9% | 8.2% | **95.7%** | 95.8% |
| **ASL** (PopSign, 3,000 clips, signers never seen) | 36.9% | 11.2% | 52.0% | **76.8%** | 66.2% (top-5 84.1%) |
| ↳ as a new person on a new camera | 31.7% | 10.4% | 57.9% | **75.4%** | 63.0% |

"New person, new camera" replays every test clip with a different body
(hand size, arm length, signing habits) and a different camera (distance,
angle, tilt, framing, dropped frames). Training applies the same changes at
random, so the models hold up for people unlike the dataset's signers
(`evaluate_live.py --shift`, `robustness_check.py`).

ASL's silences come mostly from the dataset: its phone-game clips are very
short (median 12 frames; a third are under 10), shorter than the movement
detector needs. Most ASL mistakes are near-synonyms (pen→pencil,
listen→hear, awake→wake).

The `/signs` page replays one real signer for every sign (from the same
CC BY datasets, with credit) and lets you try the sign on camera.

### Fluent signing (no pauses between signs)

Fluent signers don't drop their hands between signs; one sign flows into the
next. The single-sign path needs a pause to know where a sign ends, so on
fluent signing it catches only the first word or two. The **continuous
reader** (`models/<lang>_continuous.onnx`, CTC) instead reads the last 5 s of
frames and writes every sign it sees, in order. Each word is said once ~0.45 s
of what follows has been seen; the rest is said when the hands go down.
"Fluent signing" is on by default in `/talk` and the translator's settings.

There is no large open dataset of continuous signing with word labels, so it
trains on sentences made from the real signers' single-sign clips: the "hands
come up / go down" parts are cut off, signs are shortened and sped up, the
hands glide from one sign into the next, and each sentence is replayed as a
new person on a new camera. Signs from the *other* sign language are mixed in
with no word, so it learns to stay quiet on signs it doesn't know.

Fluent test sentences from signers it never saw, streamed live at 30 fps:

| | Signed words caught | Said words right | Whole sentence right |
|---|---|---|---|
| ISL, single-sign path | 19.7% | 92.0% | 14.0% |
| **ISL, continuous reader** | **93.0%** | **92.6%** | **76.0%** |
| ASL, single-sign path | 14.5% | 57.5% | 4.5% |
| **ASL, continuous reader** (stricter bar, 0.7) | **36.1%** | **76.2%** | 10.5% |

ASL is limited by its training clips (very short phone-game recordings; the
single-sign model reaches 66%).

**Real fluent signing is much harder than stitched sentences.** On
[ISL-CSLTR](https://data.mendeley.com/datasets/kcmpdxky7p/1) (CC BY 4.0: 100
everyday sentences, 7 signers, 680 videos) a reader trained only on INCLUDE
caught ~1% of the words: different signers' variants, speed and style don't
match a dataset of a few people. The ISL reader now also trains on ISL-CSLTR's
real sentences (CTC needs only the sentence's signs, not their timing), which
adds 143 words (405 in all). Tested on two signers held out completely
(`scripts/split_isl_csltr.py`, `scripts/evaluate_real_sentences.py`):

| Real videos, unseen signers (min confidence 0.7) | Words caught | Said words right | Wrong words / sentence |
|---|---|---|---|
| Sentences seen in training (signed by others) | 37.9% | 46.8% | 1.5 |
| Sentences never seen | 17.6% | 22.2% | 1.9 |

That is far from fluent conversation. The limit is real signing from many
people: 391 training videos from 5 signers is very little. Personal signs and
the community dataset (below) are how this grows.

**Names inside fluent signing (ASL).** "MY NAME Y-U-V-R-A-J" doesn't pause
before the name. While fluent signing is on, the reader checks every 0.2 s
whether the last 0.8 s looks like fingerspelling. Once it has for ~0.6 s, sign
words are held back. When the spelling stops, the spelled stretch (plus a
little either side) is read letter by letter and put in its place in the
sentence. Tested on streams of fluent signs with a real fingerspelled name
in half of them (`scripts/evaluate_fluent_names.py`, signers never seen):

| Names found | Letters right in found names | Names invented when none was spelled | Sign words caught / right |
|---|---|---|---|
| 77% | 56% | 2.7% | 36% / 75% (same as without name spotting) |

**Moving signs aren't read as still hand shapes.** The hand-shape reader
(hold a shape to say it) used to fire on a moment of a moving sign, e.g. the
flat hand on the chest in PLEASE (rubbing) read as a still shape. In fluent
mode a hand shape counts only after the hands have been still for 0.6 s, and
never while someone is spelling. Moving signs go to the continuous reader.

*Fixed 2026-12-08:* INCLUDE's camera shape was stored inverted (OpenHands
swapped width and height), so every ISL model had learned from signers
stretched 3× vertically, unlike any real webcam. `prepare_sign_datasets.py`
now reads the shape from body proportions; all ISL models were retrained.

```bash
python scripts/prepare_isl_csltr.py --zip data/datasets/isl-csltr/<kaggle zip>   # landmarks from the videos
python scripts/split_isl_csltr.py                                               # hold out signers + sentences
python scripts/train_continuous.py --dataset include --language isl --real data/datasets/isl-csltr.npz
python scripts/evaluate_continuous.py --dataset include --language isl          # stitched sentences
python scripts/evaluate_real_sentences.py --split test_known_sentences test_new_sentences
```

### Your own signs, and better data from everyone

- **Personal signs.** Record a sign three times on `/contribute` ("My own
  sign") and Echo recognises *your* way of signing it — a word it knows, a
  regional variant, or a brand-new name sign. The sign model also outputs a
  "fingerprint" of each clip; live clips are compared with your takes
  (cosine similarity ≥ 0.80 and clearly closer than any other taught sign).
- **Copy a sign.** `/contribute` shows a real signer making a word and the
  contributor copies it; the label is filled in, so every take is labelled
  correctly. Words with the fewest recordings come up first (the approach
  of Microsoft's ASL Citizen).
- **Automatic checks.** Every take gets a 0–100 score with plain fixes:
  too short, hand lost, cut off by the edge, shoulders out of view, jumpy
  tracking, and (a hint only) unlike the reference signers. Takes below 60,
  or with no clear hand, are not used for training or personal signs.
  Reviewers see the same check on `/review`.
- **Data flywheel.** Shared, approved, passing takes of known signs become
  a training set; test clips come from contributors kept out of training.

```bash
python scripts/build_community_dataset.py --language isl
python scripts/train_sequence.py --dataset include --language isl --extra data/datasets/community-isl.npz
```

Session recording for debugging is off unless `ECHO_RECORD_SESSIONS=1`
(landmarks only, saved on this computer in `logs/sessions/`).

### Teach Echo your own fluent signing

`/contribute` → **My sentence**: write the signs in order ("my name
Y-U-V-R-A-J", names spelled with dashes) and sign the whole sentence the way
you normally do. Then press **Learn my signing**: `scripts/adapt_continuous.py`
fine-tunes the fluent reader on your sentences and your own signs (new words
join the vocabulary), mixed with ordinary dataset sentences so it keeps
working for everyone else. It always starts from the base model, holds one
take of each sentence/sign back to check itself, and is only saved if word
error on signers it never saw rises by at most 3 points; the previous model
is backed up in `data/old_models/`. On a public server only the admin may
start it.

```bash
python scripts/adapt_continuous.py --language asl     # what the button runs
```

### Non-commercial data (personal use only)

Echo is a personal, non-commercial project, so it may also learn from data
licensed for non-commercial / research use. Models trained on such data
carry `"non_commercial": true` in their `.json`; they must be retrained
without it before any commercial use.

- **ASL Citizen** (Microsoft Research 2023; 83k videos, 2,731 signs, 52 Deaf
  signers; research licence). It has the everyday words PopSign lacks: MY,
  ME, NAME, YOU, YOUR, WHAT, WHO, HOW, WHERE, WHY, NICE, MEET, SORRY, HELP,
  NEED, UNDERSTAND, DEAF... `extract_asl_citizen.py` runs MediaPipe Holistic
  on every second frame (the rest are filled in) and `build_asl_big.py` joins
  it with PopSign and fingerspelling windows into `asl-big` (frames
  memory-mapped on disk).
- **WLASL** (Li et al. 2020; 2,000 ASL words, ~100 signers; Computational
  Use of Data Agreement) — the Kaggle "wlasl-processed" copy (11,980 videos,
  78 signers), tracked by `extract_video_dataset.py --kind wlasl` and joined
  into `asl-big` (the same word is matched across sets: "thank you" =
  THANKYOU).
- **FDMSE-ISL** (2,002 ISL signs, 20 Deaf signers) and **Sem-Lex** (3,149 ASL
  signs, 41 signers) are shared only after a request form, so they are not
  in Echo yet.

**ISL data now used:** INCLUDE re-tracked with today's MediaPipe Holistic
(Kaggle swaptr, MIT; face points included, `prepare_include_holistic.py`)
together with the older OpenHands tracking of the same videos (two trackers =
sturdier to tracking differences), new signers from Kaggle prasadshet (61
words, MIT; tilted copies dropped so test takes never leak), ISL-CSLTR real
sentences, and four ISL alphabet sets. `scripts/overnight/overnight_isl.sh` retrains
and installs a new model only if it beats the live one on the same held-out
test.

Not used: How2Sign (80 h of ASL sentences with English translations, not
word labels: it suits a sign-to-English translator, a separate project) and
sign languages other than ASL and ISL.

```bash
python -I scripts/extract_asl_citizen.py extract --zip data/datasets/asl-citizen/ASL_Citizen.zip --workers 8
python -I scripts/build_asl_big.py
python scripts/train_sequence.py --dataset asl-big --language asl
python scripts/train_continuous.py --dataset asl-big --language asl
```

### Conversation: sentences, the face, spelled names

- **Sentences.** Each person's signs gather into one sentence, finished when
  they pause (1.6 s). Built-in rules put sign order into English, join
  fingerspelled letters into names and add the punctuation the face asked
  for. `/talk` speaks whole sentences (or each sign — a setting).
- **The face.** The browser sends 18 facial-expression scores with each frame
  (MediaPipe blendshapes). Echo learns each signer's resting face and reads
  changes during a sign: raised brows → yes/no question, furrowed brows with
  what/where/who/why → wh-question, plus happy / sad / surprised / upset.
- **Natural wording (optional).** With `ECHO_AI_SENTENCES=1` and Anthropic
  credentials (`ant auth login`, or `ANTHROPIC_API_KEY`), Claude rewrites
  each finished sentence as natural English. Only the recognised words are
  sent — never video or landmarks. Off by default.
- **Fingerspelling (ASL).** Trained on Google's [ASL Fingerspelling](https://www.kaggle.com/competitions/asl-fingerspelling)
  dataset (CC BY 4.0): real signers spelling names, addresses and numbers.
  The ASL sign model learns a "this is fingerspelling" class from the same
  data; while it sees spelling, no sign words are spoken, and when the
  hands drop the spelling reader writes out the text. The reader (3.7M
  parameters) gets **60.0% of characters right on signers it never saw**
  (10% of phrases exactly right), so it is best for short names.

```bash
kaggle competitions download -c asl-fingerspelling -f train.csv -p data/datasets/asl-fingerspelling
kaggle competitions download -c asl-fingerspelling -f character_to_prediction_index.json -p data/datasets/asl-fingerspelling
kaggle competitions download -c asl-fingerspelling -f train_landmarks/<id>.parquet -p data/datasets/asl-fingerspelling
python scripts/prepare_sign_datasets.py asl-fingerspelling
python scripts/train_fingerspelling.py --epochs 60 --dim 256 --layers 6   # GPU: ~15 min on an RTX 4050
```

- **Fingerspelling (ISL).** ISL letters are mostly held still and often use
  both hands (one hand's fingers touch the other), so they are read from one
  moment at a time: both hands' shapes plus where each hand sits relative to
  the other, averaged with the mirror image (left-handed signers). Trained on
  open ISL alphabet sets ([eraakash](https://www.kaggle.com/datasets/eraakash/indian-sign-language-hand-landmarks-dataset)
  CC BY-SA 4.0, [kartik2112](https://www.kaggle.com/datasets/kartik2112/indian-sign-language-translation-letters-n-digits)
  ODbL, [priyavshah](https://www.kaggle.com/datasets/priyavshah/indian-sign-language-alphabet-dataset-az)
  CC0, [biswajit002](https://www.kaggle.com/datasets/biswajit002/isl-dataset-of-alphabets-and-numbers) MIT),
  each set weighted equally. In fluent mode, a stretch of held, confident
  letters counts as spelling and is read as one name in its place.

  | Letters, people never seen (set held out) | Right | Right when ≥ 80% sure |
  |---|---|---|
  | kartik2112 | 52.9% | 85.2% |
  | priyavshah | 72.1% | 94.8% |
  | biswajit002 | 48.0% | 74.6% |

  Fluent ISL streams with a spelled name, letters from a set the reader
  never saw (`evaluate_isl_spelling.py`): **63–65% of names found, 41–45% of
  letters right, no names invented**, and signs around it still 94% caught.
  The open sets disagree on a few letters (regional forms), so ISL spelling
  is best for short names, and personal takes help most.

```bash
python -I scripts/prepare_isl_alphabet.py
python scripts/train_isl_letters.py
python scripts/evaluate_isl_spelling.py --letters data/candidates/isl_letters_no_kartik.npz --source kartik2112
```

Training uses a CUDA GPU when PyTorch has one (`.venv-gpu`). Long unattended runs are the shell
pipelines in `scripts/overnight/`; finished steps are skipped when re-run.

### Hand-shape model (still hand shapes)

```bash
python scripts/download_hagrid.py      # ~165 MB of landmarks (no photos) → data/hagrid/
python scripts/train_handshape.py      # ~4 min on a laptop CPU → models/handshape.npz
```

Trained on the HaGRID *val* split, scored on the *test* split (different
people). Results are written to `models/handshape.json` and shown on `/status`.

| | |
|---|---|
| Accuracy, unseen people (169,093 hands) | **99.2%** |
| Correct when it names a sign (confidence ≥ 0.8) | **99.6%** |
| Non-sign hands wrongly named a sign | 0.3% |

These are single-photo numbers. Live, a sign must also be held steadily
before it is spoken, which removes most remaining slips. Signs that need
movement (e.g. ASL NO, STOP) are not offered rather than guessed; they need a
sequence model and video data, which is what the community dataset is for.

### Generate Synthetic Data & Train (with ONNX Export)

```bash
python scripts/collect_data.py synthetic --output_dir data/processed/asl --num_samples 600 --num_classes 20
python scripts/train.py --data_dir data/processed --language asl --epochs 20 --export_onnx
python scripts/evaluate.py --checkpoint data/checkpoints/best_model.pt --data_dir data/processed
```

### Landmark Extraction

```python
import cv2
from echo.core import LandmarkExtractor

with LandmarkExtractor() as extractor:
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if ret:
        features = extractor.extract(frame)   # shape: (189,)
        annotated = extractor.draw(frame)      # frame with landmarks drawn
        print(f"Feature vector: {features.shape}")
    cap.release()
```

### Preprocessing Pipeline

```python
from echo.core import LandmarkExtractor, Preprocessor, SequenceBuffer

extractor = LandmarkExtractor()
preprocessor = Preprocessor()
buffer = SequenceBuffer(max_length=30)

# In your frame loop:
raw = extractor.extract(frame)
processed = preprocessor.process(raw)       # (378,) with velocity
buffer.add_frame(processed)

if buffer.is_ready():
    sequence = buffer.get_sequence()         # (30, 378) → feed to model
```

### Camera Handler

```python
from echo.core import CameraHandler

with CameraHandler(width=640, height=480, fps=30) as cam:
    while True:
        frame = cam.read()
        if frame is None:
            break
        cv2.imshow("ECHO", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        print(f"FPS: {cam.measured_fps:.1f}")
    cv2.destroyAllWindows()
```

---

## ⚙️ Configuration

All settings live in [`config.yaml`](config.yaml). Key sections:

| Section | What it controls |
|---|---|
| `model` | LSTM hidden size, layers, attention heads, dropout, feature dims, class counts |
| `training` | Batch size, learning rate, epochs, early stopping patience |
| `paths` | Data directories, checkpoint & model save locations |
| `camera` | Resolution, FPS, mirror mode |
| `translation` | Source & target languages, provider |
| `landmarks` | MediaPipe component selection, landmark indices, confidence thresholds |
| `api` | Server host/port, CORS origins, session limit, frame-size limit, idle timeout, simulation & collector switches |

---

## 🚢 Production Deployment

```bash
docker compose -f docker/docker-compose.yml up --build -d
curl http://localhost:8000/api/ready      # 200 when it can accept camera streams
```

**How it serves users:** hand tracking runs **in each visitor's browser**
(MediaPipe Holistic, WebAssembly, bundled in `web/vendor/mediapipe`). The
browser sends ~190 numbers per frame; recognising them takes about 1 ms of
server CPU, so one process handles many conversations. Each WebSocket gets
its own isolated `TranslationSession` (buffer, smoothing, settings). Browsers
that can't run the tracker fall back to sending JPEG frames, which use a
server-side tracker — capped by `max_server_tracking` (default 4). Extra
connections receive `{"error": "server_busy"}` and retry with backoff.

**Scaling:** sessions live in process memory, so run **one worker per
container** and scale with more containers behind a load balancer that
supports WebSockets (sticky routing is not required, because each socket is
self-contained).

**Checklist**

- Terminate TLS at a reverse proxy (nginx / Caddy / cloud LB). Browsers only allow camera and microphone access on HTTPS or localhost.
- Public servers: `ECHO_REVIEW_REQUIRED=true` (the Docker default) and a long random `ECHO_ADMIN_TOKEN`. Contributions then need the signer's consent, wait in a queue, and only go live after approval on `/review`. Contributions are rate-limited per IP (`contributions_per_hour`, default 40).
- Mount a persistent volume at `ECHO_DATA_DIR` (default `/app/data`) so community recordings survive restarts.
- `ECHO_ENABLE_COLLECTOR=false` turns contributions off entirely.
- `ECHO_ENABLE_SIMULATION` stays `false`, so the server never sends fake predictions.
- Set `ECHO_CORS_ORIGINS` only if the UI is served from a different origin than the API.
- Probes: liveness `GET /api/health`, readiness `GET /api/ready` (returns 503 when the landmark extractor is unavailable).
- Ship a trained model: put `echo_model.onnx` and `echo_model.labels.json` (written by `scripts/export_model.py`) in `models/`, or set `ECHO_MODEL_PATH`. Without one, the server uses the hand-shape model (`models/handshape.npz`) and `/api/ready` reports `"trained_model": false`.

| Env var | Purpose |
|---|---|
| `ECHO_CONFIG` | Path to config YAML |
| `ECHO_LOG_LEVEL` | `DEBUG` / `INFO` / `WARNING` |
| `ECHO_MAX_SESSIONS` | Concurrent camera streams per process |
| `ECHO_MAX_FRAME_BYTES` | Max JPEG size per frame |
| `ECHO_CORS_ORIGINS` | Comma-separated extra allowed origins |
| `ECHO_ENABLE_SIMULATION` | `true` only for UI demos |
| `ECHO_ENABLE_COLLECTOR` | `false` to disable sign recording |
| `ECHO_MODEL_PATH` | Explicit `.onnx` / `.pt` model |
| `ECHO_MAX_SERVER_TRACKING` | Sessions allowed to use server-side tracking (fallback) |
| `ECHO_REVIEW_REQUIRED` | `true`: contributions wait for review |
| `ECHO_ADMIN_TOKEN` | Secret for the `/review` page and `/api/review/*` |
| `ECHO_DATA_DIR` | Where recordings are stored (`custom/`, `community/pending/`) |
| `FORWARDED_ALLOW_IPS` | Proxy IPs trusted for `X-Forwarded-*` |

**WebSocket protocol (`/ws/translate`):** send `{"landmarks": [189 numbers]}`
per frame (tracked in the browser), or — as a fallback — each frame as a
**binary** JPEG message. Send settings as JSON
`{"sign_language", "target_languages", "confidence_threshold", "video_aspect"}`
when they change (`video_aspect` = camera height ÷ width). A reply has
`"commit": true` exactly once per held sign — speak only those. Every frame gets exactly one reply: a prediction, or
`{"error": "<code>"}`.

**Community dataset:** `GET /api/community/stats`, `GET /api/community/dataset?lang=isl`
(zip of approved, shared recordings + `metadata.jsonl` + README, CC BY 4.0).

---

## 🧪 Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# With coverage
pytest --cov=echo --cov-report=html
```

---

## 🤝 Contributing

We welcome contributions! Here's how to get started:

1. **Fork** the repository
2. **Create a feature branch**: `git checkout -b feature/my-feature`
3. **Make your changes** and add tests
4. **Run the linter**: `ruff check echo/ tests/`
5. **Run the tests**: `pytest`
6. **Commit** with a descriptive message: `git commit -m "feat: add new gesture class"`
7. **Push** and open a **Pull Request**

### Code Style

- We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting
- Type hints are encouraged but not enforced
- Docstrings follow NumPy style

### Branching Strategy

| Branch | Purpose |
|---|---|
| `main` | Stable releases |
| `develop` | Integration branch |
| `feature/*` | New features |
| `fix/*` | Bug fixes |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The moving-sign models are trained on **INCLUDE** (Sridhar, Ganesan, Kumar & Khapra,
"INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition", ACM Multimedia 2020;
CC BY 4.0; poses via AI4Bharat OpenHands) and **PopSign ASL v1.0 / Google Isolated Sign
Language Recognition** (Georgia Tech & Deaf Professional Arts Network; CC BY 4.0). The
`/signs` page replays clips from these datasets with credit.

The hand-shape model is trained on **HaGRID** (HAnd Gesture Recognition Image Dataset,
Kapitanov et al., https://github.com/hukenovs/hagrid), released under a variant of
CC BY-SA 4.0. Check [its licence](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)
before commercial use.

---

<p align="center">
  Built with ❤️ for the deaf and hard-of-hearing community
</p>
