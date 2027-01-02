# Training

How Echo's models are built: the datasets, the training and evaluation commands, and the results of
each experiment. For the system design, see [architecture.md](architecture.md). For the shipped
models and their test results, see the [model card](model-card.md).

Downloaded datasets are untrusted input. Keep each in its own directory under `data/`, load pickles
only through `echo/data/safe_pickle.py`, and run scripts that read them with `python -I`.

## Contents

- [Moving-sign models (real ASL and ISL words)](#moving-sign-models-real-asl-and-isl-words)
- [Fluent signing (no pauses between signs)](#fluent-signing-no-pauses-between-signs)
- [Your own signs, and better data from everyone](#your-own-signs-and-better-data-from-everyone)
- [Teach Echo your own fluent signing](#teach-echo-your-own-fluent-signing)
- [Non-commercial data (personal use only)](#non-commercial-data-personal-use-only)
- [Conversation: sentences, the face, spelled names](#conversation-sentences-the-face-spelled-names)
- [Hand-shape model (still hand shapes)](#hand-shape-model-still-hand-shapes)
- [Appendix: first-generation pipeline](#appendix-first-generation-pipeline)

## Moving-sign models (real ASL and ISL words)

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

## Fluent signing (no pauses between signs)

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

## Your own signs, and better data from everyone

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

## Teach Echo your own fluent signing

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

## Non-commercial data (personal use only)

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
words, MIT; tilted copies dropped so test takes never leak), CISLR's clips of
words the model already knows (`--extra-known data/datasets/cislr.npz`: one
clip per word from many other signers for training, the other 441 clips for
testing; the rest of CISLR's 4,761 one-clip words are left out), ISL-CSLTR real
sentences, and four ISL alphabet sets. `scripts/overnight/overnight_isl.sh` retrains
and installs a new model only if it beats the live one on the same held-out
test.

**More ISL sources** (`scripts/overnight/more_data.sh` runs all of this; a model is installed only if it
beats the live one):

```bash
python -I scripts/fetch_isl_more.py gov bridgeconn spelling
python -I scripts/extract_video_dataset.py extract --zip data/datasets/isl-more/isl-gov.zip --kind folders --name isl-gov
python scripts/prepare_isl_more.py signs      # after `pack`; drops copies of test clips
python scripts/prepare_isl_more.py repeats    # CISLR test clips that are also in a training set
python scripts/prepare_isl_more.py letters
```

Not used: How2Sign (80 h of ASL sentences with English translations, not
word labels: it suits a sign-to-English translator, a separate project) and
sign languages other than ASL and ISL.

```bash
python -I scripts/extract_asl_citizen.py extract --zip data/datasets/asl-citizen/ASL_Citizen.zip --workers 8
python -I scripts/build_asl_big.py
python scripts/train_sequence.py --dataset asl-big --language asl
python scripts/train_continuous.py --dataset asl-big --language asl
```

## Conversation: sentences, the face, spelled names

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
  parameters) got **60.0% of characters right on signers it never saw**
  (10% of phrases exactly right), so it is best for short names.

```bash
kaggle competitions download -c asl-fingerspelling -f train.csv -p data/datasets/asl-fingerspelling
kaggle competitions download -c asl-fingerspelling -f character_to_prediction_index.json -p data/datasets/asl-fingerspelling
kaggle competitions download -c asl-fingerspelling -f train_landmarks/<id>.parquet -p data/datasets/asl-fingerspelling
python scripts/prepare_sign_datasets.py asl-fingerspelling
python scripts/train_fingerspelling.py --epochs 60 --dim 256 --layers 6   # GPU: ~15 min on an RTX 4050
```

  That reader learned from 14 of the competition's 68 training files (12,448
  phrases). The rest of the set, the other 54 training files plus 53
  supplemental files of everyday sentences (about 106,000 more phrases,
  ~160 GB), comes in one file at a time; each is converted and deleted, so
  the disk never holds more than one. The signers held out for testing stay
  held out, and the reader is still scored on the same test phrases:

```bash
python -I scripts/prepare_fs_more.py fetch      # resumable; about 14 minutes a file at 1.8 MB/s
python -I scripts/prepare_fs_more.py pack
python scripts/train_fingerspelling.py --epochs 60 --dim 256 --layers 6 --workers 2 --resume \
  --extra data/datasets/asl-fingerspelling-more.npz --out data/candidates/spelling-more/asl_spelling.onnx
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
python -I scripts/prepare_asl_letters.py        # ASL letters held still: cut from real spelling + photos
python scripts/train_isl_letters.py --language asl
python scripts/evaluate_isl_spelling.py --letters data/candidates/isl_letters_no_kartik.npz --source kartik2112
```

Training uses a CUDA GPU when PyTorch has one (`.venv-gpu`). Long unattended runs are the shell
pipelines in `scripts/overnight/`; finished steps are skipped when re-run.

## Hand-shape model (still hand shapes)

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

## Appendix: first-generation pipeline

The first version of Echo used a per-frame BiLSTM classifier (`echo/models/`) and the reusable
processing classes in `echo/core/`. No live model uses this pipeline, but the classes remain
available and are covered by the test suite.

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
