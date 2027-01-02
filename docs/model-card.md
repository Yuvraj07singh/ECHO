# Model card: Echo sign language models

This card describes the models that power Echo, how they were evaluated, and where they should and
should not be used. It follows the structure proposed in *Model Cards for Model Reporting*
(Mitchell et al., 2019).

## Model details

| Model | File | Task | Architecture |
|---|---|---|---|
| ASL sign model | `asl_signs.onnx` | Isolated ASL signs (2,930 classes) | 1D convolution and Transformer encoder |
| ISL sign model | `isl_signs.onnx` | Isolated ISL signs (314 classes) | Same architecture, initialised from the ASL model |
| Continuous readers | `asl_continuous.onnx`, `isl_continuous.onnx` | Signs in a row, without pauses | Convolution and Transformer encoder, CTC loss |
| ASL fingerspelling reader | `asl_spelling.onnx`, `asl_spelling_lm.json` | Fingerspelled letters | CTC model with a 6-gram character language model and beam search |
| ISL letters | `isl_letters.npz` | Static, mostly two-handed ISL letters | Multilayer perceptron |
| ASL held letters | `asl_letters.npz` | ASL letters a learner holds one by one | Multilayer perceptron |
| Hand shapes | `handshape.npz` | Static hand shapes (numbers, common gestures) | Multilayer perceptron |
| ISL dictionary | `isl_dictionary.npz` | One-shot suggestions across 4,758 ISL words | Nearest neighbour over sign-model embeddings |

- **Input.** Per-frame landmarks from MediaPipe Holistic: 21 points per hand, 11 upper-body points
  and 10 face points (189 values), normalised for body position and scale. Left-handed signing is
  mirrored to the dominant-hand convention.
- **Output.** Class probabilities, and a 256-dimensional embedding used for personal signs.
- **Training framework.** PyTorch, exported to ONNX and served with ONNX Runtime on CPU.
- **Personal signs.** Signs a user teaches are stored as embeddings in that user's browser and matched
  by cosine similarity (threshold 0.80, margin 0.04). They are never added to the shared models.
- **Version.** The models first shipped with Echo 0.4.0. Later releases (0.5.0, 0.6.0) changed the
  application, not the models, so the results below still apply. Each model's `.json` sidecar records
  its training data, licence flags and test results.

## Intended use

- Everyday, low-stakes conversation between a signer and a hearing person: shops, counters,
  classrooms, introductions.
- Learning and practising signs with the sign dictionary.
- Research into sign language recognition for under-resourced languages, ISL in particular.

## Out-of-scope use

- **Replacing a qualified interpreter**, particularly in medical, legal, educational assessment or
  emergency settings, where errors have serious consequences.
- **Identifying or monitoring people.** The models are not designed for, and must not be used for,
  surveillance or biometric identification.
- **Commercial use of non-commercial models.** Models whose sidecar has `"non_commercial": true`
  learned from data licensed for non-commercial use only.

## Training data

| Language | Dataset | Content | Licence |
|---|---|---|---|
| ISL | INCLUDE (AI4Bharat, IIT Madras) | Isolated signs | CC BY 4.0 |
| ISL | ISL-CSLTR | Continuous sentences, 7 signers | CC BY 4.0 |
| ISL | CISLR (IIT Kanpur) | One example per word: 4,758 words in the dictionary, 267 clips of known words in the sign model | AFL-3.0 |
| ISL | ISLRTC government dictionary, BridgeConn dictionary | 605 clips of 291 known words | MIT (re-encoded copy), CC BY-SA 4.0 |
| ISL | ISL-Fingerspelling (WSLP 2025) | Letters cut from 1,308 spelled words | CC BY-NC 4.0, **non-commercial** |
| ASL | Kaggle alphabet photos (ayuraj, grassknoted; danrasband for testing only) | Held letters | CC0, GPL-2.0, CC0 |
| ISL | Kaggle alphabet sets (prasadshet, swaptr, biswajit002, eraakash, kartik2112, priyavshah) | Static letters | MIT, CC BY-SA 4.0, ODbL 1.0, CC0 |
| ISL | iSign | 118,000 sentences (experiments only) | CC BY-NC-SA 4.0, **non-commercial** |
| ASL | PopSign ASL / Google Isolated Sign Language Recognition | Isolated signs | CC BY 4.0 |
| ASL | Google ASL Fingerspelling | Fingerspelled phrases | CC BY 4.0 |
| ASL | ASL Citizen (Microsoft Research) | Isolated signs | **Non-commercial** |
| ASL | WLASL | Isolated signs | **Non-commercial** |
| Both | HaGRID | Static hand shapes | CC BY-SA 4.0 variant |

The ASL sign and continuous models learned from ASL Citizen and WLASL, and the ISL sign and continuous
models are initialised from the ASL model, so all four carry the `non_commercial` flag.

Continuous readers are trained on sentences stitched from isolated sign clips, and for ISL also on
the real sentences of ISL-CSLTR. Training augments every clip to simulate new signers and cameras:
body proportions, camera angle and distance, signing speed and dropped hand detections.

## Evaluation

Every figure below is measured on data held out from training. Where possible, test signers never
appear in training. A new model is installed only if it beats the live model on unseen signers
(`scripts/compare_isl_readers.py`).

| Language | Task | Test set | Result |
|---|---|---|---|
| ISL | Isolated signs (314) | INCLUDE test clips (some signers also appear in training) | 98.3% top-1; 97.4% as a phone held close sees them |
| ISL | Isolated signs, another dataset | 218 CISLR clips of known words that are in no training set (signers not labelled, so some may also appear in training; the clips also helped pick the training epoch) | 39.9% top-1 (31.2% before the two dictionaries joined the training) |
| ISL | Continuous, real signing | 200 ISL-CSLTR videos of unseen signers | 36% of known words recovered; 47% precision |
| ISL | Continuous, stitched sentences | 300 sentences of unseen signers | 80% of sentences fully correct |
| ISL | One-shot dictionary (4,758 words) | CISLR one-shot test | 18% top-1 (published baseline 16.8%) |
| ASL | Isolated signs (2,930) | 26,601 test clips | 70.0% top-1, 88.0% top-5; 66.0% as a phone sees them |
| ASL | Continuous, stitched sentences | 300 sentences of unseen signers | 13% fully correct; 82% precision |
| ASL | Fingerspelling | 800 phrases from 9 unseen signers | 61.3% of characters; 16.4% of phrases exact (59.1%; 13.5% before the added phrases) |
| ASL | Letters held still | 11,246 letters of the 9 unseen signers; 770 photos of other people | 90.7%; 91.3% |
| ISL | Letters in real spelling | One unseen signer of ISL-Fingerspelling | 84.6% (46.7% before real spelling joined the training) |
| Both | Static hand shapes | 169,093 hands of 4,104 unseen people (HaGRID) | 99.2% |

**A correction.** Until 3 January 2027 the CISLR figure here was 43.8% on 441 clips. About half of
those clips turned out to be recordings that are also in a training set, trimmed differently, so the
figure was too high: the same model gets 31.2% on the clips that are not.
`scripts/prepare_isl_more.py repeats` now finds them and `scripts/evaluate_phone.py` leaves them out.

**Everyday words.** When a clip could be several signs, words said often count for more
(`scripts/build_word_prior.py`; counts from FrequencyWords, OpenSubtitles 2018, CC BY-SA 4.0). On
2,478 ASL test clips weighted by how often each word is said, 49.6% are said right and 13.5% wrong,
against 48.7% and 14.6% before. Rare words are a little more often left unsaid.

**The browser build** (the public demo) runs the same models with 8-bit weights
(`scripts/quantize_model.py`: int8 with one scale per block of 32 numbers, turned back into float32
when the model loads), about 30% of the download. Measured on the same held-out data as the
float32 models:

| Model | Test | Float32 | 8-bit weights |
|---|---|---|---|
| ASL signs | 8,000 test clips: as filmed / new person / phone / both | 69.3 / 66.6 / 65.4 / 62.9% | 69.2 / 66.5 / 65.3 / 62.9% |
| ISL signs | 816 INCLUDE test clips: as filmed / new person / phone / both | 98.4 / 97.7 / 98.3 / 97.2% | 98.4 / 97.8 / 98.2 / 97.2% |
| ASL fingerspelling | 400 test phrases: characters right, with the letter model | 57.9% | 57.8% |
| ISL continuous | 1,000 stitched sentences: word error rate / sentences fully right | 6.07% / 80.6% | 6.07% / 80.7% |
| ASL continuous | 1,000 stitched sentences: word error rate / sentences fully right | 54.2% / 16.5% | 54.2% / 16.6% |

## Limitations

- **Continuous signing is much harder than isolated signs.** Stitched-sentence results overstate
  real performance: on real ISL sentence videos the continuous reader recovers about a third of the
  words.
- **New signers.** Accuracy falls for people whose signing differs from the training signers. Teaching
  and correcting signs in the app is the intended remedy.
- **Capture conditions.** Low light, cluttered backgrounds, hands leaving the frame and low frame
  rates reduce accuracy. Tracking below about 15 frames per second costs roughly 5 percentage points.
  Both sign models are trained half the time on clips reframed the way a phone held close sees them
  (head near the top, shoulders cut off, 8 to 24 frames a second); through the live session that
  raised signs said correctly on phone-style replays from 90.2% to 94.1% (ISL) and from 29.1% to 30.3%
  (ASL), at a cost of 0.4 points (ISL) as filmed.
- **Vocabulary gaps.** Signs outside the training vocabulary cannot be recognised except as personal
  signs. Some common words, for example MY and NAME in ASL, are absent from the training data.
- **Grammar.** Sign order is mapped to English with rules and limited facial grammar. Echo does not
  model the full grammar of either sign language.
- **Regional variation.** ISL varies by region. The training data does not cover all variants.

## Ethical considerations

- **Deaf community.** Sign languages are complete languages with their own communities and
  cultures. Echo is a communication aid, and its accuracy is reported plainly so that no one relies
  on it beyond its ability.
- **Privacy.** Video is processed on the device. The server receives landmark coordinates only and
  stores nothing on the public deployment. Personal signs remain in the user's browser.
- **Data.** All training data comes from public datasets released by their creators. Licence terms,
  including non-commercial restrictions, are recorded with each model.

## Recommendations

- Show users the confidence of each prediction and make correction easy, as the app does.
- Evaluate on signers and conditions that match the intended deployment before relying on these
  figures.
- Do not use the non-commercial models in a commercial product.
