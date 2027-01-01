# Echo: system architecture

Echo turns sign language (ASL and ISL) into text and speech in real time, and speech into captions.
This page describes the system as it runs today.

## 1. Data flow

```
Browser                                   Server (FastAPI)
───────                                   ────────────────
webcam
  └─ MediaPipe (WebAssembly, Web Workers)
       189 numbers per frame:             /ws/translate  (one session per visitor)
       2 hands × 21 points × 3              ├─ hand-shape model ─────┐
       11 upper-body points × 3             ├─ sign model ───────────┤
       10 face points × 3                   ├─ continuous reader ────┼─ sentence builder ─ translation ─┐
       + 18 face-expression scores ──────►  └─ fingerspelling ──────┘   (+ face grammar)   + speech   │
                                                                                                     │
  ◄────────────────────────── words, sentences, translations, audio ─────────────────────────────────┘
```

Tracking runs in background threads (`web/js/track-worker.js`, `web/js/tracker-build.js`), so the
page itself never waits for it:

- **Computers:** one thread runs MediaPipe Holistic (body, face and hands in one model, GPU when
  available), plus the hand landmarker for any hand Holistic misses.
- **Phones and tablets:** two threads side by side. One runs the hand landmarker on every frame
  (on the CPU on Android, where the GPU mode misses hands). The other runs the light pose landmarker
  and the face landmarker (face every other frame) on the GPU and hands its latest answer to the
  hands thread. Holistic ran four models a frame and tracked at 5-10 frames a second on a phone; on
  the same frames on one CPU the split runs 12 times as many frames (2 → 24 per second). The light
  pose model is the one inside Holistic (shoulders agree to 1-2% of shoulder width) and the face
  points and expression scores match to within 2% of the eye distance and 0.02, so the
  recognition models see the same numbers.
- `?track=split|holistic`, `?par=0` (one thread) and `?gpu=0` (CPU only) on a camera page override
  the choice for testing; the Translate speed chip shows frames tracked a second and milliseconds
  per frame, and its tooltip where the time went.

Video never leaves the browser. On the public server, server-side tracking is switched off
(`ECHO_MAX_SERVER_TRACKING=0`). On a private server, a browser that can't run MediaPipe can send small
camera frames instead, which are tracked server-side (`echo/core/landmark_extractor.py`).

### Recognition in the browser (the static build)

`web/js/engine/` is the live session (section 2) in JavaScript: features (`features.js`), the
hand-shape and ISL letter networks (`handshape.js`, `gesture.js`), the sign, fingerspelling and fluent
readers on ONNX Runtime Web with the n-gram beam search (`readers.js`), expressions and sentences
(`language.js`), taught signs (`personal.js`) and `TranslationSession` itself (`session.js`). Each file
names the Python module it ports and keeps its constants. `engine-worker.js` runs it in a Web
Worker and answers the same messages as `/ws/translate`; `web/js/static-mode.js` hands a page's
`/ws/translate` socket and `/api/*` requests to it, so the pages are unchanged.

`scripts/build_static.py` starts the real app in-process and saves its pages and API answers as files
(`deploy/static/`), renames model files by content hash so browsers can keep them, and converts the
`.npz` networks to JSON plus float32 binaries. The result needs no server: video, hand positions and
recognition all stay on the device; only words go out, for translation (MyMemory).

Parity is checked by replay: the same recording through `scripts/replay_landmarks.py` and through the
worker, with the recording's clock, must give the same segmenter, hold and span state on every frame.

Downloads are what a first visit waits for, so the build keeps them small:

- **8-bit weights.** `scripts/quantize_model.py` stores every weight matrix as int8 with one scale
  per block of 32 numbers, behind a `DequantizeLinear` node (ONNX opset 21): about 30% of the
  float32 size. The engine loads models with `session.disable_quant_qdq`, so ONNX Runtime turns the
  weights back into float32 constants once, at load, and the models run as fast as before. The
  server keeps the float32 models.
- **Compressed copies.** Static hosts send files as they are. The build writes a gzip copy next
  to each big file (`.wasm`, `.task`, `.onnx`); `web/js/asset-cache.js` fetches it and unpacks it
  with `DecompressionStream`. The runtimes shrink to about a quarter.
- **Kept on the device.** A Hugging Face static Space serves big files through a one-time download
  link marked `no-store`, so the browser's own cache never reuses them. `asset-cache.js` keeps them
  in Cache Storage under Echo's own address (which includes the release, `?v=`, or a content
  hash), prunes older versions, and uses a Web Lock per file, so that a page prefetching a file and
  two tracking threads starting together download it once. MediaPipe gets its models as buffers
  and its WebAssembly as a `blob:` address, which is why `connect-src` allows `blob:`.

## 2. Recognition (`echo/pipeline/`)

| Component | File | What it does |
|---|---|---|
| Real-time session | `realtime.py` | One `TranslationSession` per WebSocket. Routes every frame to the models below and decides what to say. |
| Hand-shape model | `handshape.py` | MLP on normalised hand points (trained on HaGRID) for still signs such as thumbs up, I love you and numbers. Has a `none` class so ordinary hands stay quiet. |
| Sign model | `sequence.py` | One sign at a time. A movement detector finds where a sign starts and ends; the clip becomes a fixed 32-frame feature sequence. |
| Continuous reader | `continuous.py` | Signs in a row with no pauses. Reads the last 150 frames (5 s) with a CTC model and says each word once it has seen about 0.45 s past it. Uses a sign-context model if `<lang>_continuous_lm.json` is installed (none is, by default). |
| Fingerspelling | `spelling.py`, `letters.py`, `ctc_lm.py` | ASL: a CTC character reader trained on whole spelled phrases, decoded with beam search and a 6-gram letter model (only when the hands show 2+ letters, so context never invents a word). ISL: still letter shapes. |
| Sentences | `sentences.py` | Puts sign order into English ("YOUR NAME WHAT" → "What is your name?"). Optional Claude rewriting, off by default (`ECHO_AI_SENTENCES=1`). |
| Face | `expression.py` | Raised brows mean a yes/no question, furrowed brows a *wh*-question. Read relative to each person's resting face. |
| Personal | `personal.py` | Optional per-person calibration and fine-tuning ("Learn my signing", admin-only on public servers). `SessionSigns`: **Teach Echo**, a visitor's own signs for one live session (nearest neighbour on the sign model's 256-d embedding; cosine ≥ 0.80, 2+ takes). The browser keeps the embeddings in `localStorage` and re-sends them on connect (`{"personal": [...]}`); a take is recorded with `{"teach": {"action": "start"/"stop"}}`. Entries from another model version (`model_key`) are skipped. |

### Features
`clip_features()` (`sequence.py`) turns the raw `(T, 189)` frames into model features:
- corrects for the video's aspect ratio;
- picks the dominant hand;
- normalises positions to the body (shoulder centre and width) and each hand to its own size;
- adds velocities.

The result is 422 numbers per frame.

### Models
All recognisers share one design, trained in PyTorch and exported to ONNX for inference:

```
Linear → LayerNorm → GELU
→ 2 × [depthwise Conv1d(k=5) + pointwise Conv1d + GELU]  (local motion)
→ Transformer encoder (4 heads, pre-norm)                  (whole-sign context)
→ classification head (sign model) or per-frame CTC head (continuous / spelling)
```

| Model | Size | Trained on |
|---|---|---|
| ASL signs | dim 256 × 4 layers, 2,930 signs | PopSign / Google ISLR, ASL Citizen, WLASL, fingerspelling windows (`asl-big`) |
| ISL signs | dim 256 × 4 layers, 314 signs | INCLUDE (two trackers) + Kaggle ISL sets; started from the ASL model |
| ASL continuous | dim 256 × 6 layers, CTC | sentences stitched from `asl-big` clips |
| ISL continuous | dim 256 × 6 layers, CTC | stitched INCLUDE sentences + real ISL-CSLTR sentences; started from the ASL reader |

Augmentation simulates new people and cameras: scale, rotation, shift, speed changes, dropped hands and
co-articulation between stitched signs.

### Choosing what to install
Training scripts write candidates to `data/candidates/`. A candidate replaces the live model only if it does
better on held-out signers:
- `scripts/compare_isl_readers.py`: real ISL-CSLTR sentence videos from unseen signers;
- `scripts/evaluate_continuous.py`: streaming, frame-by-frame reading, exactly as the app runs.

The previous model is backed up first. Each model's `.json` stores its test results and licence flags, and
the `/about` page reads them live.

## 3. Translation and speech (`echo/translation/`)

- **Translation:** offline phrasebook first, then Google Translate, then MyMemory. A service that fails is
  paused for 60 s. From MyMemory, only translations of the exact sentence are accepted; if nothing safe is
  found, the English is shown.
- **Speech:** the browser's own voices; Google text-to-speech (`/api/tts`, rate-limited per visitor) if the
  device has no voice for a language.

## 4. Server (`echo/api/`)

- `app.py`: configuration (YAML + `ECHO_*` environment variables), CORS, security headers, startup.
- `routes.py`: pages and REST endpoints. `about.py` builds the About page from model metadata.
- `websocket_handler.py`: `/ws/translate` (recognition) and `/ws/collect` (contributions).

Safety limits (always on):
- maximum sessions per process;
- 60 s idle timeout;
- frame-size limit and WebSocket origin check;
- admin token for review and personal training;
- per-IP limits for contributions and speech;
- a Content-Security-Policy that runs only Echo's own scripts (the pages' inline notes are allowed by
  hash), plus `X-Frame-Options`, `nosniff`, and the cross-origin opener and resource policies.

Abuse protection on a public server (`ECHO_PUBLIC=1`, `protection.py`, `PUBLIC_LIMITS` in `app.py`):
- the visitor's address is one a caller can't forge: on Render `CF-Connecting-IP`
  (`ECHO_CLIENT_IP_HEADER`; Cloudflare refuses requests that try to set it), elsewhere the entry the
  host's proxy appended to `X-Forwarded-For` (`ECHO_PROXY_HOPS=1`); IPv6 counts per /64;
- per visitor: 120 page/API requests and 600 static files a minute, 6 dataset downloads a minute,
  20 live-session connections a minute, 2 live sessions at once, 70 messages a second per
  session (a camera sends at most 60), 60 live minutes a day;
- for everyone: `ECHO_DAILY_MINUTES` caps live minutes a day, which caps a cloud bill;
- request bodies up to 64 KB (a `Content-Length` is required), live-connection messages up to 96 KB;
- live sessions only from a browser page on the same site (Origin required);
- no API docs (`/docs`, `/openapi.json`), no `server` header, HSTS;
- the limiters forget the oldest callers first, so a flood of new addresses can't fill memory.
The counters live in memory: a restarted server starts again, which is why the cloud deployment also
has a billing off-switch.

Public settings (built by `scripts/build_space.py`; Render's free tier by default, `--target hf` for a
Hugging Face Space):
- contributions, recording and AI rewriting off;
- browser-only tracking;
- at most 4 visitors at once on Render (512 MB of memory);
- on Hugging Face, framing allowed only from huggingface.co.

## 5. Training data pipeline (`scripts/`)

- `extract_video_dataset.py`: reads video zips in place (including split archives), runs MediaPipe Holistic on
  every second frame across a process pool, and packs the landmarks into memory-mapped `.npz`/`.npy` datasets.
- `train_sequence.py`, `train_continuous.py`, `train_fingerspelling.py`, `train_handshape.py`: training.
  bf16 mixed precision on the GPU; `--init` transfer learning reuses matching weights from another model.
  The continuous trainer uses a torch-free multiprocess loader.
- `scripts/overnight/`: unattended pipelines that train, compare and install models, safe to re-run.

See [training.md](training.md) for every dataset, experiment and result.
