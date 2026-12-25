# Echo API reference

## Web Pages

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Product landing page |
| `GET` | `/talk` | Two-way conversation: signs → speech, speech → live captions |
| `GET` | `/translator` | Real-time webcam sign translation UI |
| `GET` | `/contribute` | Record signs for the community dataset (old `/teach`, `/collector` redirect here) |
| `GET` | `/review` | Review queue for contributions (needs `ECHO_ADMIN_TOKEN`) |
| `GET` | `/status` | Live server status (old `/dashboard` redirects here) |
| `GET` | `/signs` | Sign dictionary: every sign replayed by a real signer, with a *try it* mode |
| `GET` | `/about` | Accuracy (read live from the models' test results), privacy and dataset credits |
| `GET` | `/api/signs?lang=asl` | Vocabulary for a sign language (`asl` or `isl`) |
| `GET` | `/api/ready` | Readiness probe (503 when not ready) |
| `GET` | `/manifest.webmanifest` | Web app manifest (install to the home screen) |
| `GET` | `/sw.js` | Service worker: offline page for navigations |

## REST Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Health status, pipeline readiness, demo mode flag |
| `GET` | `/api/config` | Model, camera, translation, and landmark config |
| `GET` | `/api/languages` | Supported sign languages (`asl`, `isl`) and target languages |
| `GET` | `/api/stats` | Live FPS, average latency, prediction count, GPU device, training history |
| `GET` | `/api/signs` | List of active sign vocabulary labels |
| `GET` | `/api/dictionary?lang=asl` | Every sign Echo knows, how it is recognised, and dataset credit |
| `GET` | `/api/dictionary/demo` | Landmark replay of one sign for the dictionary page |
| `POST` | `/api/settings` | Update `target_language`, `confidence_threshold`, `sign_language` |
| `POST` | `/api/tts` | Synthesize speech audio (`audio/mpeg` or `audio/wav`) for `{text, lang}`; max 500 characters, rate-limited per visitor (429) |
| `GET` | `/api/collector/samples` | List recorded custom samples and per-label counts |
| `GET` | `/api/collector/export` | Download `.zip` archive of collected `.npy` + `.json` files |
| `POST` | `/api/collector/reload` | Reload custom signs from disk |
| `POST` | `/api/personal/adapt` | Start "Learn my signing" (fine-tune the reader on this person; admin-only when review is required) |
| `GET` | `/api/personal/adapt` | Progress of personal fine-tuning |
| `GET` | `/api/community/stats` | Shared recordings per language, signs, credited contributors, pending count |
| `GET` | `/api/community/dataset?lang=isl` | Zip of approved, shared recordings (`samples/`, `metadata.jsonl`, README; CC BY 4.0) |
| `GET` | `/api/review/pending` | Pending contributions — `Authorization: Bearer <ECHO_ADMIN_TOKEN>` |
| `GET` | `/api/review/{id}/preview` | Hand points of a pending recording (admin) |
| `POST` | `/api/review/{id}/approve` | Publish a contribution; it goes live immediately (admin) |
| `POST` | `/api/review/{id}/reject` | Delete a contribution (admin) |

## WebSocket Endpoints

### `/ws/translate`
- **Client → Server (preferred — tracking in the browser):**
  ```json
  {"landmarks": [/* 189 numbers: left hand 63, right hand 63, pose 33, face 30 */], "seq": 42}
  ```
  The reply echoes `seq` and omits `landmarks`.
- **Client → Server (fallback — server-side tracking, capped by `max_server_tracking`):**
  a binary JPEG message, or
  ```json
  {
    "frame": "<base64-jpeg>",
    "sign_language": "asl",
    "target_languages": ["hi", "es", "fr"],
    "confidence_threshold": 0.6
  }
  ```
  Settings can also be sent on their own, e.g. `{"sign_language": "isl", "fluent": true, "video_aspect": 0.5625}`
  (`fluent` turns on the continuous reader: signs in a row without pauses).
  Or `{"simulate": true}` to test predictions without a camera.
- **Spell mode:** `{"spell": true}` reads fingerspelling only. While the hands are up, replies carry
  `"spelling": {"text": "YUV", "final": false}`; when the hands come down, the word is committed with
  `"final": true`.
- **Personal signs** (stored in the browser, re-sent on every connection):
  - `{"personal": [{"label", "language", "model", "embeddings": [[256 numbers], ...], "known"}]}`
    loads saved signs; the reply is `{"type": "personal", "loaded": n, "skipped": n}`.
  - `{"teach": {"action": "start", "label": "Yuvraj"}}` begins a take; landmark frames then reply
    `{"teaching": true, "frames": n, "landmarks_found": bool}`. `"stop"` ends the take and replies
    `{"type": "teach", "status": "recording" | "done" | "no_sign", "examples": n, "embedding": [...]}`.
    `"cancel"` discards it, and `"forget"` removes a label.
  - `{"teach": {"action": "correct", "label": "thank_you", "wrong": "hello"}}` fixes the last word of
    the sentence and teaches this signer's version from the last clip (`"corrected": true`).
- **Server → Client:**
  ```json
  {
    "landmarks_found": true,
    "sign": "hello",
    "confidence": 0.94,
    "top_k": [{"label": "hello", "confidence": 0.94}],
    "translation": {"hi": "नमस्ते", "es": "Hola"},
    "landmarks": [{"x": 0.51, "y": 0.42}],
    "fps": 24.8,
    "demo_mode": false
  }
  ```
  `"commit": true` appears exactly once per recognised sign: speak only those replies. Finished
  sentences arrive as `"sentence": {"id", "text", "question", "mood"}`. In `"translation"`, a
  language whose translation isn't available yet (still being fetched, or the translation services
  failed) is an empty string, never the English text.
- **Errors:** every frame receives exactly one reply, either a prediction or `{"error": "<code>"}`.
  Connection-level codes are `too_many_sessions` (per-visitor session cap), `daily_limit` (daily
  minutes used), `too_many_connections` (reconnecting too often), `server_busy` (all sessions in use;
  retry with backoff) and `slow_down` (more messages per second than a camera sends). Message-level
  codes include `invalid_message`, `invalid_landmarks`, `message_too_large` and `processing_failed`.

### `/ws/collect` (contributions, when `ECHO_ENABLE_COLLECTOR` is on)
- `{"command": "start", "label": "पानी", "language": "isl", "consent": true, "contributor": "Asha"}`
  — `consent` shares the recording in the open dataset (required when `review_required`);
  `contributor` (optional) is the credit name.
- `{"command": "frame", "landmarks": [189 numbers]}` (or `{"command": "frame", "frame": "<base64 jpeg>"}`)
- `{"command": "stop"}` → `{"status": "stopped", "saved": true, "pending_review": true}`;
  `saved: false` with `"reason": "no_hands"` when fewer than 8 frames showed a hand.
- Errors: `invalid_label`, `consent_required`, `rate_limited`, `review_queue_full`, `collector_disabled`.
