# Changelog

All notable changes to Echo are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The phone layout scrolls. Talk was locked to the height of the screen, so a browser or gesture bar
  over its end hid the reply box for good; it is now one page that scrolls, with the camera kept in
  view while it is on and the reply box always within reach. The navigation bar floats clear of the
  phone's own bar, and both of Echo's bars slide away while scrolling down and return on the way up.
  The bar steps aside for the keyboard. "Missed a sign?" and the camera check lie over the camera, so
  the buttons no longer jump. A page returned to with the Back button no longer stays frozen behind
  an open menu, and Status is no longer wider than the screen. tests/test_browser.py checks that every
  app page scrolls and ends above the navigation bar.
- Echo no longer says numbers or letter salad nobody spelled. Outside Spell mode only text that could
  be a word is read as spelling; a resting hand used to come out as "881 2".
- Words people say often win over look-alikes they rarely say (scripts/build_word_prior.py), and a
  word needs 60% confidence instead of 55%. An unsure sign is said after half a second, not 0.8 s.
- The Signs page no longer opens a player nobody asked for when a phone loads the page again, which
  also stopped it from scrolling.
- The ISL sign model's score on CISLR is corrected. About half of the test clips were also in a
  training set, trimmed differently; on the rest the model that was reported at 43.8% gets 31.2%.
  The new one, trained with two more dictionaries, gets 39.9% (98.3% on INCLUDE, was 98.8%).

### Fixed

- Spell mode could stop with an error when a hand was seen for only one or two frames.

### Added

- ASL letters held still, the way learners spell (scripts/prepare_asl_letters.py,
  train_isl_letters.py --language asl): 91% right on people the reader never saw. Spell mode uses it
  when letters are held and the phrase reader when they flow. The ISL letter reader learned from real
  spelling: 84.6% of an unseen signer's letters, was 46.7%.
- More training data. scripts/prepare_fs_more.py fetches the rest of Google ASL Fingerspelling
  (54 more training files and 53 supplemental files, about 106,000 phrases on top of the 12,448 the
  spelling reader learned from) one file at a time, keeping the same signers held out for testing;
  scripts/train_fingerspelling.py takes them with --extra, writes candidates with --out and resumes
  after a crash with --resume. scripts/train_sequence.py --extra-known adds a set's clips only for
  words the model already knows (CISLR: one clip per word from many other ISL signers), and the
  model's credit line now names the extra sets. scripts/evaluate_phone.py --split all scores a set
  the models never trained on. On CISLR's 441 test clips of words it knows, the
  ISL sign model got 31.3% right (98.5% on INCLUDE's own test); trained with 267 CISLR clips, the new
  one gets 43.8% and keeps its INCLUDE score (98.8%). Downloads survive a lost connection: a stalled
  one is stopped after three minutes and resumed, and a failed publish is tried again later. The
  spelling reader trained on the first 8,000 or so added phrases is live: 61.3% of letters right on
  800 phrases by signers it never saw (was 59.1%), 16.4% of phrases exactly right (was 13.5%).
  scripts/full_speed.py stops Windows from running background training on its power-saving cores
  (over three times faster).
- Three more open ISL sources. scripts/fetch_isl_more.py fetches ISLRTC's government dictionary and
  the BridgeConn dictionary (only the clips of words the sign model knows, read straight out of the
  remote archives) and ISL-Fingerspelling, 1,308 spelled words from real signing with every letter
  timed. scripts/prepare_isl_more.py drops dictionary clips that are the same recording as a test
  clip and turns the timed letters into examples for the ISL letter reader, with one signer kept for
  testing. train_sequence.py --extra-repeat shows small sets of new people more often.
  scripts/overnight/more_data.sh runs the downloads and the new trainings unattended, most useful
  first, with the bigger ASL phone model filling every wait for data (it pauses and resumes from its
  last epoch). scripts/install_if_better.py installs a candidate only if it beats the live model on
  the same held-out tests (backing up the old files and restoring them if the test suite fails);
  the queue then republishes the static site and the server build.

- Smaller, kept downloads for the browser build. scripts/quantize_model.py stores model weights as
  8-bit (one scale per block of 32, unpacked once when the model loads, so it runs as fast as
  float32): the ASL sign model goes from 12.6 MB to 3.7 MB, and all five models together from 71 MB
  to 21 MB, with the same accuracy on the held-out tests (see the model card). The build also
  writes gzip copies of the big files (the two WebAssembly runtimes shrink from 15 MB to 4 MB each),
  and web/js/asset-cache.js keeps the tracking and recognition files on the device: the static
  host's one-time download links had made every visit fetch the ~35 MB of tracking files again.

- Echo without a server. Recognition now also runs in the browser (web/js/engine/): a port of the
  live session to JavaScript on ONNX Runtime Web, in a Web Worker, with the same models, thresholds
  and replies as the server. Replayed through both, a 47-second phone recording gives the same state
  on every frame, in ASL and ISL, in normal, fluent and spelling modes; the fingerspelling reader with
  its language model gives the same text on 48 of 48 reads. scripts/build_static.py builds the whole
  site as static files (pages rendered by the real app, API answers saved from the real endpoints,
  3,198 sign demos as float16 files) and publishes it to a free Hugging Face static Space;
  web/js/static-mode.js answers the pages' WebSocket and API requests locally. Models are cached
  in the browser after the first visit, so later visits start in under a second.
- Phone conditions in training and testing: scripts/train_sequence.py --phone reframes training
  clips the way a phone held close sees them (head near the top, shoulders cut off, hands leaving
  the picture, 8 to 24 frames a second); scripts/evaluate_phone.py compares models as filmed, as a
  new person, as a phone sees it, and both; scripts/evaluate_live.py --phone replays test clips
  that way through a live session.
- scripts/replay_landmarks.py replays a recording tracked in the browser through a live session
  and prints what Echo says and when.
- AWS deployment as code: a CloudFormation template (infra/aws/echo.yaml) that runs the public build
  on an EC2 Graviton server behind CloudFront (HTTPS, WebSockets, edge caching), reachable from
  CloudFront only and managed through Systems Manager, with scripts/deploy_aws.py to create, check,
  refresh and delete it.
- Outside-in security check of a deployment (scripts/check_live.py): HTTPS, headers, closed
  endpoints, WebSocket rules, request limits, and the rate limit against forged client-address
  headers. A weekly Live check workflow runs it against the public demo.
- Browser tests in CI: every page opens in headless Chrome at phone and laptop sizes, and fails on
  a script error or horizontal overflow.
- Dependency audit in CI (pip-audit, with a CycloneDX SBOM) and CodeQL code scanning.
- The public demo keeps itself awake: on Render the server requests its own health page every 10
  minutes, so visitors no longer wait half a minute for a stopped service to start. The scheduled
  GitHub workflow, which GitHub ran only every few hours, is now the backup.
- Tracking speed on Translate: the chip over the camera shows frames tracked a second and
  milliseconds per frame on this device (its tooltip, where the time went), instead of the server's
  count of frames it was sent.

### Changed

- The public demo moved to a Hugging Face static Space (https://yuvraj167-echo.static.hf.space), where
  it can't sleep or run out of free hours; the Render server stays as the server version.
- New sign models for both languages, trained half the time on clips reframed the way a phone held
  close sees them. Through the live session, signs said correctly on phone-style replays rose from
  90.2% to 94.1% (ISL) and from 29.1% to 30.3% (ASL); as filmed, ISL moved from 93.0% to 92.7% and
  ASL from 42.1% to 42.2%. Offline, ASL top-1 rose from 69.7% to 70.0% and from 63.6% to 65.4% as a
  phone sees it. Signs taught with the previous models need teaching again (their fingerprints
  belong to the old model).
- The status page, in the static build, shows this browser's own figures and drops the server-only
  ones (sessions, connections, uptime).
- Gentle signing is read. A hand counted as moving only above 2.5 palm lengths a second; people
  signing to a phone held close move at 1 to 1.7, so a real 47-second phone recording produced one
  sign. The threshold is now 1.0 (a still hand's tracking jitter stays under 0.3): the same
  recording reads HELLO, THANK YOU, PLEASE, SORRY in order, and more test clips are read right in
  both languages (ISL as filmed 92.3 to 93.0%, as a phone sees it 88.6 to 90.2%; ASL 41.0 to 42.1%
  and 26.1 to 29.1%).
- HELLO as most people make it, an open palm held up and still for a second, is said. An open hand
  is otherwise still left to the moving-sign model, since many signs start with one.
- THANK YOU needs the fingertips at the mouth measured against the face as well as the hand. Close
  to a phone camera a hand looks far bigger than the face, and a palm held up beside the face was
  read as THANK YOU.
- The public demo keeps itself awake only 07:00 to midnight India time. Awake around the clock it
  needed 744 of Render's 750 free hours a month, deploys used the rest, and Render stopped the site
  at the end of December 2026 until the month turned.
- Phones track several times faster. Holistic ran four models on every frame (body, face, two
  hands) and the hand tracker as well; a phone managed 5-10 frames a second, so signs reached the
  reader as a few jerky snapshots and the drawn hand trailed the real one. Phones now run the hand
  tracker in one background thread and the light body and face trackers in another, side by side,
  with the face read every other frame. On one CPU the same frames go from 2 to 24 a second. The
  body model is the one inside Holistic and the face points match it, so the recognition models
  see the same numbers. Computers keep Holistic.
- Talk on a phone is one screen that fits: the camera as tall as the conversation can spare, one
  row of tools (icon over a one-word label, never cut off or scrolling sideways), and the
  conversation filling the rest with the reply box always above the navigation bar. It had been
  pushed behind the navigation bar on some phones.
- Translate on a phone: the tools are the same single row, and the "Speak aloud" switch no longer
  overlaps the buttons. Over the camera, only live, hands and speed; which tracker runs shows only
  while it loads or if it fails.
- A portrait camera in a wider box keeps more of the bottom of the picture, where the hands sign;
  the hand overlay follows the crop.
- English is no longer shown as a translation. When the translation service doesn't answer, the
  translator marks the English as "not translated yet", Talk says so under the sentence, and the
  English is spoken with an English voice.
- Health checks have their own rate allowance instead of none.
- The public server's package versions are generated from requirements.txt, the single place pins
  live. Lint and type checks target Python 3.13, the version Echo requires.

### Fixed

- Hands in plain view were missed when the arms were out of the picture (sitting close, a phone held
  near): the hand tracker was asked only when the body tracker placed a wrist in view. It is now
  asked whenever a hand is missing.
- One hand was sometimes drawn and read as two: the same hand found by both trackers, or put in
  both the left and right slots, is now recognised as one by comparing all 21 points, not only the
  wrist. On recorded one-handed signs, frames showing a second, phantom hand fell from up to 53% to
  0%.
- A curled hand (a C or an O) was sometimes read as two: the palm detector found a small second hand
  in its fingers. A much smaller hand lying mostly inside another is now treated as part of it.
- On Android phones the hand tracker runs on the CPU. There, MediaPipe's GPU mode starts without
  error but misses hands: a phone recording showed hands in plain view going untracked that the same
  frames track on a computer. Body and face tracking stay on the GPU. `?hands=gpu` or `?hands=cpu`
  on a camera page overrides the choice, and the tracking badge names it ("GPU · hands CPU").
- "Hands too low: move back a little" no longer shows while one hand signs and the other rests
  below the picture; it shows when a hand touches the bottom edge, or no hand is in view and a
  wrist is below it.

### Security

- Every WebSocket on a public server requires an `Origin` header from Echo's own pages; before,
  only the translation socket did.
- Dependencies updated: FastAPI 0.168.4, Uvicorn 0.58.0, python-multipart 0.0.37, PyYAML 6.0.5,
  Anthropic SDK 2.24.0; CI uses actions/checkout and actions/setup-python v7.

## [0.6.0] - 2026-12-25

### Added

- Landing and About pages designed for phones, not scaled down: a menu button with a full-screen
  menu (also on tablets, where the links were hidden), and a section bar on About that follows
  the reader.
- Design note on how Echo differs on phones and laptops (docs/phone-design.md).

### Changed

- Phone type scale: headlines at about half their laptop size, app page titles at 26px.
- Landing page on phones: the three numbers as compact rows, the language cards side by side,
  the steps and features as swipeable cards, the trust figures in a 2 × 2 grid and the footer
  links in two columns. The page is a quarter shorter.
- Translate and Status on phones: smaller result and figure sizes; empty space removed from the
  result card.

## [0.5.0] - 2026-12-25

### Added

- Phone app shell: a bottom navigation bar with icons, a "More" sheet for less-used pages, and a
  single-row top bar showing the page title.
- Bottom sheets on phones for settings, speech options, the "More" menu and the sign player, with
  drag-to-dismiss, focus trapping and Escape to close.
- Switch between the front and back cameras in Talk, so the hearing person can hold the phone and
  point it at the signer.
- The screen stays awake while the camera runs.
- "Install Echo" in the phone menu, with instructions for iOS.

### Changed

- Talk on a phone fills one screen without page scrolling: camera on top, conversation below, reply
  box above the navigation bar. Speech options move into a sheet opened from the top bar.
- Landscape phones show the camera and the conversation side by side.
- The sign dictionary loads signs in pages instead of all 2,930 at once; on phones the list is a
  two-column grid with sticky search, and the player opens as a sheet.
- The status page shows two figures per row on phones.
- The landing and About pages use phone-scale type and spacing, with a solid navigation bar.
- Text inputs use 16px type on phones so iOS does not zoom in, and touch targets are at least 44px.
- Talk's tools have icons.

## [0.4.0] - 2026-12-25

### Added

- Teach Echo: a user signs a new word three times and Echo recognises it from then on. Personal signs
  are stored as embeddings in the user's browser.
- Tap to correct: when a sign is misread, choosing the right word fixes the transcript and teaches the
  user's own version of the sign.
- Spell mode: fingerspelled letters appear as they are signed, and the word is spoken when the hands
  come down.
- Camera check: a live checklist for framing, lighting and tracking speed on first use.
- Installable progressive web app with an offline page and home-screen shortcuts.
- Quick phrases in the listener's language, typed speech for the signer, and transcript export.
- Landing page sections on the need for Echo, personalisation and measured accuracy.
- Model card, deployment guide, contributing guide, security policy, code of conduct and citation
  metadata.
- Continuous integration: lint, format and the full test suite on every push.

### Changed

- Hand tracking runs in a Web Worker, which keeps scrolling smooth on phones.
- White text on accent-coloured controls now meets WCAG AA contrast.
- The status page reports the sign models that are actually serving.
- Code formatted with Ruff; tests that need trained models skip cleanly when the models are absent.

## [0.3.0] - 2026-12-24

### Added

- Public deployment on Render at <https://echo-sign.onrender.com>.
- Phone layout with a bottom tab bar, and CPU fallback for hand tracking on devices without GPU
  support.

### Changed

- Per-visitor limits are keyed on the address reported by Cloudflare.
- Continuous ("fluent") signing is opt-in, because isolated signs are recognised more accurately
  without it.

## [0.2.0] - 2026-12-19

### Added

- Fingerspelling decoded with beam search and a 6-gram character language model.
- Public-server protection: per-visitor rate limits, session budgets and a strict Content Security
  Policy.
- Support for averaged readers and sign-level context. Both were evaluated and neither met the bar
  for installation.

### Changed

- Numerical libraries use a single thread, which cuts server CPU per frame by a factor of five.

## [0.1.0] - 2026-12-16

### Added

- First public release: real-time ASL and ISL recognition in the browser, with speech output,
  translation, live captions, facial grammar and a sign dictionary.

[0.6.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Yuvraj07singh/ECHO/releases/tag/v0.1.0
