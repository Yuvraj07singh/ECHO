# Changelog

All notable changes to Echo are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.4.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Yuvraj07singh/ECHO/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Yuvraj07singh/ECHO/releases/tag/v0.1.0
