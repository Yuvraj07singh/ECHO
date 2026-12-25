# Security policy

## Supported versions

Security fixes are applied to the `main` branch and deployed to the public demo at
<https://echo-sign.onrender.com>. Older versions are not maintained.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:

1. Open the repository's **Security** tab.
2. Select **Report a vulnerability**.
3. Describe the issue, how to reproduce it, and its impact.

Do not open a public issue or pull request for a vulnerability. You can expect an acknowledgement
within seven days. Once a fix is deployed, the report can be disclosed, with credit if you wish.

## Scope

In scope:

- The Echo server (`echo/`), its HTTP and WebSocket APIs, and the web application (`web/`).
- The public deployment, including bypasses of its rate limits, session caps or Content Security
  Policy.
- Any way to make the server store or expose another visitor's data.

Out of scope:

- Volumetric denial-of-service attacks against the hosting provider.
- Reports from automated scanners without a demonstrated impact.
- Vulnerabilities in third-party dependencies that do not affect Echo. Please report those upstream.

## Security design

- **Video stays on the device.** Hand tracking runs in the browser, and the public server rejects
  camera frames (`ECHO_MAX_SERVER_TRACKING=0`). Only landmark coordinates are transmitted.
- **No stored user data on the public server.** There are no accounts, and recordings are disabled.
  Personal signs are kept as embeddings in the visitor's own browser.
- **Abuse limits.** Per-visitor token-bucket rate limits on HTTP requests, live-session connections
  and messages; per-visitor session and daily-minute caps; request and message size limits. See
  [docs/deployment.md](docs/deployment.md#public-server-hardening).
- **Browser hardening.** A strict Content Security Policy allows only Echo's own scripts, with inline
  scripts pinned by hash. Responses also carry HSTS, `X-Frame-Options`, `X-Content-Type-Options`,
  `Referrer-Policy` and `Permissions-Policy` headers.
- **Safe data loading.** Untrusted pickles are loaded through a restricted unpickler
  (`echo/data/safe_pickle.py`).
