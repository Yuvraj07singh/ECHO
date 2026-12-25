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
- **WebSocket origin.** On a public server every socket must come from one of Echo's own pages;
  connections from other websites, or without an `Origin` header, are refused.
- **Supply chain.** Exact versions are pinned in `requirements.txt` (the public server's pins are
  generated from it). CI audits them against the PyPI advisory database with `pip-audit` and keeps
  a CycloneDX SBOM; CodeQL scans the Python, JavaScript and workflow code; Dependabot proposes
  updates.

## Verification

`scripts/check_live.py` checks a deployment from the outside: HTTPS and the HTTP redirect, security
headers, API documentation switched off, admin and contribution endpoints closed, the request-size
limit, the WebSocket origin rule and message-size limit, and the rate limit against forged
client-address headers (`X-Forwarded-For`, `CF-Connecting-IP`, `True-Client-IP`, `X-Real-IP`,
`Forwarded`). The **Live check** workflow runs it every week and on demand.

Latest result, 25 December 2026, against <https://echo-sign.onrender.com>: all 26 checks passed.
Render's edge refuses any request that sets `CF-Connecting-IP` itself (HTTP 403), so the header the
server trusts there cannot be forged.

These are automated checks of specific controls, not a penetration test or a certification.

## Known limitations

- **Limits live in memory.** Rate limits, session caps and daily quotas are counted per process: a
  restart resets them and they are not shared between instances. The public demo runs one instance.
  A deployment with several instances needs a shared store or limits enforced at the edge.
- **The visitor's address depends on the host.** `ECHO_CLIENT_IP_HEADER` must name a header the edge
  sets and visitors cannot (Render: `CF-Connecting-IP`); behind CloudFront, Echo uses the last
  `X-Forwarded-For` entry instead. Check every new host with `scripts/check_live.py`.
- **Health endpoints are public.** They return the feature flags Echo's pages read and the session
  counts the Status page shows; no secrets or visitor data.
- **Origin is not authentication.** The review routes need a bearer token (`ECHO_ADMIN_TOKEN`,
  compared in constant time); when it isn't set, as on the public demo, they are switched off (404).
