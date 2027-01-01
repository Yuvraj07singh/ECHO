# Deployment

This guide covers running Echo as a service: hosting options, configuration, and the settings that
harden a public deployment.

## How Echo serves users

Hand tracking runs in each visitor's browser (MediaPipe, WebAssembly). The browser sends
about 190 numbers per frame over a WebSocket, and recognising them costs about 5 ms of server CPU, so
one process serves many conversations. Each WebSocket gets its own isolated session, with its own
buffers, settings and personal signs.

Sessions live in process memory. Run **one worker per container** and scale by adding containers
behind a load balancer that supports WebSockets. Sticky routing is not required, because each socket
is self-contained.

## Hosting options

### Static site (the public demo, no server)

Recognition can also run entirely in the browser (see
[architecture](architecture.md#recognition-in-the-browser-the-static-build)), so the whole site can be
served as static files, free and without a server that can sleep or run out of hours.

```bash
python scripts/build_static.py                              # build deploy/static/
python scripts/build_static.py --publish <user>/<space>     # build and upload to a Hugging Face static Space
python scripts/build_static.py --full-precision             # float32 models instead of 8-bit weights
```

Static Spaces are free on every Hugging Face account and serve `/talk` from `talk.html`, so the pages'
links work unchanged. The build is about 170 MB. A first visit to Talk downloads about 28 MB on a
computer (the tracker and its models, the recognition runtime and one language's sign model;
25 MB on a phone, whose tracker is split into lighter models), compressed, with 8-bit model weights;
the fingerspelling and fluent readers follow in the background. Everything is kept on the device
(`web/js/asset-cache.js`), so a later visit downloads nothing and tracking is ready about two
seconds after Start. Without a server there is no server-side tracking, no contributions and no
review queue; those pages and buttons are hidden. Any static host works (GitHub Pages, Netlify, S3), provided it resolves `/talk` to
`talk.html`.

### Docker Compose (self-hosted)

```bash
export ECHO_ADMIN_TOKEN=$(openssl rand -hex 24)
docker compose -f docker/docker-compose.yml up --build -d
curl http://localhost:8000/api/ready      # 200 when the server can accept sessions
```

The Compose file mounts `models/` read-only, and `data/` and `logs/` as volumes. Terminate TLS at a
reverse proxy such as nginx or Caddy: browsers only allow camera and microphone access over HTTPS or
on `localhost`.

### Render (the server version)

The server version of the demo runs on Render's free plan as a single Docker web service.

1. `python scripts/build_space.py` assembles a self-contained build (code, models, Dockerfile and
   `render.yaml`) in `deploy/render/`, with public-server settings baked in.
2. Inside `deploy/render/`, commit and push to the repository's `deploy` branch.
3. Render builds and deploys automatically from that branch.

Render sits behind Cloudflare, so the build sets `ECHO_CLIENT_IP_HEADER=cf-connecting-ip` to identify
visitors for rate limiting.

Render's free plan stops a service after 15 minutes without a request, and the next visitor waits
half a minute or more while it starts. The server therefore requests its own health page every 10
minutes (`echo/api/keepawake.py`), at the public address Render gives it in `RENDER_EXTERNAL_URL`.
The request goes out and back in through Render's front door, so it counts as a visit.

It does this only in the daytime: 07:00 to midnight India time, about 530 of the 750 free
instance-hours a month. Awake around the clock, one service needs 744 hours in a 31-day month, and
deploys (the old and new copies overlap for a while) used up the rest: in December 2026 Render
stopped the site until the month turned. At night the service sleeps and the first visitor waits for
it to start. `ECHO_KEEP_AWAKE_HOURS` (for example `8-23`, or `0-24` for always) and
`ECHO_KEEP_AWAKE_UTC_OFFSET` change the window; `ECHO_KEEP_AWAKE=0` turns keeping awake off. The
*Keep demo awake* workflow wakes the service in the morning and is a backup during the day; GitHub
runs its 10-minute schedule only every few hours, so it can't keep the service up alone.

### AWS (EC2 behind CloudFront)

[`infra/aws/echo.yaml`](../infra/aws/echo.yaml) is a CloudFormation template that runs the same
`deploy` branch image on AWS. It creates:

| Resource | Role |
|---|---|
| EC2 `t4g.small` (Graviton, 2 GiB) | Builds and runs the `deploy` branch's Dockerfile, and checks the branch for a new build every 10 minutes |
| Elastic IP | A fixed address for CloudFront to reach |
| Security group | Port 80 from CloudFront's origin-facing prefix list only. There is no SSH port |
| IAM role | Systems Manager access, so maintenance commands run without SSH |
| CloudFront distribution | HTTPS on a `*.cloudfront.net` address, WebSockets, and edge caching of `/static/*` |

The server also requires IMDSv2 with a hop limit of 1 (the container can't read the server's role
credentials), uses standard CPU credits (a busy server slows down rather than incurring charges),
encrypts its disk, and installs operating-system security updates weekly.

```bash
aws login                                   # browser sign-in, no access keys
python scripts/deploy_aws.py up             # create or update the stack (ap-south-1 by default)
python scripts/deploy_aws.py status         # address, server state and health
python scripts/deploy_aws.py refresh        # pull the deploy branch now instead of waiting
python scripts/deploy_aws.py logs           # bootstrap and server logs, through Systems Manager
python scripts/deploy_aws.py down           # delete everything the stack created
```

The first `up` takes 5 to 15 minutes for CloudFront, and the new server then needs about 5 minutes to
build the image. Publishing a build to the `deploy` branch updates Render and AWS alike.

CloudFront appends the visitor's address to `X-Forwarded-For`, so the server runs with
`ECHO_PROXY_HOPS=1` and an empty `ECHO_CLIENT_IP_HEADER`: a `CF-Connecting-IP` header would come
straight from the visitor here, so it is not trusted.

**Cost.** On the AWS free plan, the instance, its public IPv4 address and the disk are paid from the
plan's credits (about $13 a month in ap-south-1); CloudFront's always-free allowance covers the traffic.
A free-plan account is never charged, but the plan ends after six months: before then, either delete
the stack or upgrade the account.

## Public-server hardening

Set `ECHO_PUBLIC=1` on any server reachable from the internet. It enables the limits below and hides
the interactive API documentation.

| Limit | Public value | Purpose |
|---|---|---|
| `http_per_minute` | 120 | Page and API requests per visitor |
| `static_per_minute` | 600 | Script, style and model files per visitor |
| `heavy_per_minute` | 6 | Dataset downloads per visitor |
| `max_body_bytes` | 64 KB | Largest accepted request body |
| `max_frame_bytes` | 64 KB | Largest accepted WebSocket message |
| `ws_connects_per_minute` | 20 | Live-session connections per visitor |
| `sessions_per_ip` | 2 | Live sessions open at once per visitor |
| `frames_per_second` | 70 | Messages per live session |
| `daily_minutes_per_ip` | 60 | Live-session minutes per visitor per day |

In addition, every response carries a strict Content Security Policy (only Echo's own scripts may
run), HSTS, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` and `Permissions-Policy`
headers, and every WebSocket must come from one of Echo's own pages (a connection without an
`Origin` header is refused).

Checklist for a public deployment:

- Set `ECHO_PUBLIC=1` and identify visitors correctly: either `ECHO_CLIENT_IP_HEADER` (a header your
  edge sets and clients cannot forge) or `ECHO_PROXY_HOPS` (the number of trusted proxies that append
  to `X-Forwarded-For`).
- Keep `ECHO_MAX_SERVER_TRACKING=0` so video is never sent to the server.
- Keep `ECHO_ENABLE_SIMULATION=false` so the server never sends placeholder predictions.
- If community contributions are enabled, set `ECHO_REVIEW_REQUIRED=true` and a long random
  `ECHO_ADMIN_TOKEN`. Contributions then require the signer's consent and only go live after review
  on `/review`.
- Mount a persistent volume at `ECHO_DATA_DIR` if contributions should survive restarts.
- After deploying, run `python scripts/check_live.py https://your-host`: it checks HTTPS, headers,
  closed endpoints, the WebSocket rules and the rate limit against forged address headers from
  the outside.
- Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Numerical thread pools
  otherwise busy-wait, which costs about five times more CPU per frame.

## Health checks

| Endpoint | Use |
|---|---|
| `GET /api/health` | Liveness, and the feature flags the pages read. Has its own allowance (300 a minute per caller), separate from page requests. |
| `GET /api/ready` | Readiness. Returns 503 when the server cannot accept sessions. |

## Configuration

Settings are read from `config.yaml`, then overridden by environment variables.

| Section of `config.yaml` | Controls |
|---|---|
| `model` | Sequence length and feature dimensions |
| `training` | Defaults for the first-generation training script |
| `paths` | Data, model, log and contribution directories |
| `camera` | Resolution and frame rate for local capture tools |
| `translation` | Source and target languages |
| `landmarks` | MediaPipe components, landmark indices and confidence thresholds |
| `api` | Host, port, sessions, limits, collector and review settings |
| `logging` | Log level and format |

| Environment variable | Purpose |
|---|---|
| `ECHO_CONFIG` | Path to the YAML configuration |
| `ECHO_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `ECHO_PUBLIC` | `1` on an internet-facing server: abuse limits on, API docs off |
| `ECHO_CLIENT_IP_HEADER` | Header holding the visitor's address that clients cannot forge |
| `ECHO_PROXY_HOPS` | Trusted proxies in front of the server |
| `ECHO_HTTP_PER_MINUTE` | Override for page and API requests per visitor per minute |
| `ECHO_SESSIONS_PER_IP` | Override for live sessions per visitor |
| `ECHO_DAILY_MINUTES_PER_IP` | Override for live-session minutes per visitor per day |
| `ECHO_DAILY_MINUTES` | Live-session minutes for all visitors per day, to cap hosting cost |
| `ECHO_MAX_SESSIONS` | Concurrent live sessions per process |
| `ECHO_MAX_FRAME_BYTES` | Largest accepted WebSocket message |
| `ECHO_MAX_SERVER_TRACKING` | Sessions allowed to send camera frames for server-side tracking |
| `ECHO_CORS_ORIGINS` | Comma-separated origins allowed to call the API from another host |
| `ECHO_FRAME_ANCESTORS` | HTTPS origins allowed to embed Echo in a frame |
| `ECHO_ENABLE_SIMULATION` | `true` only for UI demonstrations |
| `ECHO_ENABLE_COLLECTOR` | `false` to disable community contributions |
| `ECHO_REVIEW_REQUIRED` | `true` to hold contributions for review |
| `ECHO_ADMIN_TOKEN` | Secret for `/review` and `/api/review/*` |
| `ECHO_DATA_DIR` | Where contributions are stored |
| `ECHO_MODEL_PATH` | Explicit path to a legacy single-frame model |
| `ECHO_AI_SENTENCES` | `1` to reword sentences with the Claude API (off on the public demo) |
| `FORWARDED_ALLOW_IPS` | Proxy addresses Uvicorn trusts for `X-Forwarded-*` headers |
