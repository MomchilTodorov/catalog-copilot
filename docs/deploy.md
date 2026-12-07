# Deploying the demo

**Current deployment:** <https://catalog-copilot.onrender.com> (free Render
instance; sleeps after inactivity, no auth). Gradio share and Docker remain
alternatives below.

> **Hugging Face note (2026-12-07):** creating a Gradio Space on free `cpu-basic`
> now returns `402 Payment Required`; Gradio and Docker Spaces require a PRO
> subscription. Static Spaces remain free but cannot run this app. The HF deploy
> script is still in the repo for accounts with PRO; use Render for a free named
> URL.

Four routes, in increasing order of permanence. All of them run the same
`catalog_copilot.app`; the only differences are the bind address, the port and
where the Gemini key lives.

The app builds the index at startup. With no `GEMINI_API_KEY` it uses the
hashing embedder and the Search tab still works; the Agent tab reports that it
needs a key instead of taking the UI down.

## 1. Temporary public URL (no account)

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot.app --share
```

Gradio prints a `https://*.gradio.live` URL. It lives as long as the process.
Use this for a demo link in a chat, not for a submission that must stay up.

To require a password:

```powershell
$env:CATALOG_APP_AUTH = "demo:choose-a-password"
.\.venv\Scripts\python.exe -m catalog_copilot.app --share
```

## 2. Docker (any container host)

```powershell
docker build -t catalog-copilot .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY=$env:GEMINI_API_KEY catalog-copilot
# http://127.0.0.1:7860
```

> The Dockerfile is prepared but was not built in this environment: Docker
> Desktop's daemon was not running. The Gradio share route was verified end to
> end. Treat the container as untested until `docker build` succeeds once.

The image binds `0.0.0.0:7860` by default (`CATALOG_HOST`, `PORT`). It installs
only the runtime dependencies; CrewAI is not needed by the app.

`data/processed/` and `data/index/` are excluded from the build context, so the
container starts from the committed reference catalogue. That is intentional:
the image should not depend on a local extraction run.

## 3. Hugging Face Spaces

The repo includes a script that creates or updates a named Space and uploads only
the runtime files:

```powershell
# one-time authentication; stores the token outside the repo
.\.venv\Scripts\hf.exe auth login

# create/update <your-user>/catalog-copilot and set the Gemini secret from .env
.\.venv\Scripts\python.exe scripts\deploy_space.py --repo catalog-copilot
```

The resulting URLs are stable:

- `https://huggingface.co/spaces/<your-user>/catalog-copilot`
- `https://<your-user>-catalog-copilot.hf.space`

The script stages `app.py`, `requirements.txt`, `catalog_copilot/`,
`data/reference/products.json` and `data/raw/images/`; it leaves out
`data/processed`, `data/index`, caches, tests and the virtualenv. It sets
`GEMINI_API_KEY` as a Space secret from your local `.env` unless you pass
`--no-secret`.

If you prefer the web UI:

1. Create a Gradio Space and clone it.
2. Copy this repository into the Space (or add it as a remote and push).
3. Add `GEMINI_API_KEY` under **Settings -> Variables and secrets** as a secret.
   Add `CATALOG_APP_AUTH` too if the Space is public.
4. Add the Space metadata to the top of `README.md`:

```yaml
---
title: Catalog Copilot
emoji: 🛍️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.0.0
app_file: app.py
pinned: false
---
```

The root `app.py` and `requirements.txt` exist for exactly this layout. The
Space runs `python app.py`, which forwards to `catalog_copilot.app`.

## 4. Render (free named URL)

The repo includes `render.yaml`:

```yaml
services:
  - type: web
    name: catalog-copilot
    runtime: python
    plan: free
    buildCommand: pip install -r requirements.txt && pip install --no-deps .
    startCommand: python app.py
```

Steps:

1. Create a free Render account with GitHub.
2. **New -> Blueprint**, connect `MomchilTodorov/catalog-copilot`, and apply.
3. Set `GEMINI_API_KEY` when Render asks for the `sync: false` secret. Set
   `CATALOG_APP_AUTH` too if you want the public URL password-protected.
4. Wait for the first build. The URL is `https://catalog-copilot.onrender.com`
   (Render appends a suffix if the name is taken).

The free tier sleeps after about 15 minutes of inactivity; the first request
after that takes a cold-start minute. The Agent tab works once
`GEMINI_API_KEY` is set.

`render.yaml` sets `CATALOG_HOST=0.0.0.0`. The app defaults to `127.0.0.1` so a
local `python app.py` is not exposed on the LAN, but a hosted container must
listen on all interfaces or Render's health check on `PORT` (10000) never
connects and the deploy sits in "waiting for health check".

Railway or Fly.io work the same way with the Dockerfile: set
`GEMINI_API_KEY` and let the platform supply `PORT`.

## Verified

The Render deployment was checked end to end on 2026-12-07:

- `GET /` returned HTTP 200 with the Gradio page;
- `/gradio_api/info` exposed the public `/search` and `/ask` endpoints;
- `/ask` with `engine=graph` returned a category answer, with `route: browse`,
  `tools: list_categories`, `reflection: clean` and `787 total` tokens;
- `/search` for "noise cancelling headphones for flights under 400" returned
  three gallery images plus the ranked Markdown list, so the hosted copy serves
  the placeholder product images too.

That is the same loop `catalog verify` exercises offline, now with a real model
behind a stable public URL.

## Operational notes

- **Quota is the real limit.** A free Gemini key allows roughly 15 requests per
  minute. A public demo without a password can be drained by a stranger; set
  `CATALOG_APP_AUTH` or keep the link private.
- **Request budgets.** The app enforces sliding windows per visitor and across
  all visitors: by default 10 agent questions and 60 searches per hour per IP,
  plus shared caps of 60/300 per hour and 150/1,000 per day. The counters live
  in memory, so a restart or a free-tier sleep resets them; they are a quota
  guard, not a security boundary. Override with `CATALOG_ASK_*` and
  `CATALOG_SEARCH_*`; `0` disables a bucket.
- **The index is rebuilt on every start.** For 103 products this is seconds with
  the hashing embedder and a handful of embedding calls with Gemini.
- **No database.** The catalogue and labels are files in `data/`; the app is
  stateless, so scaling out is safe but pointless at this size.
- **Health check.** `GET /` returns the Gradio page; a container platform can use
  that. There is no separate `/health` endpoint.
