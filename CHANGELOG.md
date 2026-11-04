# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Whole stack on one GPU box** — `docker-compose.gpu.yml` runs Qdrant, a
  vLLM server, the TTS service, backend, image service and a one-shot `seed`,
  so nothing is external. Sized for 24 GB of VRAM: Qwen3-14B-AWQ at 65%
  (16K context) as a stand-in for the production 27B, Qwen3-TTS in the rest.
  All state lives under `./.stack/`. See `DEPLOY.md`.
- **Self-hosted TTS** — `tts_service/` serves Qwen3-TTS-12Hz-1.7B-Base behind
  the OpenAI-style `/v1/audio/speech` that `TTS_BACKEND=remote` already
  speaks, so the backend needs no code change. Base clones voices: each one
  is a reference clip `voices/<id>.wav` plus its transcript `<id>.txt`,
  picked with `TTS_DEFAULT_VOICE`. The bundled `placeholder` voice is an
  English sample until a German recording replaces it.
- `scripts/download_models.py` pre-fetches every model the stack loads into
  the shared HF cache, so no service downloads on first start.
- **Ready-made vector database** — the collections ship in
  `qdrant_snapshots/` as Qdrant snapshots, exported with
  `scripts/qdrant_snapshot.py`. `seed` restores them on first start instead
  of spending ~6 minutes re-embedding everything. See
  `docs/vector-database.md`.
- `scripts/seed.py` fills each empty collection on start: from its snapshot
  if there is one, otherwise from `data/` and the bundled exhibit images.

### Changed

- **Production GPU machine** — `docker-compose.gpu.yml` now targets the
  two-GPU `sensorium` machine, which also runs the Unity frontend. The LLM is
  Qwen3.8-27B (`cyankiwi/Qwen3.8-27B-AWQ-INT4`, text only) alone on the
  headless RTX 3090 at 96%. The TTS shares the display RTX 4090 with the
  desktop and Unity, leaving ~19 GB free there. Tool calls use the
  `qwen3_coder` parser.
- The services now use compose's default network and reach each other by
  service name (`http://llm:8001`). The one-shot `seed` service is gone: the
  vector database stays in `.stack/qdrant` on the machine. Before, they all shared `qdrant`'s
  network namespace, a workaround for the old dev container, where
  recreating `qdrant` recreated everything. The backend port is published
  on loopback only, for Unity on the same machine. No `.env` is read, so `env.example`'s external LLM
  and RunPod settings can't leak in. Every service runs with
  `HF_HUB_OFFLINE=1`. Leftover dev-session labels are gone, and
  `scripts/gpu_up.sh` no longer installs its own compose.
- `/health/models` reports `location` from each endpoint's host:
  loopback and compose service names count as `local`. Before, every HTTP
  service was `remote`, including the vLLM and TTS on the same machine.
- `GET /health` `speech.tts_voices` maps each audience to the voice it actually gets
  (`default_voice` for all of them with the self-hosted TTS) instead of the
  edge-tts table. New `speech.tts_available_voices` lists the TTS service's
  voices. Voice choice by audience is still pending.
- `docker-compose.acer.yml` / `scripts/acer_up.sh` renamed to
  `docker-compose.gpu.yml` / `scripts/gpu_up.sh`; state moved from `./.acer/`
  to `./.stack/`.

### Fixed

- edge-tts, the local TTS default, now gets HTTP 403 from Microsoft. The GPU
  stack uses the self-hosted TTS instead; the plain `docker-compose.yml` is
  still affected.
- `.dockerignore` still excluded `.acer/` after the rename, so a backend build
  sent the 16 GB model cache in `.stack/` to the daemon as build context.

## [3.5.0] — 2026-09-23

### Added

- **Local embedding backend** — `EMBEDDING_BACKEND=local` (now the default)
  runs Qwen3-Embedding-0.6B in-process via `sentence-transformers`, which was
  already a dependency. Weights load lazily on first encode and cache in the `backend_data`
  volume, so the ~1.2GB download happens once rather than per rebuild.

### Changed

- `env.example` ships the endpoint and key actually in use instead of
  placeholders, so `cp env.example .env && docker compose up -d` works with
  nothing to fill in.
- Unity integration guide: section 0 rewritten for that flow.

### Fixed

- LLM requests carried no `Authorization` header — fine against a bare vLLM
  server, but any proxied endpoint rejects them. An optional `llm_api_key`
  (`LLM_API_KEY`, falling back to `LITELLM_API_KEY`) now threads through
  `AppState` to both call sites and the health probe.
- Thinking was only disabled via `chat_template_kwargs`, which a proxied
  Qwen3 model ignores: it consumed the whole `max_tokens` budget and the
  reply came back empty. Tool calling masked this — the image event still
  arrived, so the dashboard looked healthy while the visitor got a picture
  with no text. `reasoning_effort` is now sent alongside it.
- The cached embedding model could not load without network. Every
  `SentenceTransformer` load did a hub revision check, so an offline host
  hung on retries despite the weights being present. Verified with
  `HF_HUB_OFFLINE=1`.
- `/health` hardcoded `llm.provider` as `"runpod"`, reporting that while
  talking to the proxy — the same bug already fixed in `/health/models`.

## [3.4.0] — 2026-07-29

### Added

- **Pluggable STT/TTS backends** — `STT_BACKEND` / `TTS_BACKEND` select
  `local` (faster-whisper / edge-tts) or `remote` (OpenAI-compatible endpoint).
  - `services/remote_speech_client.py`: `RemoteSTTClient` (`/v1/audio/transcriptions`)
    and `RemoteTTSClient` (`/v1/audio/speech`).
  - Falls back to local when a remote URL is unset; edge-tts/faster-whisper are
    lazy-imported so remote-only deploys can skip those deps.
  - Endpoint request/response contract is unchanged — transparent to Unity.
- **`GET /health/models`** — actively probes each model service (LLM,
  embedding, STT, TTS, CLIP + optional RunPod STT/TTS monitors) concurrently,
  reporting `up`/`down` + latency, with credentials redacted.
- **Pluggable embedding backends** — `EMBEDDING_BACKEND` selects `runpod`
  (self-hosted pod) or `litellm` (OpenAI-compatible proxy), mirroring the
  STT/TTS pattern.
  - `RunPodEmbeddingClient` generalised to `EmbeddingClient` (old name kept as
    an alias); model id and bearer token are now configurable per backend
    instead of the model being hardcoded.
  - Per-backend defaults for URL / key / model, overridable by the generic
    `EMBEDDING_API_URL`, `EMBEDDING_API_KEY` and `EMBEDDING_MODEL`.
  - Both backends serve Qwen3-Embedding-0.6B at 1024 dims, so switching needs
    no re-indexing.
- **Demo UI** reworked into tabs (`static/index.html`): the conversation demo
  plus a new **Backend Services** panel — model-health dashboard, per-endpoint
  test cards, and STT→chat→TTS chaining.
- Unit tests: `tests/test_search_documents.py`, `tests/test_speech_backends.py`
  (mocked, run offline).

### Changed

- **RAG store migrated ChromaDB → Qdrant** (`museum_text` collection).
  - Read path uses Qdrant cosine `query_points`; write path recreates the
    collection + upserts.
  - Threshold renamed `RAG_DISTANCE_THRESHOLD` → `RAG_SCORE_THRESHOLD` and
    semantics flipped from L2 `distance < 25.0` to cosine `score >= 0.4`.
  - `/health` reports the Qdrant collection via the count API.
  - Deps: `chromadb` → `qdrant-client` in both `pyproject.toml` files.
  - New root `docker-compose.yml` for shared Qdrant on an external network;
    `image_service` joins it; existing 1618 vectors copied over.
- Embedding endpoint now sourced from `EMBEDDING_API_URL` (no hardcoded URL).
- Embedding health probe reports the backend actually in use (reading the live
  client when RAG is up) instead of always labelling the provider `runpod`, and
  now sends the bearer token so authenticated endpoints probe as `up`.

### Fixed

- Session history is now injected into the `/chat/stream` LLM payload
  (previously dropped, so multi-turn context never reached the model).
- Pinned `haystack-ai<3` (3.0 dropped the `AsyncPipeline` export).
- `scripts/load_documents.py` never loaded `.env`, so it silently ran on
  whatever was in the shell environment; it now reads the project-root `.env`
  like `app.py`.
- Embedding responses are ordered by the `index` field before use — an
  out-of-order batch response would otherwise mismatch vectors with their
  source chunks.

### Security

- Stopped tracking `.env` (`git rm --cached` + gitignore); added `env.example`.
- Removed hardcoded endpoints/keys from source and docs; purged secrets from
  git history.

## [3.3.0] — 2026-05-12

### Added

- **LLM function calling** for proactive exhibit-image search
  ([`services/tools.py`](./services/tools.py)).
  - `SEARCH_EXHIBIT_IMAGES_TOOL` schema (OpenAI tool format).
  - `detect_image_intent()` — non-streaming first LLM call with `tools=[...]`;
    returns the search query if the LLM chose to invoke the tool, else `None`.
    Gracefully falls back when vLLM lacks `--enable-auto-tool-choice`.
  - `execute_image_search()` — calls `image_service/search`; returns image
    data (with base64) for the client *and* a compact text context for the
    second LLM call.
- `POST /chat/voice` now returns an `images: [...]` field. Empty when
  the LLM doesn't trigger tool calling.
- `POST /chat/stream` now emits a new SSE event type alongside text chunks:
  ```
  data: {"image": {"filename": "...", "image_base64": "...", "description": "...", "score": 1.10, "keywords": [...]}}
  data: {"content": "Der "}
  data: {"content": "Rhino..."}
  data: [DONE]
  ```
  The image event arrives **before** text chunks (tool detection runs first).
  Backward compatible — clients ignoring unknown shapes keep working as text-only.
- Demo UI (`static/index.html`) renders inline exhibit-image cards for
  both voice and streaming text chats.

### Changed

- **LLM endpoint** switched to `cyankiwi/Qwen3.5-27B-AWQ-4bit` (35K context,
  native tool calling) from `Qwen/Qwen3-4B-AWQ`.
- `generate_stream()` now consolidates all system-level content
  (audience prompt + RAG context + caller-injected system messages) into a
  single combined system message — Qwen3.5 rejects multiple system messages.
- `generate_stream()` sends `chat_template_kwargs={"enable_thinking": false}`
  to suppress Qwen3.5's chain-of-thought streaming.
- httpx streaming error reading now uses `await response.aread()` (previously
  failed silently with "Attempted to access streaming response content
  without read()").

## [3.2.0] — 2026-05-04

### Added

- `POST /images/search` — proxy endpoint forwarding to
  `image_service:8000/search`, with 502/503/504 error handling.
- `IMAGE_SERVICE_URL` env var; surfaced in `/health` with a reachability
  probe and the indexed image count.
- `AppState.image_service_url` field.
- `routers/` package — endpoints split into `chat.py`, `speech.py`,
  `images.py`, `session.py`, `health.py`.
- `services/` package — business logic split into `state.py`, `models.py`,
  `database.py`, `session_service.py`, `speech_service.py`,
  `embedding_client.py`, `logger.py`, `utils.py`.
- `prompts/` directory — few-shot examples renamed
  (`few_shot_*.json` → `prompts/{children,students,adults,experts}.json`).
- `tests/` directory — `test_endpoints.py` moved here; added image-search
  test group (`--only images`).
- `image_service/env.example` and README setup instructions.

### Changed

- `app.py` reduced from 1094 lines to 209 lines — entrypoint only:
  lifespan, middleware, exception handlers, router mounting.
- Project structure reorganised (services/, prompts/, tests/).
- `image_service/Dockerfile` uses PyTorch CPU-only wheels (saves ~600 MB
  per build).
- `image_service/README.md` — clearer setup steps, references `env.example`.

### Removed

- `curl_examples.sh` — replaced by `tests/test_endpoints.py`.
- `tf-keras` from `image_service/requirements.txt` (unused).

## [3.1.0] — 2026-05-04

### Added

- `POST /speech/transcribe` — standalone STT endpoint accepting an audio
  upload and returning transcribed text, detected language, duration, and
  per-segment data. Unity can now call STT alone and pipe the text to
  `/chat/stream` (split-pipeline pattern).
- `tests/test_endpoints.py` — automated smoke + integration test script
  with `--full` and `--only <group>` flags.
- `aiosqlite` added to project dependencies (required by `database.py`).

### Changed

- `/chat/voice` docstring clarifies session vs stateless modes; recommends
  the split pipeline (`/speech/transcribe` → `/chat/stream` →
  `/speech/synthesize`) for finer control.
- `/chat/voice` now passes `session_id` through to `ChatRequest` so that
  `generate_stream` properly loads and persists history via `session_service`.
- `.gitignore` — added `image_service/images/` (large museum image archive).

## [3.0.0] — 2026-05-02

### Added

- Persistent server-side sessions and chat history.
  - `database.py` — SQLite (`sensorium.db`) with `sessions` + `messages`
    tables; `init_db()` lifespan hook.
  - `session_service.py` — async CRUD for sessions and chat history.
  - `POST /session/create` endpoint.
  - `session_id` field on `ChatRequest` and `/chat/voice` — backend manages
    history so Unity only sends the session id.
- `LimitUploadSizeMiddleware` (6 MB) on `app.py` — rejects oversized POSTs
  early with HTTP 413.
- Standalone `image_service/` microservice (Lucas):
  - FastAPI app with `/index`, `/search`, `/stats`.
  - Haystack indexing + search pipelines (CLIP `ViT-B-32` for images,
    multilingual variant for text queries).
  - Qdrant Cloud document store.
  - Fuzzy re-ranker over CLIP scores using `rapidfuzz`.
  - In-memory `TTLCache` (256 entries, 600 s) keyed by
    `MD5(session_id, query, top_k)`; invalidated on `/index`.
  - Bulk indexing + search UI at `static/search_index.html`.
  - Dockerfile + `docker-compose.yml`.

### Changed

- `/chat/stream` persists user + assistant messages to SQLite when
  `session_id` is provided (history previously lived only in Unity's memory).
- Few-shot prompts updated; default audience profile clarified.
- `docs/backend-onboarding.md` expanded.

## [2.0.0] — 2026-03-10

Baseline of the voice-enabled museum chatbot backend.

### Added

- `POST /chat/stream` — text chat with SSE streaming.
- `POST /chat/voice` — full audio pipeline (STT → LLM → TTS).
- `POST /speech/synthesize` — standalone TTS.
- RAG over ChromaDB + RunPod embeddings.
- Audience profiles: `children`, `students`, `adults`, `experts`.
- Demo UI at `/demo` with microphone recording and auto-played TTS.
