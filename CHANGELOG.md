# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.5.0] — 2026-09-23

### Added

- **Local embedding backend** — `EMBEDDING_BACKEND=local` (now the default)
  runs Qwen3-Embedding-0.6B in-process via `sentence-transformers`, which was
  already a dependency. The `litellm` and `runpod` HTTP backends remain.
  - The proxy this depended on had its key revoked once and its model
    allowlist changed twice in a day, taking RAG down each time.
  - Faster too: ~90ms per query versus ~450ms via the proxy, with no network
    round trip.
  - Existing vectors are reused — no re-indexing. Verified by comparing
    stored vectors against freshly computed ones for indexed chunks: cosine
    0.9995, same 1024 dims, same model.
  - Weights load lazily on first encode and cache in the `backend_data`
    volume, so the ~1.2GB download happens once rather than per rebuild.

### Changed

- `env.example` ships the endpoint and key actually in use instead of
  placeholders, so `cp env.example .env && docker compose up -d` works with
  nothing to fill in. The repo is private and the Unity team needs a setup
  that does not depend on a side-channel.
- Unity integration guide: section 0 rewritten for that flow, troubleshooting
  table restored with the failure modes hit since (first-run model download,
  containers losing their route across a network rebuild), and the `/health`
  example corrected against a real response.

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
