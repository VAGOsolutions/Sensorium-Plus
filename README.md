# Sensorium – Museum Chat API

Backend for the **Sensorium museum owl** — a voice-enabled chatbot for museum visitors. Provides text chat, RAG-enhanced knowledge retrieval, voice interaction (STT + TTS), and museum image search.

## Architecture

```
Unity XR Client ──HTTP──▶ FastAPI Backend (:8888)
                              ├── STT (faster-whisper local · or remote endpoint)
                              ├── LLM (Qwen3-27B via proxy — external, needs a GPU)
                              │    └── tool calling → image search
                              ├── TTS (edge-tts · or remote endpoint)
                              ├── RAG (Qdrant `museum_text` + embeddings: in-process, local)
                              └──proxy──▶ Image Service (:8000)
                                            └── CLIP embeddings → Qdrant `clip`

                    Shared Qdrant (:6333) ◀── both `museum_text` & `clip`

All three (backend, Qdrant, image service) run as containers from the root
`docker-compose.yml`. Embeddings and STT run inside the backend process,
CLIP in its own local container — none of them leave your machine. Only the
chat LLM is external: 27B needs a GPU these containers do not have.
```

## Endpoints

| Endpoint                    | Description                                                                   |
| --------------------------- | ----------------------------------------------------------------------------- |
| `GET /health`             | Backend readiness (LLM, RAG, Speech, Image Service)                           |
| `GET /health/models`      | Live per-model probe (up/down + latency) for the dashboard                    |
| `POST /chat/stream`       | Text chat with SSE streaming                                                  |
| `POST /chat/voice`        | Voice pipeline: Audio → STT → LLM → TTS → Audio + Text + (optional) Image |
| `POST /speech/transcribe` | Standalone STT: audio → text                                                 |
| `POST /speech/synthesize` | Standalone TTS: text → base64 MP3                                            |
| `POST /images/search`     | Museum image search (proxied to image service)                                |
| `POST /session/create`    | Create visitor session                                                        |

Audience profiles: `children` · `students` · `adults` · `experts`

## Quick Start

Launch the backend so an XR/client app can consume it. Requires Docker.

```bash
[ -f .env ] || cp env.example .env   # ready to use, nothing to fill in
docker compose up -d                 # serves http://localhost:8888
```

Three containers on one network: `sensorium-backend` (:8888),
`qdrant` (:6333) and `sensorium-image-service` (:8000). The first build
installs PyTorch and takes several minutes; later starts are seconds. State
lives in Docker volumes and survives `docker compose down`.

```bash
docker compose logs -f backend    # follow API logs
docker compose restart backend    # after an .env change
```

The client connects to `http://<host>:8888`. Confirm it's ready:

```bash
curl http://localhost:8888/health          # subsystem readiness
```

- Swagger UI: http://localhost:8888/docs
- Demo UI: http://localhost:8888/demo — two tabs: conversation demo, and a
  **Backend Services** panel (model-health dashboard + per-endpoint test cards).


## Layout

```
app.py            # FastAPI entrypoint
routers/          # Endpoint handlers (chat, speech, images, session, health)
services/         # Business logic (RAG, speech, sessions, LLM)
image_service/    # CLIP image-search microservice
static/           # Demo web UI (conversation + service panel)
docs/             # Integration guide + backend onboarding
docker-compose.yml, env.example
```

## API Usage

The **[Unity Integration Guide](./docs/unity-integration.md)** is the primary
contract reference for client/XR integration — full request/response formats,
SSE events, and curl examples. The live Swagger schema is at `/docs`.

```bash
# Health check
curl http://localhost:8888/health

# Text chat (SSE) — the main client entrypoint
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hallo!"}], "audience": "children"}'
```

## Changelog

See [`CHANGELOG.md`](./CHANGELOG.md) — feature history by version.
