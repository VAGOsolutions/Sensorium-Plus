# Sensorium – Museum Chat API

Backend for the **Sensorium museum owl** — a voice-enabled chatbot for museum visitors. Provides text chat, RAG-enhanced knowledge retrieval, voice interaction (STT + TTS), and museum image search.

## Architecture

```
Unity XR Client ──HTTP──▶ FastAPI Backend (:8888)
                              ├── STT (faster-whisper, local)
                              ├── LLM (Qwen3.5-27B-AWQ, external vLLM, 35K ctx)
                              │    └── tool calling → image search
                              ├── TTS (edge-tts, Microsoft)
                              ├── RAG (Qdrant `museum_text` + RunPod embeddings)
                              └──proxy──▶ Image Service (:8000)
                                            └── CLIP embeddings → Qdrant `clip`

                    Shared Qdrant (Docker :6333) ◀── both `museum_text` & `clip`
```

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Backend readiness (LLM, RAG, Speech, Image Service) |
| `POST /chat/stream` | Text chat with SSE streaming |
| `POST /chat/voice` | Voice pipeline: Audio → STT → LLM → TTS → Audio + Text + (optional) Image |
| `POST /speech/transcribe` | Standalone STT: audio → text |
| `POST /speech/synthesize` | Standalone TTS: text → base64 MP3 |
| `POST /images/search` | Museum image search (proxied to image service) |
| `POST /session/create` | Create visitor session |

Audience profiles: `children` · `students` · `adults` · `experts`

## Quick Start

```bash
# 1. Backend dependencies
uv sync

# 2. Shared Qdrant vector database (requires Docker)
docker network create sensorium_net   # once
docker compose up -d                   # shared Qdrant :6333

# 3. Image service (requires Docker) — joins the shared Qdrant
cd image_service
cp env.example .env           # ask Lucas/Yoli for HF_TOKEN
docker compose up -d          # app :8000, uses shared Qdrant
cd ..

# 4. Configure backend env
cp env.example .env           # then fill in LLM / embedding endpoints

# 5. Start backend
uv run python app.py          # http://localhost:8888
```

- Swagger UI: http://localhost:8888/docs
- Demo UI: http://localhost:8888/demo

## Project Structure

```
sensorium/
├── app.py                 # Entrypoint: lifespan, middleware, routers
├── routers/               # Endpoint handlers
│   ├── chat.py            #   /chat/stream, /chat/voice
│   ├── speech.py          #   /speech/transcribe, /speech/synthesize
│   ├── images.py          #   /images/search (proxy)
│   ├── session.py         #   /session/create
│   └── health.py          #   /health, /, /demo
├── services/              # Business logic
│   ├── state.py           #   AppState, RAG/Speech init
│   ├── models.py          #   Pydantic request models
│   ├── database.py        #   SQLite session DB
│   ├── session_service.py #   Session CRUD
│   ├── speech_service.py  #   Whisper STT + edge-tts TTS
│   ├── embedding_client.py#   RunPod embedding client
│   ├── logger.py          #   Structured interaction logging
│   └── utils.py           #   Shared helpers
├── prompts/               # Few-shot examples per audience
├── tests/                 # Endpoint test scripts
├── static/                # Demo web UI
├── data/                  # RAG source documents
├── scripts/               # Document loading tools
├── image_service/         # CLIP image search microservice
├── docs/                  # Onboarding & project docs
├── docker-compose.yml     # Shared Qdrant vector database
└── .env                   # Environment config
```

## Changelog

See [`CHANGELOG.md`](./CHANGELOG.md) for the feature history organised by
branch (sessions, image service, split STT, tool calling, etc.) including
the request/response shapes Unity needs to handle.

## API Usage

For detailed endpoint specs (request/response formats, curl examples), see the **Swagger UI** at `/docs`.

### Quick Examples

```bash
# Health check
curl http://localhost:8888/health

# Text chat (SSE)
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hallo!"}], "audience": "children"}'

# Voice pipeline (may return images[] if LLM decides to fetch one)
curl -X POST http://localhost:8888/chat/voice \
  -F "audio=@recording.wav" -F "audience=adults" -F "rag=false"
```
