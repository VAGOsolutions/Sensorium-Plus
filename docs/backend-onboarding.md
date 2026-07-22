# Sensorium+ Backend — Onboarding & Task Distribution

## 1. Project Overview & Tech Stack

**Sensorium+** is an LLM-powered museum guide. Visitors interact with a virtual owl through AR glasses (XReal), asking about exhibits via text or voice.

| Component | Stack | Repo |
|-----------|-------|------|
| **Frontend** | Unity + XReal SDK (Android) | `Sensorium-` (HRBS members' repo) |
| **Backend** | Python 3.11+, FastAPI, `uv` | This repo |
| **Image Service** | Python 3.12, FastAPI, Haystack, Qdrant | `image_service/` |

Backend stack: **RunPod LLM** (streaming chat completions) · **ChromaDB** + RunPod embeddings (RAG) · **faster-whisper** (STT) · **edge-tts** (TTS) · **Haystack** + **Qdrant** (semantic image search)

**Not yet implemented:** LLM function calling

### Current Architecture

```
┌─────────────────────┐
│  Unity App (XReal)  │
│  - Voice recording  │
│  - Screenshot JPEG  │
│  - AR overlay UI    │
└────────┬────────────┘
         │ HTTP / multipart
         ▼
┌─────────────────────────────────────────────────┐
│              FastAPI Backend (app.py)           │
│                                                 │
│  /chat/stream ──── SSE streaming text           │
│  /chat/voice  ──── STT → LLM → TTS pipeline     │
│  /speech/synthesize ── standalone TTS           │
│  /speech/transcribe ── standalone STT           │
│  /session     ──── session + chat history       │
│  /health      ──── status check                 │
│                                                 │
│  Internal services:                             │
│  ┌──────────────┐  ┌────────────────────────┐   │
│  │ SpeechService│  │ RAG (Qdrant + embed)   │   │
│  │ - Whisper STT│  │ - museum_text          │   │
│  │ - edge-tts   │  │ - RunPod embeddings    │   │
│  └──────────────┘  └────────────────────────┘   │
│  ┌─────────────────────────────────────────┐    │
│  │ SessionStore                            │    │
│  │ - server-side chat history per session  │    │
│  └─────────────────────────────────────────┘    │
└────────┬────────────────────────┬───────────────┘
         │                        │
         ▼                        ▼
  ┌──────────────┐       ┌──────────────────┐
  │ RunPod LLM   │       │ RunPod Embeddings│
  │ /v1/chat/    │       │ /v1/embeddings   │
  │ completions  │       │                  │
  └──────────────┘       └──────────────────┘

         │ HTTP (internal)
         ▼
┌─────────────────────────────────────────────────┐
│         Image Service (image_service/)          │
│                    Docker                       │
│                                                 │
│  /index  ──── upload & index exhibit images     │
│  /search ──── semantic search by text query     │
│  /stats  ──── number of indexed images          │
│                                                 │
│  ┌──────────────────────────────────────────┐   │
│  │ Haystack Pipeline                        │   │
│  │ - CLIP image encoder (clip-ViT-B-32)     │   │
│  │ - CLIP text encoder (multilingual)       │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────┬───────────────────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │  Qdrant (cloud) │
                 │  vector store   │
                 └─────────────────┘
```

### Key files

```
sensorium/
├── app.py                  ← ALL routes, lifespan, AppState, LLM streaming
├── speech_service.py       ← SpeechService class (STT + TTS)
├── embedding_client.py     ← RunPod embedding API client
├── utils.py                ← strip_emojis(), clean_for_tts()
├── logger.py               ← JSONL interaction logger
├── pyproject.toml          ← dependencies
├── .env                    ← environment variables (API URLs, model config)
├── few_shot_*.json         ← per-audience prompt examples
├── curl_examples.sh        ← test script with example API calls
├── data/                   ← source PDFs/DOCX for RAG ingestion
├── chroma_db/              ← ChromaDB persistent storage
├── scripts/                ← document ingestion tools (has its own pyproject.toml + deps)
│   ├── load_documents.py
│   ├── document_parsers.py
│   └── text_chunker.py
├── static/index.html       ← backend demo UI
└── Sensorium-/             ← Unity frontend repo (local only, git-ignored)

image_service/              ← standalone image search microservice
├── main.py                 ← FastAPI routes (/index, /search, /stats)
├── pipelines.py            ← Haystack indexing + search pipelines
├── logger.py               ← logging setup
├── requirements.txt        ← dependencies
├── Dockerfile              ← container definition
├── docker-compose.yml      ← run with: docker compose up --build
├── .env                    ← QDRANT_API_KEY, HF_TOKEN
├── images/                 ← indexed exhibit images
├── logs/                   ← app.log (mounted as volume)
└── static/
    └── search_index.html   ← bulk indexing + search UI
```

See [README.md](../README.md) for full setup instructions, all API endpoints with request/response examples, and testing guides.


## 2. What We Need to Build

The Unity (frontend) team has been shipping features: voice recording, screenshot capture, multi-page UI, button interactions.

Here are the pending tasks for us:

| # | Task | Status | Description |
|---|------|--------|-------------|
| 0 | **Database Decision** | ✅ Done | Qdrant for image vectors; session history with SQLite |
| 1 | **Request Size Limits** | ✅ Done | Middleware added to limit request size |
| 2 | **Session + Chat History** | ✅ Done | Server-side session store; Unity sends `session_id`, backend manages history |
| 3 | **Image Upload Endpoint** | ✅ Done | Handled by image service `/index` endpoint |
| 4 | **Museum Image DB + API** | ✅ Done | Haystack + Qdrant via image service; semantic search via CLIP embeddings |
| 5 | **Split Speech Endpoints** | 🔲 Open | STT and TTS available as separate endpoints |
| 6 | **LLM Function Calling** | 🔲 Open | Let the LLM proactively send exhibit images during conversation (depends on image service) |

---

## 3. Task Distribution

```
                      Lucas                             Yoli
              ┌─────────────────────┐          ┌─────────────────────┐
              │ Task 1: Size Limits │          │ Task 5: Split       │
              │       ✅ Done       │          │ Speech Endpoints   │
              └─────────────────────┘          └─────────────────────┘

              ┌─────────────────────┐
              │ Task 2: Session +   │
              │ Chat History ✅ Done│
              └─────────────────────┘

              ┌─────────────────────┐
              │ Task 3 + 4:         │
              │ Image Service       │
              │ (Haystack + Qdrant) │
              │       ✅ Done       │
              └─────────────────────┘
                       
                                                ┌─────────────────────┐
                                                │ Task 6: LLM         │
                                                │ Function Calling    │
                                                │     🔲 Open         │
                                                └─────────────────────┘
```
