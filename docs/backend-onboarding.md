# Sensorium+ Backend — Onboarding & Task Distribution

## 1. Project Overview & Tech Stack

**Sensorium+** is an LLM-powered museum guide. Visitors interact with a virtual owl through AR glasses (XReal), asking about exhibits via text or voice.

| Component | Stack | Repo |
|-----------|-------|------|
| **Frontend** | Unity + XReal SDK (Android) | `Sensorium-` (KingBojarrow/Sensorium-) |
| **Backend** | Python 3.11+, FastAPI, `uv` | This repo |

Backend stack: **RunPod LLM** (streaming chat completions) · **ChromaDB** + RunPod embeddings (RAG) · **faster-whisper** (STT) · **edge-tts** (TTS)

**Not yet implemented:** application database, server-side sessions, image handling, LLM function calling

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
│  /health      ──── status check                 │
│                                                 │
│  Internal services:                             │
│  ┌──────────────┐  ┌────────────────────────┐   │
│  │ SpeechService│  │ RAG (ChromaDB + embed) │   │
│  │ - Whisper STT│  │ - museum_knowledge     │   │
│  │ - edge-tts   │  │ - RunPod embeddings    │   │
│  └──────────────┘  └────────────────────────┘   │
└────────┬────────────────────────┬───────────────┘
         │                        │
         ▼                        ▼
  ┌──────────────┐       ┌──────────────────┐
  │ RunPod LLM   │       │ RunPod Embeddings│
  │ /v1/chat/    │       │ /v1/embeddings   │
  │ completions  │       │                  │
  └──────────────┘       └──────────────────┘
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
└── Sensorium-/             ← Unity frontend repo (local only, git-ignored; clone it to understand how the UI calls our API)
```

See [README.md](../README.md) for full setup instructions, all API endpoints with request/response examples, and testing guides.


## 2. What We Need to Build

The Unity (frontend) team has been shipping features: voice recording, screenshot capture, multi-page UI, button interactions. 

Here are the pending tasks for us:

| # | Task | Description |
|---|------|-----------|
| 0 | **Database Decision** | Task 2 needs persistent storage; Tasks 3 and 4 might as well depending on our design choices. Need to discuss what to persist and pick a DB strategy. Options range from SQLite (simple, zero-config) to MongoDB (flexible, scales better with images). Better confirm with UI side again. |
| 1 | **Request Size Limits** | No upload size limit currently, UI team reported 6MB memory issues. Add middleware to limit request size. |
| 2 | **Session + Chat History** | Each visitor gets an XR glass for their visit, we need a server-side session so the conversation keeps context throughout. Currently there's no session store: Unity has to include all previous messages in every request. Goal: Unity sends a `session_id`, backend manages the rest. |
| 3 | **Image Upload Endpoint** | Unity can capture screenshots but backend can't receive them. Need an upload endpoint. Open questions: VLM choice for image understanding; whether to store images persistently (for multi-turn image chat) or process and discard. |
| 4 | **Museum Image DB + API** | Museum will provide exhibit images with metadata. Need to store, index, and serve them to Unity (e.g. when LLM mentions an exhibit). |
| 5 | **Split Speech Endpoints** | `/chat/voice` is a serial STT→LLM→TTS pipeline, making it slow. Split into separate endpoints so Unity can call them independently. |
| 6 | **LLM Function Calling** | Let the LLM proactively send exhibit images during conversation (e.g. via OpenAI-style `tool_calls`). Depends on Task 4. |
---

## 3. Task Distribution

```
                            ┌──────────────────────────┐
                            │ Task 0: Storage Decision │
                            └──────────────────────────┘
                 
                      Lucas                             Yoli
              ┌─────────────────────┐          ┌─────────────────────┐
              │ Task 1: Size Limits │          │ Task 5: Split       │
              └────────┬────────────┘          │ Speech Endpoints    │
                       │                       └─────────────────────┘
              ┌────────▼────────────┐
              │ Task 2: Session +   │
              │ Chat History        │
              └────────┬────────────┘
                       │
              ┌────────▼────────────┐
              │ Task 3: Image       │
              │ Upload Endpoint     │
              └────────┬────────────┘
                       │
              ┌────────▼────────────┐          ┌─────────────────────┐
              │ Task 4: Museum      │── feeds─→│ Task 6: LLM         │
              │ Image DB + API      │          │ Function Calling    │
              └─────────────────────┘          └─────────────────────┘
```
