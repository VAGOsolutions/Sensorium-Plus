# Sensorium – Museum Chat API

A REST API backend powering the **Sensorium museum owl** — an interactive voice-enabled chatbot that talks to visitors (e.g. children) about museum exhibits. The system provides **text chat**, **RAG-enhanced knowledge retrieval**, and **full voice interaction** (Speech-to-Text + Text-to-Speech).

## System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                         UNITY VR CLIENT                            │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────────────┐  │
│  │Microphone│──▶│ Audio Record │──▶│ HTTP POST /chat/voice      │  │
│  └──────────┘   └──────────────┘   │ (multipart/form-data)      │  │
│                                    └─────────────┬──────────────┘  │
│                                                  │                 │
│                                                  ▼                 │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────────────┐  │
│  │ Speaker  │◀──│ Audio Player │◀──│ JSON Response:             │  │
│  └──────────┘   └──────────────┘   │  • response_text (display) │  │
│                                    │  • audio_base64  (play)    │  │
│  ┌──────────┐                      └────────────────────────────┘  │
│  │Glass     │◀── Display response_text                             │
│  │Screen    │                                                      │
│  └──────────┘                                                      │
└────────────────────────────────────────────────────────────────────┘
                                │
                          HTTP / REST
                                │
┌────────────────────────────────────────────────────────────────────┐
│                     SENSORIUM BACKEND (this repo)                  │
│                         http://<host>:8888                         │
│                                                                    │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    FastAPI Application                      │   │
│  │                                                             │   │
│  │  ┌─────────┐   ┌─────────┐   ┌──────────┐   ┌──────────┐    │   │
│  │  │  STT    │──▶│  Chat   │──▶│   LLM    │──▶│   TTS    │    │   │
│  │  │ Whisper │   │ Engine  │   │  (vLLM)  │   │ edge-tts │    │   │
│  │  └─────────┘   │         │   └──────────┘   └──────────┘    │   │
│  │                │  ┌──────┴──────┐                           │   │
│  │                │  │  RAG Search │                           │   │
│  │                │  │  ChromaDB   │                           │   │
│  │                │  └─────────────┘                           │   │
│  │                └─────────────┘                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                    │
│  Local services:                 Remote services (RunPod):         │
│  • Whisper STT (faster-whisper)  • LLM: Qwen3-4B-AWQ (vLLM)        │
│  • TTS (edge-tts, Microsoft)     • Embeddings: Qwen3-Embedding     │
│  • ChromaDB vector store                                           │
└────────────────────────────────────────────────────────────────────┘
```

## Data Flow

### Voice Pipeline (`POST /chat/voice`) — Primary Endpoint for Unity

This is the **main endpoint** the Unity VR client should use. It handles the complete voice interaction in a single request:

```
Audio File (WAV/MP3/WebM/OGG)
    │
    ▼
┌──────────────────────────┐
│ 1. Speech-to-Text (STT)  │  faster-whisper (local)
│    Audio ──▶ Text        │  Supports: de, en
└──────────┬───────────────┘
           │ transcribed user text
           ▼
┌──────────────────────────┐
│ 2. Audience Adaptation   │  System prompt + few-shot examples
│    Select profile:       │  children / students / adults / experts
│    (children, adults…)   │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ 3. RAG Retrieval         │  ChromaDB + Qwen3-Embedding (RunPod)
│    (if rag=true)         │  Searches museum knowledge base
│    Query ──▶ Top-3 docs  │  1618 document chunks indexed
└──────────┬───────────────┘
           │ context-enriched prompt
           ▼
┌──────────────────────────┐
│ 4. LLM Generation        │  Qwen3-4B-AWQ via vLLM (RunPod)
│    Prompt ──▶ Response   │  Streaming, then collected
│    + Tag extraction      │  Tags: <tag>{"category","tag"}</tag>
└──────────┬───────────────┘
           │ response text
           ▼
┌──────────────────────────┐
│ 5. Text-to-Speech (TTS)  │  edge-tts (Microsoft Neural Voices)
│    Text ──▶ MP3 Audio    │  Voice auto-selected by audience
│    Tags & emojis stripped│  Output: base64-encoded MP3
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│ JSON Response            │
│ {                        │
│   "user_text":     "…",  │  ◀ what the visitor said
│   "response_text": "…",  │  ◀ display on glass screen
│   "audio_base64":  "…",  │  ◀ play through speakers
│   "audio_format":  "mp3",│
│   "tts_voice":     "…",  │
│   "user_language":  "de" │
│ }                        │
└──────────────────────────┘
```

### Text Chat Pipeline (`POST /chat/stream`)

For text-only interaction (no audio). Returns **Server-Sent Events (SSE)** for real-time streaming display.

```
JSON { messages, audience, rag }
    │
    ▼
  [Audience Prompt] ──▶ [RAG if enabled] ──▶ [LLM] ──▶ SSE stream
                                                         data: {"content": "chunk…"}
                                                         data: {"content": "chunk…"}
                                                         …
```

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** package manager

### Installation & Run

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd sensorium
git checkout feat/speech

# 2. Install dependencies
uv sync

# 3. Configure environment (optional — defaults work out of the box)
.env   # Edit if needed

# 4. Start the server
uv run python app.py
```

The server starts at **http://localhost:8888**.

- API docs (Swagger UI): **http://localhost:8888/docs**
- Demo UI: **http://localhost:8888/demo**
- Health check: **http://localhost:8888/health**

### Environment Variables

| Variable                 | Default                                          | Description                                                              |
| ------------------------ | ------------------------------------------------ | ------------------------------------------------------------------------ |
| `LLM_API_URL`          | `https://85x4uzv8e6h2up-8000.proxy.runpod.net` | vLLM endpoint URL                                                        |
| `MODEL_NAME`           | `Qwen/Qwen3-4B-AWQ`                            | LLM model identifier                                                     |
| `EMBEDDING_API_URL`    | `<embedding-endpoint>` | Embedding model endpoint                                                 |
| `WHISPER_MODEL`        | `base`                                         | Whisper model size (`tiny`/`base`/`small`/`medium`/`large-v3`) |
| `WHISPER_DEVICE`       | `auto`                                         | Whisper device (`auto`/`cpu`/`cuda`)                               |
| `STT_DEFAULT_LANGUAGE` | `de`                                           | Default speech recognition language                                      |
| `TTS_DEFAULT_VOICE`    | *(auto by audience)*                           | Override TTS voice name                                                  |

---

## API Reference (for Unity Integration)

> Base URL: `http://<server-ip>:8888`
>
> All endpoints support CORS (any origin). No authentication required.

### Which Endpoint to Use?

| Scenario                                       | Audio? | Endpoint                                                         |
| ---------------------------------------------- | ------ | ---------------------------------------------------------------- |
| Text input, display text only                  | No     | `POST /chat/stream`                                              |
| Text input, display text + voice playback      | Yes    | `POST /chat/stream` → collect full text → `POST /speech/synthesize` |
| Voice input, display text + voice playback     | Yes    | `POST /chat/voice` (single request, full pipeline)               |

---

### `GET /health` — Health Check

Check if the backend is ready before starting interactions.

```
GET /health
```

**Response:**

```json
{
  "status": "healthy",
  "version": "3.0.0",
  "llm": { "provider": "runpod", "model": "Qwen/Qwen3-4B-AWQ", "ready": true },
  "rag": { "enabled": true, "collection": { "name": "museum_knowledge", "count": 1618 } },
  "speech": { "stt_enabled": true, "tts_enabled": true }
}
```

---

### `POST /chat/voice` — Full Voice Pipeline

**The primary endpoint for voice interaction.** Send audio, get back text + audio.

**Content-Type:** `multipart/form-data`

| Field         | Type   | Required | Default      | Description                                            |
| ------------- | ------ | -------- | ------------ | ------------------------------------------------------ |
| `audio`     | File   | Yes      | —           | Audio file (WAV, MP3, WebM, OGG, FLAC)                 |
| `audience`  | string | No       | `"adults"` | `children` / `students` / `adults` / `experts` |
| `rag`       | bool   | No       | `false`    | Enable knowledge base retrieval                        |
| `language`  | string | No       | `"de"`     | STT language (`de`, `en`, etc.)                    |
| `tts_voice` | string | No       | *(auto)*   | Override TTS voice name                                |
| `tts_rate`  | string | No       | `"+0%"`    | Speech rate (e.g.`"+20%"`, `"-10%"`)               |

**Example (curl):**

```bash
curl -X POST http://localhost:8888/chat/voice \
  -F "audio=@recording.wav" \
  -F "audience=children" \
  -F "rag=false" \
  -F "language=de"
```

**Response:**

```json
{
  "user_text": "Wie funktioniert der Roboter?",
  "user_language": "de",
  "response_text": "Der Roboter hat spezielle Sensoren, die ihm helfen...",
  "audio_base64": "SUQzBAAAAAAAI1RTU0UAAA...",
  "audio_format": "mp3",
  "tts_voice": "de-DE-AmalaNeural"
}
```

### `POST /chat/stream` — Text Chat (Streaming)

For text-only interaction with **Server-Sent Events (SSE)** streaming.

**Content-Type:** `application/json`

**Request Body:**

```json
{
  "messages": [
    {"role": "user", "content": "Wie funktioniert der Roboter?"}
  ],
  "stream": true,
  "audience": "children",
  "rag": false
}
```

| Field        | Type   | Required | Default      | Description                            |
| ------------ | ------ | -------- | ------------ | -------------------------------------- |
| `messages` | array  | Yes      | —           | Chat history `[{role, content}, …]` |
| `stream`   | bool   | No       | `true`     | Enable SSE streaming                   |
| `audience` | string | No       | `"adults"` | Audience profile                       |
| `rag`      | bool   | No       | `false`    | Enable RAG                             |

**Response (SSE stream):**

```
data: {"content": "Der "}
data: {"content": "Roboter "}
data: {"content": "hat "}
data: {"content": "spezielle Sensoren..."}
```

---

### `POST /speech/synthesize` — Text-to-Speech

Convert text to audio. Returns base64-encoded MP3. Used with `/chat/stream` when voice playback is needed for text-only input.

**Content-Type:** `application/json`

```json
{
  "text": "Willkommen im Museum!",
  "audience": "children",
  "voice": null,
  "rate": "+0%",
  "volume": "+0%"
}
```

| Field        | Type   | Required | Default      | Description                            |
| ------------ | ------ | -------- | ------------ | -------------------------------------- |
| `text`     | string | Yes      | —           | Text to synthesize                     |
| `audience` | string | No       | `"adults"` | Audience profile (selects voice)       |
| `voice`    | string | No       | *(auto)*   | Override TTS voice name                |
| `rate`     | string | No       | `"+0%"`    | Speech rate (e.g. `"+20%"`, `"-10%"`) |
| `volume`   | string | No       | `"+0%"`    | Volume adjustment                      |

**Response:**

```json
{
  "audio_base64": "SUQzBAAAAAAAI1RTU0UAAA...",
  "audio_format": "mp3",
  "voice": "de-DE-AmalaNeural",
  "text_length": 21
}
```

---

## Response Tags

When the LLM discusses specific exhibits, it may include **tags** in the response text for triggering VR/UI elements:

```
<tag>{"category": "Roboter", "tag": "Sensoren"}</tag> Der Roboter hat Sensoren...
```

| Category        | Tags                                   |
| --------------- | -------------------------------------- |
| `Synchrotron` | `Modul`, `Kanal`, `Magnet`       |
| `Roboter`     | `Sensoren`, `Display`, `Gesicht` |

Unity should parse these tags to trigger visual effects. The tags are embedded in `response_text`.

---

## Project Structure

```
sensorium/
├── app.py                  # Main FastAPI application (all API endpoints)
├── speech_service.py       # STT (Whisper) + TTS (edge-tts) service
├── embedding_client.py     # RunPod embedding API client
├── logger.py               # Structured interaction logging
├── few_shot_children.json  # Few-shot examples: children
├── few_shot_students.json  # Few-shot examples: students
├── few_shot_prompt.json    # Few-shot examples: adults
├── few_shot_experts.json   # Few-shot examples: experts
├── chroma_db/              # ChromaDB vector database (pre-built)
├── data/                   # Source documents (PDF/DOCX)
├── scripts/                # Document loading & processing scripts
├── static/
│   └── index.html          # Demo web UI (http://localhost:8888/demo)
├── logs/                   # Interaction logs (JSONL)
├── pyproject.toml          # Python dependencies
├── curl_examples.sh        # API test script
└── .env                    # Environment configuration
```

---

## Testing

### Interactive Test Script

```bash
bash curl_examples.sh
```

Runs through all endpoints interactively (text chat, TTS, voice pipeline).

### Demo Web UI

Open **http://localhost:8888/demo** in a browser. Features:

- Microphone recording for voice input
- Text input for typed questions
- Real-time streaming text display
- Auto-playback of owl's voice response
- Audience & RAG controls

### Quick API Tests

```bash
# Health check
curl http://localhost:8888/health

# Text chat
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hallo!"}], "stream": true, "audience": "children"}'

# Full voice pipeline
curl -X POST http://localhost:8888/chat/voice \
  -F "audio=@test.mp3" -F "audience=children" -F "rag=false"
```

---

## Unity Integration Checklist

1. **Check server health** on app start → `GET /health`
2. **Record audio** from microphone (WAV or WebM format)
3. **Send to `/chat/voice`** with audience and rag parameters
4. **Parse response:**
   - `response_text` → display on glass screen (strip `<tag>…</tag>` first)
   - `audio_base64` → decode from Base64, save as `.mp3`, play through AudioSource
   - Parse `<tag>` elements → trigger VR exhibit animations
5. **Handle errors:** Check HTTP status codes, implement timeout
6. **Audio format:** Response audio is always MP3 (48kbps, 24kHz, mono)
