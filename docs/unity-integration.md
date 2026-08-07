# Sensorium+ Backend — Unity Integration Guide

> **Backend version:** `3.3.0` (branch `feat/rag-qdrant-migration`).
> **Last updated:** 2026-08-06.

---

## 0. Running the backend locally

**Prerequisites:** Docker.

**Ask the backend team for** the values marked `←` below — they are not in the
repo and the backend will not start without them.

```bash
# 1. Config
cp env.example .env      # then fill in:
                         #   LLM_API_URL      ←  chat model endpoint
                         #   MODEL_NAME       ←  model id served there
                         #   LITELLM_API_KEY  ←  embedding proxy key
                         # (set EMBEDDING_BACKEND=litellm to use the proxy)

# 2. Start everything
docker compose up -d
```

That's the whole stack — three containers on one network:

| Container                   | Port | Role                                     |
| --------------------------- | ---- | ---------------------------------------- |
| `sensorium-backend`       | 8888 | the API Unity talks to                   |
| `qdrant`                  | 6333 | vector store (text RAG + image vectors)  |
| `sensorium-image-service` | 8000 | CLIP image search, called by the backend |

The first build takes several minutes (it installs PyTorch); later starts are
seconds. `sensorium-image-service` loads CLIP weights on boot, so it needs
~30s after the container is up before it answers.

Data is kept in Docker volumes and survives `docker compose down`.

```bash
docker compose logs -f backend    # follow API logs
docker compose restart backend    # after an .env change
docker compose down               # stop (volumes survive)
```

### Verify it came up

```bash
curl http://localhost:8888/health
```

Two more views, both browser-only:

- **`http://localhost:8888/docs`** — live Swagger schema for every endpoint.
- **`http://localhost:8888/demo`** — demo UI. Tab *Backend Services* shows a
  per-model health dashboard, useful for telling "backend is broken" apart from
  "my request is malformed".

## 1. What's new (TL;DR)

| Area                                          | What's new                                                                            | Action for Unity                                                                                             |
| --------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| **Conversation history**                | Backend now persists chat history per`session_id` in SQLite.                        | Generate a UUID once per visitor, send it with every chat request.                                           |
| **STT / TTS split**                     | New stand-alone endpoints`POST /speech/transcribe` and `POST /speech/synthesize`. | Finer control than the all-in-one`/chat/voice`.                                                            |
| **Exhibit image lookup (tool calling)** | The LLM autonomously decides when to fetch an exhibit image.                          | Add a "show image card" UI hook. No extra request needed.                                                    |
| **Audience profiles**                   | Backend ships four profiles:`children`, `students`, `adults`, `experts`.      | Map the visitor's age (collected at welcome screen) to a profile and send it once when creating the session. |
| **Health endpoint**                     | `GET /health` now reports image-service status too.                                 | Use it at app start-up to detect a misconfigured backend.                                                    |

---

## 2. Endpoint cheat sheet

| Endpoint               | Method           | Purpose                                     | Uses`session_id`? |
| ---------------------- | ---------------- | ------------------------------------------- | ------------------- |
| `/health`            | GET              | Probe all subsystems                        | —                  |
| `/session/create`    | POST (form)      | Pre-register a session (optional)           | yes                 |
| `/chat/voice`        | POST (multipart) | Audio → text + audio + optional image      | yes                 |
| `/chat/stream`       | POST (JSON, SSE) | Streaming text reply, optional image events | yes                 |
| `/speech/transcribe` | POST (multipart) | STT only                                    | no                  |
| `/speech/synthesize` | POST (JSON)      | TTS only                                    | no                  |
| `/images/search`     | POST (JSON)      | Direct image search (Not called by Unity)   | no                  |
| `/demo`              | GET              | Browser demo UI (for reference)             | —                  |

For the detailed endpoints schema run the backend and open `http://<host>:8888/docs`.

---

## 3. Sessions & conversation history

### Before

The Unity client kept the full chat history in memory and sent the entire
array on every call.

### Now

The backend keeps history per `session_id` in SQLite. **Unity only sends
the latest user message**; the backend prepends the stored history before
calling the LLM and writes the new exchange back.

### Lifecycle

```
App start / new visitor
        │
        ├──[optional]── POST /session/create   (audience + UUID)
        │
        ▼
POST /chat/stream (session_id=<UUID>)   ← repeat for every turn
        │
        ▼
Visitor leaves / "Restart conversation" button
        │
        └── generate a new UUID, old history stays in DB but is unused
```

## 4. Image rendering (LLM tool calling)

The LLM can now decide on its own when to fetch a museum exhibit image.
**Unity does not need to call any image endpoint.** Just listen for image
data on the existing chat endpoints and render a card next to the reply.

- Triggered automatically when the visitor asks about a known exhibit
  (e.g. "Was macht der Rhino?").
- At most **one image per turn**.
- Image is delivered as **base64 (JPEG/PNG)** plus metadata.

### `/chat/stream` SSE — new `image` event

The stream now emits an extra event **before** the first `content` chunk
when an image is found:

```
data: {"image": {"filename": "...", "image_base64": "...", "description": "...", "score": 0.42, "keywords": [...]}}\n\n
data: {"content": "Der "}\n\n
data: {"content": "Rhino "}\n\n
...
data: [DONE]
```

Event types to handle:

| Event payload                             | Meaning                                               |
| ----------------------------------------- | ----------------------------------------------------- |
| `{"image": {...}}`                      | 0 or 1 occurrence, always before the first`content` |
| `{"content": "..."}`                    | Append to the running reply                           |
| `{"error": "...", "error_type": "..."}` | Show error                                            |
| `[DONE]` (literal string, not JSON)     | Stream end                                            |

Note: The base64 image payload can be large and may be split
across multiple TCP chunks. Buffer the incoming bytes and only parse a
line as JSON once you've received a complete `\n\n` boundary. 

---

## 5. Endpoint examples (request + response)

### 5.1 `GET /health`

Use at start-up to confirm every subsystem is reachable.

**Request**

```bash
curl http://<host>:8888/health
```

**Response — 200 OK**

```json
{
  "status": "healthy",
  "version": "3.3.0",
  "endpoints": [
    "GET  /health",
    "POST /chat/stream",
    "POST /chat/voice",
    "POST /speech/transcribe",
    "POST /speech/synthesize",
    "POST /images/search",
    "GET  /demo"
  ],
  "llm": {
    "provider": "runpod",
    "endpoint": "http://<llm-host>:<port>",
    "model": "cyankiwi/Qwen3.5-27B-AWQ-4bit",
    "ready": true
  },
  "rag": {
    "enabled": true,
    "vector_store": true,
    "embedding_model": true,
    "collection": { "name": "museum_text", "count": 123 }
  },
  "speech": {
    "stt_enabled": true,
    "tts_enabled": true,
    "stt_language": "de",
    "tts_voices": {
      "children": "de-DE-AmalaNeural",
      "students": "de-DE-KatjaNeural",
      "adults":   "de-DE-ConradNeural",
      "experts":  "de-DE-KillianNeural"
    }
  },
  "image_service": {
    "configured": true,
    "url": "http://localhost:8000",
    "reachable": true,
    "indexed_images": 84
  },
  "audience_profiles": ["children", "students", "adults", "experts"]
}
```

If `image_service.reachable` is `false`, chat still works but image
events will not appear.

---

### 5.2 `POST /session/create`  (optional)

**Request** — `application/x-www-form-urlencoded`

```bash
curl -X POST http://<host>:8888/session/create \
  -F "session_id=550e8400-e29b-41d4-a716-446655440000" \
  -F "audience=adults"
```

**Response — 200 OK**

```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "audience": "adults"
}
```

> Calling this is optional — `/chat/voice` and `/chat/stream` will
> auto-create the session row on first use. Call it explicitly only when
> you want to register the audience before any chat happens.

---

### 5.3 `POST /chat/voice`

**Request** — `multipart/form-data`

```bash
curl -X POST http://<host>:8888/chat/voice \
  -F "audio=@recording.wav" \
  -F "session_id=550e8400-e29b-41d4-a716-446655440000" \
  -F "audience=adults" \
  -F "rag=false" \
  -F "language=de"
```

**Response — 200 OK (no image triggered)**

```json
{
  "user_text": "Hallo, was kann ich hier sehen?",
  "user_language": "de",
  "response_text": "Willkommen im Museum! Hier finden Sie verschiedene Exponate ...",
  "audio_base64": "SUQzBAAAAAAA...",
  "audio_format": "mp3",
  "tts_voice": "de-DE-ConradNeural",
  "images": []
}
```

**Response — 200 OK (image triggered by tool call)**

```json
{
  "user_text": "Was macht der Rhino-Roboter?",
  "user_language": "de",
  "response_text": "Der Rhino-Roboter ist ein Industrieroboter ...",
  "audio_base64": "SUQzBAAAAAAA...",
  "audio_format": "mp3",
  "tts_voice": "de-DE-ConradNeural",
  "images": [
    {
      "filename": "rhino_robot.jpg",
      "image_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAA...",
      "description": "Industrial robot Rhino at the entrance",
      "score": 0.42,
      "keywords": ["rhino", "robot", "industrial"]
    }
  ]
}
```

**Common error responses**

| Status  | Body                                                          | Meaning                            |
| ------- | ------------------------------------------------------------- | ---------------------------------- |
| `400` | `{"detail": "Empty audio file"}`                            | Uploaded`audio` field is empty   |
| `400` | `{"detail": "Could not recognize any speech in the audio"}` | STT returned empty text            |
| `503` | `{"detail": "Speech service not available"}`                | Whisper / edge-tts not initialized |
| `500` | `{"detail": "Chat generation failed: ..."}`                 | LLM call failed                    |

---

### 5.4 `POST /chat/stream`  (Server-Sent Events)

**Request** — `application/json`

```bash
curl -N -X POST http://<host>:8888/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Was macht der Rhino?"}],
    "stream": true,
    "audience": "adults",
    "rag": false,
    "session_id": "550e8400-e29b-41d4-a716-446655440000"
  }'
```

`-N` disables curl output buffering so you see events as they arrive.

**Response — 200 OK** (`text/event-stream`)

Plain-text answer (no image):

```
data: {"content": "Willkommen"}

data: {"content": " im"}

data: {"content": " Museum"}

data: {"content": "!"}

data: [DONE]
```

Answer with an image (image event always comes **first**):

```
data: {"image": {"filename": "rhino_robot.jpg", "image_base64": "iVBORw0KGgo...", "description": "Industrial robot Rhino", "score": 0.42, "keywords": ["rhino", "robot"]}}

data: {"content": "Der"}

data: {"content": " Rhino"}

data: {"content": "-Roboter"}

data: {"content": " ist..."}

data: [DONE]
```

Error mid-stream:

```
data: {"error": "RunPod request timeout: ...", "error_type": "runpod_timeout"}
```

(stream then closes)

---

### 5.5 `POST /speech/transcribe`  (STT only)

**Request** — `multipart/form-data`

```bash
curl -X POST http://<host>:8888/speech/transcribe \
  -F "audio=@recording.wav" \
  -F "language=de"
```

`language` is optional; leave it off to auto-detect.

**Response — 200 OK**

```json
{
  "text": "Was ist das für ein Roboter?",
  "language": "de",
  "language_probability": 0.98,
  "duration": 2.35,
  "segments": [
    { "start": 0.0, "end": 2.35, "text": "Was ist das für ein Roboter?" }
  ]
}
```

**Common errors**

| Status  | Body                                                          | Meaning                 |
| ------- | ------------------------------------------------------------- | ----------------------- |
| `400` | `{"detail": "Empty audio file"}`                            | No bytes uploaded       |
| `400` | `{"detail": "Could not recognize any speech in the audio"}` | Silence / too noisy     |
| `503` | `{"detail": "Speech service not available"}`                | Whisper not initialized |

---

### 5.6 `POST /speech/synthesize`  (TTS only)

**Request** — `application/json`

```bash
curl -X POST http://<host>:8888/speech/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hallo! Willkommen im Museum.",
    "audience": "adults",
    "rate": "+0%",
    "volume": "+0%"
  }'
```

Optional fields:

- `voice` — override the auto-selected voice (e.g. `"de-DE-KatjaNeural"`).
- `rate`  — speech rate, e.g. `"+10%"` faster, `"-20%"` slower.
- `volume` — same syntax as `rate`.

**Response — 200 OK**

```json
{
  "audio_base64": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU4...",
  "audio_format": "mp3",
  "voice": "de-DE-ConradNeural"
}
```

**Common errors**

| Status  | Body                                           | Meaning                         |
| ------- | ---------------------------------------------- | ------------------------------- |
| `400` | `{"detail": "Text cannot be empty"}`         | `text` is empty or whitespace |
| `500` | `{"detail": "Synthesis failed: ..."}`        | edge-tts request failed         |
| `503` | `{"detail": "Speech service not available"}` | TTS not initialized             |

---
