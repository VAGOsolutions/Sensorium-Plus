# Sensorium+ Backend — Unity Integration Guide


> **Backend version:** `3.3.0` (branch `feat/tool-call`).
> **Last updated:** 2026-05-12.


---

## 1. What's new (TL;DR)

| Area | What's new | Action for Unity |
|------|------------|------------------|
| **Conversation history** | Backend now persists chat history per `session_id` in SQLite. | Generate a UUID once per visitor, send it with every chat request. |
| **STT / TTS split** | New stand-alone endpoints `POST /speech/transcribe` and `POST /speech/synthesize`. | Finer control than the all-in-one `/chat/voice`. |
| **Exhibit image lookup (tool calling)** | The LLM autonomously decides when to fetch an exhibit image; both `/chat/voice` and `/chat/stream` can now return image data. | Add a "show image card" UI hook. No extra request needed. |
| **Audience profiles** | Backend ships four profiles: `children`, `students`, `adults`, `experts`. | Map the visitor's age (collected at welcome screen) to a profile and send it once when creating the session. |
| **Health endpoint** | `GET /health` now reports image-service status too. | Use it at app start-up to detect a misconfigured backend. |

---

## 2. Endpoint cheat sheet

| Endpoint | Method | Purpose | Stateful (uses `session_id`)? |
|----------|--------|---------|-------------------------------|
| `/health` | GET | Probe all subsystems | — |
| `/session/create` | POST (form) | Pre-register a session (optional) | yes |
| `/chat/voice` | POST (multipart) | Audio → text + audio + optional image | yes |
| `/chat/stream` | POST (JSON, SSE) | Streaming text reply, optional image events | yes |
| `/speech/transcribe` | POST (multipart) | STT only | no |
| `/speech/synthesize` | POST (JSON) | TTS only | no |
| `/images/search` | POST (JSON) | Direct image search (Not called by Unity) | no |
| `/demo` | GET | Browser demo UI (for reference) | — |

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
POST /chat/voice  (session_id=<UUID>)   ← repeat for every turn
POST /chat/stream (session_id=<UUID>)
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

### `/chat/voice` response — new `images` field

```json
{
  "user_text": "...",
  "response_text": "...",
  "audio_base64": "...",
  "audio_format": "mp3",
  "images": [
    {
      "filename": "rhino_robot.jpg",
      "image_base64": "iVBORw0KGgoAAAANS...",
      "description": "Industrial robot Rhino at the entrance",
      "score": 0.42,
      "keywords": ["rhino", "robot", "industrial"]
    }
  ]
}
```

`images` is **always present**. Render the card only when the array is
non-empty.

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

| Event payload | Meaning |
|---------------|---------|
| `{"image": {...}}` | 0 or 1 occurrence, always before the first `content` |
| `{"content": "..."}` | Append to the running reply |
| `{"error": "...", "error_type": "..."}` | Show error |
| `[DONE]` (literal string, not JSON) | Stream end |

Note: The base64 image payload can be large and may be split
across multiple TCP chunks. Buffer the incoming bytes and only parse a
line as JSON once you've received a complete `\n\n` boundary. The
JavaScript demo client in `static/index.html` shows a correct pattern.

---
