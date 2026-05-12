# Sensorium+ Backend — Unity Integration Guide

> **Audience:** Unity client developers integrating the Sensorium+ backend.
> **Backend version:** `3.3.0` (branch `feat/tool-call`).
> **Last updated:** 2026-05-12.

This document tells you exactly what changed since the earlier
(`feat/speech` / `feat/image-integration`) versions of the backend and how
the Unity client should use the new features. For the full change log see
[`CHANGELOG.md`](../CHANGELOG.md).

---

## 1. What's new (TL;DR)

| Area | What's new | Action for Unity |
|------|------------|------------------|
| **Conversation history** | Backend now persists chat history per `session_id` in SQLite. | Generate a UUID once per visitor, send it with every chat request — **stop sending the message history yourself**. |
| **STT / TTS split** | New stand-alone endpoints `POST /speech/transcribe` and `POST /speech/synthesize`. | Optional — only if you want finer control than the all-in-one `/chat/voice`. |
| **Exhibit image lookup (tool calling)** | The LLM autonomously decides when to fetch an exhibit image; both `/chat/voice` and `/chat/stream` can now return image data. | Add a "show image card" UI hook. **No extra request needed.** |
| **Audience profiles** | Backend ships four profiles: `children`, `students`, `adults`, `experts`. | Map the visitor's age (collected at welcome screen) to a profile and send it once when creating the session. |
| **Health endpoint** | `GET /health` now reports image-service status too. | Use it at app start-up to detect a misconfigured backend. |

What **has not changed**:

- Base URL pattern, ports, error codes (HTTP semantics).
- `/chat/voice` request shape (multipart, audio file) — only the **response** gained an extra `images: []` field.
- `/speech/transcribe` and `/speech/synthesize` request/response shape.

---

## 2. Endpoint cheat sheet

| Endpoint | Method | Purpose | Stateful (uses `session_id`)? |
|----------|--------|---------|-------------------------------|
| `/health` | GET | Probe all subsystems | — |
| `/session/create` | POST (form) | Pre-register a session (optional) | yes |
| `/chat/voice` | POST (multipart) | **Main entry**: audio → text + audio + optional image | yes |
| `/chat/stream` | POST (JSON, SSE) | Streaming text reply, optional image events | yes |
| `/speech/transcribe` | POST (multipart) | STT only | no |
| `/speech/synthesize` | POST (JSON) | TTS only | no |
| `/images/search` | POST (JSON) | Direct image search (debug only — normally not called by Unity) | no |
| `/demo` | GET | Browser demo UI (for reference) | — |

For the canonical schema run the backend and open `http://<host>:8080/docs`.

---

## 3. Sessions & conversation history (the big behavioural change)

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

### Rules

1. **Generate the UUID on the client** (`System.Guid.NewGuid().ToString()`).
2. **Calling `/session/create` is optional** — `/chat/voice` and
   `/chat/stream` auto-create the row on first use. Call it explicitly only
   when you want to register the audience profile before any chat happens
   (recommended UX: do it when the visitor finishes the welcome form).
3. **One UUID per "conversation"**, not per request. Reuse the same UUID
   for the whole visit unless the visitor explicitly resets.
4. **Generate a new UUID when the audience changes** — the audience is
   stored on the session row, so reusing the same UUID with a different
   audience would be inconsistent.
5. There is currently **no expiry / cleanup** of old sessions on the
   server — that's a future task and does not affect the client.

### Stateless fallback (legacy, not recommended)

If you really cannot manage a `session_id` (e.g. quick test), you can still
send the full history inline:

- `/chat/stream`: put history into the `messages` array (oldest first).
- `/chat/voice`: pass a `conversation_history` form field as a JSON string
  (same shape as `messages`).

Nothing is persisted in this mode.

---

## 4. Audience profiles & age mapping

The four supported profiles are baked into the backend prompts:

| Profile | Suggested age | Tone |
|---------|---------------|------|
| `children` | 6 – 12 | Simple, friendly, no jargon |
| `students` | 13 – 18 | Moderate technical depth |
| `adults` | 19+ (default) | Accurate and concise |
| `experts` | (opt-in only) | Deep technical detail |

Recommended welcome-screen flow:

```
┌──────────────────────────────────┐
│  Welcome to Sensorium+           │
│                                  │
│  Name:  [_____________] (opt.)   │
│  Age:   [__]            (opt.)   │
│                                  │
│  [ ] I'm a researcher / pro      │  ← maps to "experts"
│                                  │
│  [ Start ]      [ Skip ]         │
└──────────────────────────────────┘
```

Age → profile mapping (C#):

```csharp
string AgeToAudience(int? age, bool expertMode)
{
    if (expertMode)  return "experts";
    if (age == null) return "adults";    // skipped
    if (age <= 12)   return "children";
    if (age <= 18)   return "students";
    return "adults";
}
```

> **Do not let the visitor pick `experts` directly from a list** — the
> prompt assumes a professional audience and will be too dense for casual
> users. Use a checkbox/toggle as above.

### About the visitor name

`name` is **not stored on the backend yet** (the `sessions` table has no
`name` column). For now keep `name` purely on the client and use it only
for local UI ("Hi Anna, …"). A future backend update may add a
`visitor_name` field so the LLM can address the visitor naturally; until
then, do not send it to the API.

---

## 5. Image rendering (LLM tool calling)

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

Event types you must handle:

| Event payload | Meaning |
|---------------|---------|
| `{"image": {...}}` | 0 or 1 occurrence, always before the first `content` |
| `{"content": "..."}` | Append to the running reply |
| `{"error": "...", "error_type": "..."}` | Show error |
| `[DONE]` (literal string, not JSON) | Stream end |

⚠ The base64 image payload can be large (hundreds of KB) and may be split
across multiple TCP chunks. Buffer the incoming bytes and only parse a
line as JSON once you've received a complete `\n\n` boundary. The
JavaScript demo client in `static/index.html` shows the correct pattern.

---

## 6. Endpoint reference (concise)

### `GET /health`

Use at startup to verify the backend is fully configured.

```jsonc
{
  "status": "healthy",
  "version": "3.3.0",
  "llm":    { "ready": true, ... },
  "rag":    { "enabled": true, "collection": { "count": 123 } },
  "speech": { "stt_enabled": true, "tts_enabled": true },
  "image_service": { "configured": true, "reachable": true, "indexed_images": 84 },
  "audience_profiles": ["children", "students", "adults", "experts"]
}
```

If `image_service.reachable` is `false`, chat will still work but no image
events will be emitted — show a console warning.

### `POST /session/create`  (optional)

`application/x-www-form-urlencoded`

| Field | Required | Description |
|-------|----------|-------------|
| `session_id` | yes | Client-generated UUID |
| `audience` | no | `children` / `students` / `adults` / `experts` (default `adults`) |

Response: `{ "session_id": "...", "audience": "..." }`

### `POST /chat/voice`  (recommended entry point)

`multipart/form-data`

| Field | Required | Description |
|-------|----------|-------------|
| `audio` | yes | wav / mp3 / ogg / webm |
| `session_id` | recommended | UUID for the conversation |
| `audience` | no | Same enum as above |
| `rag` | no | `true` to enable retrieval (default `false`) |
| `language` | no | STT hint, e.g. `"de"`; leave empty for auto-detect |
| `tts_voice` | no | Override the default voice |
| `tts_rate` | no | e.g. `"+10%"` |
| `conversation_history` | no | Legacy fallback (only if `session_id` is omitted) |

Response (see §5): `user_text`, `user_language`, `response_text`,
`audio_base64`, `audio_format`, `tts_voice`, `images[]`.

### `POST /chat/stream`

`application/json`, returns `text/event-stream`.

```json
{
  "messages": [{ "role": "user", "content": "Was macht der Rhino?" }],
  "stream": true,
  "audience": "adults",
  "rag": false,
  "session_id": "550e8400-..."
}
```

Send **only the latest user turn** in `messages` when using `session_id`.
See §5 for the SSE event types.

### `POST /speech/transcribe`  (STT only)

`multipart/form-data`

| Field | Required | Description |
|-------|----------|-------------|
| `audio` | yes | wav / mp3 / ogg / webm |
| `language` | no | Optional language hint |

Response:

```json
{
  "text": "Was ist das für ein Roboter?",
  "language": "de",
  "language_probability": 0.98,
  "duration": 2.35,
  "segments": [{ "start": 0.0, "end": 2.35, "text": "..." }]
}
```

### `POST /speech/synthesize`  (TTS only)

`application/json`

```json
{
  "text": "Hallo! Willkommen im Museum.",
  "audience": "children",
  "voice": null,
  "rate": "+0%",
  "volume": "+0%"
}
```

Response: `{ "audio_base64": "...", "audio_format": "mp3", "voice": "...", ... }`

---

## 7. Recommended Unity flow

```csharp
public class SensoriumClient : MonoBehaviour
{
    private const string ApiBase = "http://<backend-host>:8080";
    public string SessionId { get; private set; }
    public string Audience  { get; private set; } = "adults";

    // Called once after the welcome screen is submitted
    public async Task StartSession(int? age, bool expertMode)
    {
        SessionId = System.Guid.NewGuid().ToString();
        Audience  = AgeToAudience(age, expertMode);

        var form = new WWWForm();
        form.AddField("session_id", SessionId);
        form.AddField("audience",   Audience);

        using var req = UnityWebRequest.Post($"{ApiBase}/session/create", form);
        await req.SendWebRequest();
    }

    // Called every time the visitor speaks
    public async Task<VoiceReply> SendVoice(byte[] wavBytes)
    {
        var form = new WWWForm();
        form.AddBinaryData("audio", wavBytes, "rec.wav", "audio/wav");
        form.AddField("session_id", SessionId);
        form.AddField("audience",   Audience);
        form.AddField("rag",        "false");   // toggle as needed

        using var req = UnityWebRequest.Post($"{ApiBase}/chat/voice", form);
        await req.SendWebRequest();
        return JsonUtility.FromJson<VoiceReply>(req.downloadHandler.text);
        // → render reply.response_text, play reply.audio_base64,
        //   show reply.images[0] if present
    }
}
```

For streaming text with image events, use a coroutine or
`UnityWebRequest.streamedDownloadHandler` and reuse the SSE parsing
pattern shown in `static/index.html` (look for `processSseLine`).

---

## 8. Migration checklist

If your current Unity client targets `feat/speech` or `feat/image-integration`:

- [ ] Generate and remember a `session_id` per visitor.
- [ ] Stop sending full message history; send `session_id` + the new turn only.
- [ ] Add a welcome screen that collects optional age + expert toggle and
      maps it to an `audience` value.
- [ ] In the `/chat/voice` response handler: read the new `images[]` field
      and render the first image alongside the reply text.
- [ ] If you use `/chat/stream`: add an `image` event branch in your SSE
      parser; buffer chunks across `\n\n` boundaries for large payloads.
- [ ] At app start, call `GET /health` and log any subsystem that is
      `reachable: false` / `enabled: false`.
- [ ] (Future) Reserve a UI hook for showing the visitor's name — backend
      will support this in a later release.

---

## 9. Where to look in the codebase

| Concern | File |
|---------|------|
| Endpoint definitions | `routers/*.py` |
| Session persistence | `services/session_service.py`, `services/database.py` |
| Tool calling (image intent) | `services/tools.py`, called from `routers/chat.py` |
| STT / TTS | `services/speech_service.py` |
| Image service contract | `image_service/main.py` (separate FastAPI app) |
| Reference SSE parser | `static/index.html` (`processSseLine` in `sendText`) |

Questions / mismatches: open an issue or ping the backend team. We'll
keep this document and `CHANGELOG.md` in sync with the backend version
on `main`.
