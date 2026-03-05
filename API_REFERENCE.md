# Sensorium Backend API Reference

**Version**: 3.1.0
**Base URL**: `http://<SERVER_IP>:8888`

---

## Endpoints Overview

| Endpoint              | Purpose                                                |
| --------------------- | ------------------------------------------------------ |
| `GET /health`       | Check backend readiness                                |
| `POST /chat/stream` | Text chat (SSE streaming)                              |
| `POST /chat/voice`  | **Voice pipeline: Audio in -> Text + Audio out** |

### Audience Profiles

| Profile      | Description                        | TTS Voice               |
| ------------ | ---------------------------------- | ----------------------- |
| `children` | Simple language, ages 6-12         | `de-DE-AmalaNeural`   |
| `students` | Moderate technical, ages 13-18     | `de-DE-KatjaNeural`   |
| `adults`   | Professional and concise (default) | `de-DE-ConradNeural`  |
| `experts`  | Technical details                  | `de-DE-KillianNeural` |

---

## GET /health

Returns operational status of all subsystems. Poll on startup before enabling voice features.

```json
{
  "status": "healthy",
  "version": "3.1.0",
  "llm": { "model": "Qwen/Qwen3-4B-AWQ", "ready": true },
  "rag": { "enabled": true },
  "speech": { "stt_enabled": true, "tts_enabled": true }
}
```

---

## POST /chat/stream

Streaming chat via Server-Sent Events. This is what Unity's `GeminiCommunicator` currently uses.

**Request** (`application/json`):

```json
{
  "messages": [{ "role": "user", "content": "Wie funktioniert der Roboter?" }],
  "audience": "adults",
  "rag": false
}
```

| Field        | Type          | Default      | Description          |
| ------------ | ------------- | ------------ | -------------------- |
| `messages` | `Message[]` | required     | Conversation history |
| `audience` | `string`    | `"adults"` | Audience profile     |
| `rag`      | `bool`      | `false`    | Enable RAG context   |

**Response** (SSE stream):

```
data: {"content": "Der "}
data: {"content": "Roboter "}
data: {"content": "RHINO..."}
data: [DONE]
```

Responses may contain `<tag>` markup for POI navigation (see [Tag Markup](#tag-markup)).

---

## POST /chat/voice

**Primary endpoint for owl voice interaction.** Full pipeline: Audio -> STT -> LLM -> TTS -> Audio + Text.

**Request** (`multipart/form-data`):

| Field                    | Type       | Default      | Description                                 |
| ------------------------ | ---------- | ------------ | ------------------------------------------- |
| `audio`                | `file`   | required     | Audio file (WAV, MP3, WebM, OGG, FLAC)      |
| `audience`             | `string` | `"adults"` | Audience profile                            |
| `rag`                  | `bool`   | `false`    | Enable RAG                                  |
| `language`             | `string` | `"de"`     | STT language code                           |
| `tts_voice`            | `string` | auto         | Override TTS voice                          |
| `tts_rate`             | `string` | `"+0%"`    | Speech rate (e.g.`"+10%"`, `"-20%"`)    |
| `conversation_history` | `string` | `null`     | JSON array of previous messages (see below) |

**`conversation_history`** is a JSON string for multi-turn conversations:

```json
[
  {"role": "user", "content": "Hallo"},
  {"role": "assistant", "content": "Hallo! Wie kann ich Ihnen helfen?"}
]
```

**Response:**

```json
{
  "user_text": "Wie funktioniert der Roboter?",
  "user_language": "de",
  "response_text": "Der Roboter RHINO ist ein autonomer Museumsroboter...",
  "audio_base64": "//uQxAAAAAANIAAAAAExBT...",
  "audio_format": "mp3",
  "tts_voice": "de-DE-ConradNeural"
}
```

| Field             | Description                            |
| ----------------- | -------------------------------------- |
| `user_text`     | What the user said (STT result)        |
| `response_text` | LLM response (display on glass screen) |
| `audio_base64`  | Base64-encoded MP3 audio               |
| `tts_voice`     | Voice used for synthesis               |

---

## Tag Markup

LLM responses may contain POI navigation tags:

```
<tag>{"category": "Roboter", "tag": "Sensoren"}</tag>
```

| Category        | Tag          | Description                     |
| --------------- | ------------ | ------------------------------- |
| `Synchrotron` | `Modul`    | One of nine identical modules   |
| `Synchrotron` | `Kanal`    | The particle channel            |
| `Synchrotron` | `Magnet`   | Electromagnets for acceleration |
| `Roboter`     | `Sensoren` | Robot sensors                   |
| `Roboter`     | `Display`  | Interactive display             |
| `Roboter`     | `Gesicht`  | Robot face (aesthetic)          |

These map to Unity's `AvatarController.POI` and `AvatarController.DetailPoint` enums.

---

## Error Handling

All errors return consistent JSON:

```json
{
  "error": "Error description",
  "detail": "Detailed message",
  "error_type": "validation_error | internal_error | runpod_error | runpod_timeout"
}
```

| Code    | Meaning                                       |
| ------- | --------------------------------------------- |
| `400` | Bad request (empty audio, no speech detected) |
| `422` | Validation error (malformed request body)     |
| `500` | Internal server error                         |
| `503` | Speech service unavailable                    |

---

## Unity Integration Guide

### Architecture

```
Unity (XREAL AR)              Sensorium Backend (port 8888)
+------------------+          +---------------------------+
| MicManager       |  WAV     |                           |
|   recording.wav -+--------->|  POST /chat/voice         |
|                  |          |    STT -> LLM -> TTS      |
| AvatarController |  JSON    |                           |
|   Speak(text) <--+----------|  response_text            |
|                  |          |  audio_base64             |
| AudioSource      |  MP3     |                           |
|   Play(clip) <---+----------|                           |
+------------------+          +---------------------------+
```

### Voice Interaction (Recommended)

Use `/chat/voice` for the simplest integration:

1. `MicManager.StartRecording()` -- user speaks
2. `MicManager.StopRecording()` -- saves WAV
3. Send WAV to `/chat/voice` via `multipart/form-data`
4. Display `response_text`, play `audio_base64`

### C# Example

```csharp
private IEnumerator SendVoiceRequest(string wavFilePath)
{
    byte[] audioData = File.ReadAllBytes(wavFilePath);

    WWWForm form = new WWWForm();
    form.AddBinaryData("audio", audioData, "recording.wav", "audio/wav");
    form.AddField("audience", "children");
    form.AddField("rag", "false");
    form.AddField("language", "de");

    // Multi-turn: include conversation history
    if (conversationHistory.Count > 0)
    {
        form.AddField("conversation_history",
            JsonConvert.SerializeObject(conversationHistory));
    }

    UnityWebRequest request = UnityWebRequest.Post(
        sensoriumURL + "/chat/voice", form);
    yield return request.SendWebRequest();

    if (request.result == UnityWebRequest.Result.Success)
    {
        JObject response = JObject.Parse(request.downloadHandler.text);
        string responseText = (string)response["response_text"];
        string audioBase64 = (string)response["audio_base64"];

        avatar.Speak(responseText);
        StartCoroutine(PlayBase64Audio(audioBase64));
    }
}

private IEnumerator PlayBase64Audio(string base64)
{
    byte[] audioBytes = Convert.FromBase64String(base64);
    string tempPath = Path.Combine(
        Application.temporaryCachePath, "owl_response.mp3");
    File.WriteAllBytes(tempPath, audioBytes);

    using (var www = UnityWebRequestMultimedia.GetAudioClip(
        "file://" + tempPath, AudioType.MPEG))
    {
        yield return www.SendWebRequest();
        if (www.result == UnityWebRequest.Result.Success)
        {
            AudioClip clip = DownloadHandlerAudioClip.GetContent(www);
            audioSource.clip = clip;
            audioSource.Play();
        }
    }
}
```

> **Note:** If `AudioType.MPEG` doesn't work on the target platform, consider converting server-side to WAV.

### Conversation History

For multi-turn dialogue, maintain a list and pass it as a form field:

```csharp
List<Dictionary<string, string>> history = new List<Dictionary<string, string>>();

// After each exchange:
history.Add(new Dictionary<string, string> { {"role","user"}, {"content",userText} });
history.Add(new Dictionary<string, string> { {"role","assistant"}, {"content",responseText} });

// Pass as form field:
form.AddField("conversation_history", JsonConvert.SerializeObject(history));
```

### Tag Parsing

Reuse existing tag parsing logic from `GeminiCommunicator.cs`:

```csharp
int start = responseText.IndexOf("<tag>");
int end = responseText.IndexOf("</tag>");
if (start >= 0 && end > start)
{
    string json = responseText.Substring(start + 5, end - start - 5);
    JObject tag = JObject.Parse(json);
    SceneController.ShowPOI(
        tag["category"].ToObject<AvatarController.POI>(),
        tag["tag"].ToObject<AvatarController.DetailPoint>());
}
```

---

## Testing

```bash
# Health check
curl http://localhost:8888/health

# Voice pipeline
curl -X POST http://localhost:8888/chat/voice \
  -F "audio=@recording.wav" \
  -F "audience=children" \
  -F "language=de"
```

Interactive demo: `http://localhost:8888/demo`

Full test suite: `bash curl_examples.sh`
