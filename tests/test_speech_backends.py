"""Unit tests for STT/TTS backend selection and remote clients.

Mocked — no live endpoints, no faster-whisper/edge-tts model loading.
Verifies the service dispatches to the right backend and preserves the
public return contract that routers (chat.py, speech.py, health.py) rely on.
"""

import asyncio

import httpx
import pytest

from services.remote_speech_client import RemoteSTTClient, RemoteTTSClient
from services.speech_service import SpeechService


# ── Fakes ────────────────────────────────────────────────────────────────────

class FakeRemoteSTT:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio_bytes, language=None):
        self.calls.append((audio_bytes, language))
        return {
            "text": "hallo welt",
            "language": language or "de",
            "language_probability": 0.99,
            "duration": 1.23,
            "segments": [{"start": 0.0, "end": 1.23, "text": "hallo welt"}],
        }


class FakeRemoteTTS:
    audio_format = "mp3"

    def __init__(self):
        self.calls = []

    async def synthesize_base64(self, text, voice):
        self.calls.append((text, voice))
        return "QUJD"  # base64 of "ABC"


# ── Backend dispatch ─────────────────────────────────────────────────────────

def test_remote_stt_dispatch_preserves_contract():
    stt = FakeRemoteSTT()
    svc = SpeechService(stt_backend="remote", tts_backend="local", stt_client=stt)
    # tts_backend=local must not load whisper for STT=remote
    assert svc.whisper_model is None

    result = svc.transcribe(b"audiobytes", language="de")
    assert result["text"] == "hallo welt"
    assert result["language"] == "de"
    assert "duration" in result and "segments" in result
    assert stt.calls == [(b"audiobytes", "de")]


def test_remote_tts_dispatch_preserves_contract():
    tts = FakeRemoteTTS()
    # Both remote so the test never loads faster-whisper/edge-tts.
    svc = SpeechService(stt_backend="remote", tts_backend="remote",
                        stt_client=FakeRemoteSTT(), tts_client=tts)

    # clean_for_tts strips <tag>…</tag> markup and collapses whitespace.
    result = asyncio.run(svc.synthesize(text="Hallo <tag>x</tag>  Welt", audience="adults"))
    assert result["audio_base64"] == "QUJD"
    assert result["audio_format"] == "mp3"
    assert result["voice"] == SpeechService.DEFAULT_VOICES["adults"]
    assert result["text_length"] > 0
    # remote client must receive the cleaned text, not the raw markup
    sent_text, sent_voice = tts.calls[0]
    assert sent_text == "Hallo Welt"
    assert sent_voice == SpeechService.DEFAULT_VOICES["adults"]


def test_remote_backend_requires_client():
    with pytest.raises(ValueError):
        SpeechService(stt_backend="remote")
    with pytest.raises(ValueError):
        SpeechService(tts_backend="remote", stt_backend="remote", stt_client=FakeRemoteSTT())


def test_empty_text_short_circuits_remote_tts():
    tts = FakeRemoteTTS()
    svc = SpeechService(stt_backend="remote", tts_backend="remote",
                        stt_client=FakeRemoteSTT(), tts_client=tts)
    result = asyncio.run(svc.synthesize(text="   ", audience="adults"))
    assert result["audio_base64"] == ""
    assert result["text_length"] == 0
    assert tts.calls == []  # endpoint must NOT be called for empty text


# ── Remote client wire format (MockTransport injected into the real client) ────

def test_remote_stt_client_parses_verbose_json(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={
            "text": "  hello  ",
            "language": "en",
            "duration": 2.0,
            "segments": [{"start": 0, "end": 2, "text": " hello "}],
        })

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **k: orig_client(transport=transport, timeout=k.get("timeout")),
    )

    client = RemoteSTTClient(endpoint_url="https://x/", api_key="k")
    result = client.transcribe(b"audiobytes", language="de")

    assert captured["path"] == "/v1/audio/transcriptions"
    assert captured["auth"] == "Bearer k"
    # client must strip whitespace and normalize the contract
    assert result["text"] == "hello"
    assert result["language"] == "en"
    assert result["duration"] == 2.0
    assert result["segments"][0]["text"] == "hello"


def test_remote_stt_client_falls_back_from_verbose_json_to_json(monkeypatch):
    formats_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body_text = request.content.decode("utf-8", errors="ignore")
        if "verbose_json" in body_text:
            formats_seen.append("verbose_json")
            return httpx.Response(400, text="Currently do not support verbose_json for cohere")
        formats_seen.append("json")
        return httpx.Response(200, json={"text": "  Hallo Museum  "})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **k: orig_client(transport=transport, timeout=k.get("timeout")),
    )

    client = RemoteSTTClient(endpoint_url="http://stt:8003", model="cohere", response_format="verbose_json")
    r1 = client.transcribe(b"audiobytes", language="de")
    assert r1["text"] == "Hallo Museum"
    assert r1["language"] == "de"
    assert r1["segments"] == []
    assert formats_seen == ["verbose_json", "json"]

    # Subsequent call should go straight to json without another 400 round-trip.
    r2 = client.transcribe(b"audiobytes", language="de")
    assert r2["text"] == "Hallo Museum"
    assert formats_seen == ["verbose_json", "json", "json"]


def test_remote_tts_client_builds_openai_body(monkeypatch):
    import json
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"MP3BYTES")

    transport = httpx.MockTransport(handler)
    orig_async = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda *a, **k: orig_async(transport=transport, timeout=k.get("timeout")),
    )

    client = RemoteTTSClient(endpoint_url="https://y", api_key="k", model="qwen3-tts")
    b64 = asyncio.run(client.synthesize_base64(text="hi", voice="v1"))

    import base64
    assert base64.b64decode(b64) == b"MP3BYTES"
    assert captured["path"] == "/v1/audio/speech"
    assert captured["body"] == {
        "model": "qwen3-tts", "input": "hi", "voice": "v1", "response_format": "mp3",
    }
