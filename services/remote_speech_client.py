"""
Remote speech clients (OpenAI-compatible RunPod endpoints).

Two thin HTTP clients that mirror the local SpeechService methods so the
service can transparently swap between local (faster-whisper / edge-tts) and
remote (RunPod) backends via configuration.

STT: POST {base}/v1/audio/transcriptions   (multipart, like OpenAI Whisper API)
TTS: POST {base}/v1/audio/speech            (JSON, like OpenAI speech API)
"""

import asyncio
import base64
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


class RemoteSTTClient:
    """OpenAI-compatible speech-to-text client (e.g. faster-whisper-large-v3)."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        model: str = "Systran/faster-whisper-large-v3",
        response_format: str = "verbose_json",
        timeout: float = 120.0,
    ):
        self.base_url = endpoint_url.rstrip("/")
        self.transcribe_endpoint = f"{self.base_url}/v1/audio/transcriptions"
        self.api_key = api_key
        self.model = model
        self.response_format = response_format
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None
        logger.info(
            f"Initialized Remote STT client: {self.base_url} "
            f"(model={model}, response_format={response_format})"
        )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> dict:
        """Transcribe audio, returning the same shape as SpeechService.transcribe.

        Returns dict with: text, language, language_probability, duration, segments.
        Fields not provided by the endpoint degrade gracefully (None / []).
        Automatically falls back from verbose_json to json for vLLM ASR models
        (such as Cohere Transcribe 2) that only support response_format="json".
        """
        data = {"model": self.model, "response_format": self.response_format}
        if language:
            data["language"] = language

        files = {"file": ("audio.wav", audio_bytes, "application/octet-stream")}

        client = self._get_client()
        response = client.post(
            self.transcribe_endpoint,
            headers=self._headers(),
            data=data,
            files=files,
        )
        if (
            response.status_code == 400
            and self.response_format == "verbose_json"
            and "verbose_json" in response.text.lower()
        ):
            logger.info(
                f"Remote STT model '{self.model}' does not support verbose_json — "
                "falling back to response_format='json'"
            )
            self.response_format = "json"
            data["response_format"] = "json"
            response = client.post(
                self.transcribe_endpoint,
                headers=self._headers(),
                data=data,
                files={"file": ("audio.wav", audio_bytes, "application/octet-stream")},
            )

        if response.status_code != 200:
            msg = f"Remote STT error: {response.status_code} - {response.text[:200]}"
            logger.error(msg)
            raise RuntimeError(msg)

        payload = response.json()
        # OpenAI verbose_json: {text, language, duration, segments:[{start,end,text}]}
        segments = [
            {
                "start": round(s.get("start", 0.0), 2),
                "end": round(s.get("end", 0.0), 2),
                "text": (s.get("text") or "").strip(),
            }
            for s in payload.get("segments", []) or []
        ]
        duration = payload.get("duration")
        return {
            "text": (payload.get("text") or "").strip(),
            "language": payload.get("language", language),
            "language_probability": payload.get("language_probability"),
            "duration": round(duration, 2) if isinstance(duration, (int, float)) else None,
            "segments": segments,
        }


class RemoteTTSClient:
    """OpenAI-compatible text-to-speech client (e.g. qwen3-tts)."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        model: str = "qwen3-tts",
        audio_format: str = "mp3",
        timeout: float = 120.0,
    ):
        self.base_url = endpoint_url.rstrip("/")
        self.speech_endpoint = f"{self.base_url}/v1/audio/speech"
        self.voices_endpoint = f"{self.base_url}/v1/audio/speech/voices"
        self.api_key = api_key
        self.model = model
        self.audio_format = audio_format
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop = None
        logger.info(f"Initialized Remote TTS client: {self.base_url} (model={model})")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _get_client(self) -> httpx.AsyncClient:
        """Reuse a persistent HTTP keep-alive client on the current event loop."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._client_loop = loop
        return self._client

    async def synthesize(self, text: str, voice: str) -> bytes:
        """Synthesize speech, returning raw audio bytes (mp3 by default)."""
        body = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": self.audio_format,
        }
        client = self._get_client()
        response = await client.post(
            self.speech_endpoint,
            headers=self._headers(),
            json=body,
        )

        if response.status_code != 200:
            msg = f"Remote TTS error: {response.status_code} - {response.text[:200]}"
            logger.error(msg)
            raise RuntimeError(msg)

        return response.content

    async def synthesize_base64(self, text: str, voice: str) -> str:
        """Synthesize and return base64-encoded audio (matches local TTS output)."""
        audio_bytes = await self.synthesize(text, voice)
        return base64.b64encode(audio_bytes).decode("utf-8")

    async def list_voices(self) -> list:
        """Fetch available voices from the endpoint. Returns [] on failure."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(self.voices_endpoint, headers=self._headers())
            if response.status_code != 200:
                logger.warning(f"Remote TTS voices error: {response.status_code}")
                return []
            payload = response.json()
            # Accept either a bare list or {"voices": [...]}.
            if isinstance(payload, dict):
                return payload.get("voices", []) or []
            return payload or []
        except Exception as e:
            logger.warning(f"Could not list remote TTS voices: {e}")
            return []
