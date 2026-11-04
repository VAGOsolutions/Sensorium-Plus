"""Health, root, and demo endpoints."""

import asyncio
import logging
import os
import time
from typing import Dict, Any, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from services.embedding_client import (
    DEFAULT_BACKEND as DEFAULT_EMBEDDING_BACKEND,
    _BACKEND_DEFAULTS as EMBEDDING_BACKEND_DEFAULTS,
)

logger = logging.getLogger(__name__)
router = APIRouter()

VERSION = "3.5.0"

# Per-probe timeout for /health/models. Short so one dead endpoint can't stall
# the whole dashboard; all probes run concurrently.
PROBE_TIMEOUT = 6.0


def _redact(url: Optional[str]) -> Optional[str]:
    """Strip any credentials and query from a URL for safe display."""
    if not url:
        return url
    try:
        parts = urlsplit(url)
        netloc = parts.hostname or ""
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return url


def _location(url: Optional[str]) -> str:
    """Where an HTTP-served model runs, judged by its URL's host.

    Loopback addresses and single-label hosts (compose service names such as
    ``image_service``) are on this machine: "local". Anything else is "remote".
    """
    if not url:
        return "unknown"
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return "remote"
    if host in ("localhost", "::1") or host.startswith("127.") or (host and "." not in host and ":" not in host):
        return "local"
    return "remote"


def _result(name: str, provider: str, location: str, endpoint: Optional[str],
            status: str, latency_ms: Optional[float], detail: str = "") -> dict:
    """One model's health.

    provider: who serves it (vllm / runpod / edge-tts / faster-whisper / image-service)
    location: where it runs (local / remote / cloud)
    """
    return {
        "name": name,
        "provider": provider,
        "location": location,
        "endpoint": _redact(endpoint),
        "status": status,  # "up" | "down" | "unknown"
        "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
        "detail": detail,
    }


async def _probe_llm(state) -> dict:
    url = state.llm_api_url
    if not url:
        return _result("llm", "vllm", "remote", None, "unknown", None, "LLM_API_URL not set")
    key = getattr(state, "llm_api_key", None)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # A keyed endpoint is a proxy; a bare one is the vLLM server itself.
    provider = "litellm" if key else "vllm"
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            r = await client.get(f"{url.rstrip('/')}/v1/models", headers=headers)
        ms = (time.perf_counter() - start) * 1000
        if r.status_code == 200:
            return _result("llm", provider, _location(url), url, "up", ms, f"model={state.model_name}")
        return _result("llm", provider, _location(url), url, "down", ms, f"HTTP {r.status_code}")
    except Exception as e:
        ms = (time.perf_counter() - start) * 1000
        return _result("llm", provider, _location(url), url, "down", ms, type(e).__name__)


async def _probe_embedding(state) -> dict:
    # Report against the live client when RAG initialized, so the dashboard
    # reflects the backend actually in use rather than re-reading env.
    client_obj = getattr(state, "embedding_model", None)
    if client_obj is not None:
        backend = getattr(client_obj, "backend", "unknown")
        url = getattr(client_obj, "endpoint_url", None)
        model = getattr(client_obj, "model", None)
        headers = client_obj._headers()

        # The local backend has no HTTP endpoint; exercise it in-process instead.
        if backend == "local":
            start = time.perf_counter()
            try:
                vec = await asyncio.to_thread(client_obj.encode, ["ping"])
                ms = (time.perf_counter() - start) * 1000
                dim = len(vec[0]) if len(vec) else 0
                return _result("embedding", backend, "local", url, "up", ms,
                               f"model={model} dim={dim}")
            except Exception as e:
                ms = (time.perf_counter() - start) * 1000
                return _result("embedding", backend, "local", url, "down", ms,
                               f"{type(e).__name__}: {e}"[:120])
    else:
        backend = (os.getenv("EMBEDDING_BACKEND") or DEFAULT_EMBEDDING_BACKEND).lower()
        defaults = EMBEDDING_BACKEND_DEFAULTS.get(backend, {})
        url = os.getenv("EMBEDDING_API_URL") or os.getenv(defaults.get("url_env", ""))
        model = os.getenv("EMBEDDING_MODEL") or defaults.get("model")
        key = os.getenv("EMBEDDING_API_KEY") or os.getenv(defaults.get("key_env", ""))
        headers = {"Authorization": f"Bearer {key}"} if key else {}

    if not url:
        return _result("embedding", backend, "remote", None, "unknown", None, "embedding endpoint not set")

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            r = await client.post(
                f"{url.rstrip('/')}/v1/embeddings",
                headers=headers,
                json={"model": model, "input": ["ping"]},
            )
        ms = (time.perf_counter() - start) * 1000
        if r.status_code == 200:
            return _result("embedding", backend, _location(url), url, "up", ms, f"model={model}")
        return _result("embedding", backend, _location(url), url, "down", ms, f"HTTP {r.status_code}")
    except Exception as e:
        ms = (time.perf_counter() - start) * 1000
        return _result("embedding", backend, _location(url), url, "down", ms, type(e).__name__)


async def _probe_stt(state) -> dict:
    svc = state.speech_service
    if svc is None:
        return _result("stt", "unknown", "unknown", None, "down", None, "speech service not initialized")
    backend = getattr(svc, "stt_backend", "local")
    if backend == "remote":
        client = getattr(svc, "stt_client", None)
        url = getattr(client, "base_url", None)
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as c:
                # OpenAI-compatible servers expose /v1/models; treat any non-5xx as reachable.
                r = await c.get(f"{url}/v1/models", headers=client._headers())
            ms = (time.perf_counter() - start) * 1000
            status = "up" if r.status_code < 500 and r.status_code != 404 else "down"
            return _result("stt", "openai-compatible", _location(url), url, status, ms, f"HTTP {r.status_code}")
        except Exception as e:
            ms = (time.perf_counter() - start) * 1000
            return _result("stt", "openai-compatible", _location(url), url, "down", ms, type(e).__name__)
    # local faster-whisper: healthy iff the model object is loaded in-process
    loaded = getattr(svc, "whisper_model", None) is not None
    return _result("stt", "faster-whisper", "local", None, "up" if loaded else "down", None,
                   "faster-whisper loaded" if loaded else "whisper model not loaded")


async def _probe_tts(state) -> dict:
    svc = state.speech_service
    if svc is None:
        return _result("tts", "unknown", "unknown", None, "down", None, "speech service not initialized")
    backend = getattr(svc, "tts_backend", "local")
    if backend == "remote":
        client = getattr(svc, "tts_client", None)
        url = getattr(client, "base_url", None)
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as c:
                r = await c.get(f"{url}/v1/models", headers=client._headers())
            ms = (time.perf_counter() - start) * 1000
            status = "up" if r.status_code < 500 and r.status_code != 404 else "down"
            return _result("tts", "openai-compatible", _location(url), url, status, ms, f"HTTP {r.status_code}")
        except Exception as e:
            ms = (time.perf_counter() - start) * 1000
            return _result("tts", "openai-compatible", _location(url), url, "down", ms, type(e).__name__)
    # local edge-tts is a Microsoft cloud service, not an in-process model.
    return _result("tts", "edge-tts", "cloud", None, "up", None, "edge-tts (Microsoft cloud)")


async def _probe_runpod_stt(state) -> Optional[dict]:
    """Independent monitor for the RunPod STT pod (regardless of active backend)."""
    url = os.getenv("RUNPOD_STT_URL")
    if not url:
        return None
    key = os.getenv("RUNPOD_SPEECH_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    base = url.rstrip("/")
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            # OpenAI-compatible transcription servers expose /v1/models; a live pod
            # answers it, a stopped pod 404s on every path (proxy up, backend down).
            r = await client.get(f"{base}/v1/models", headers=headers)
        ms = (time.perf_counter() - start) * 1000
        status = "up" if (r.status_code < 500 and r.status_code != 404) else "down"
        return _result("runpod-stt", "runpod", _location(url), url, status, ms, f"HTTP {r.status_code}")
    except Exception as e:
        ms = (time.perf_counter() - start) * 1000
        return _result("runpod-stt", "runpod", _location(url), url, "down", ms, type(e).__name__)


async def _probe_runpod_tts(state) -> Optional[dict]:
    """Independent monitor for the RunPod TTS pod; also reports available voices."""
    url = os.getenv("RUNPOD_TTS_URL")
    if not url:
        return None
    key = os.getenv("RUNPOD_SPEECH_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    base = url.rstrip("/")
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            # This TTS server exposes GET /v1/audio/speech/voices — ideal liveness probe.
            r = await client.get(f"{base}/v1/audio/speech/voices", headers=headers)
        ms = (time.perf_counter() - start) * 1000
        if r.status_code == 200:
            detail = "reachable"
            try:
                payload = r.json()
                voices = payload.get("voices", payload) if isinstance(payload, dict) else payload
                if isinstance(voices, list):
                    detail = f"{len(voices)} voices"
            except Exception:
                pass
            return _result("runpod-tts", "runpod", _location(url), url, "up", ms, detail)
        status = "up" if (r.status_code < 500 and r.status_code != 404) else "down"
        return _result("runpod-tts", "runpod", _location(url), url, status, ms, f"HTTP {r.status_code}")
    except Exception as e:
        ms = (time.perf_counter() - start) * 1000
        return _result("runpod-tts", "runpod", _location(url), url, "down", ms, type(e).__name__)


async def _probe_clip(state) -> dict:
    url = state.image_service_url
    if not url:
        return _result("clip", "image-service", "local", None, "unknown", None, "IMAGE_SERVICE_URL not set")
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            r = await client.get(f"{url.rstrip('/')}/stats")
        ms = (time.perf_counter() - start) * 1000
        if r.status_code == 200:
            indexed = r.json().get("indexed_images")
            return _result("clip", "image-service", _location(url), url, "up", ms, f"indexed_images={indexed}")
        return _result("clip", "image-service", _location(url), url, "down", ms, f"HTTP {r.status_code}")
    except Exception as e:
        ms = (time.perf_counter() - start) * 1000
        return _result("clip", "image-service", _location(url), url, "down", ms, type(e).__name__)


@router.get("/")
async def root():
    return {"message": "Museum Chat API with RAG and Speech", "version": VERSION}


@router.get("/health")
async def health(request: Request):
    """
    Health check endpoint.

    Returns the operational status of all subsystems (LLM, RAG, Speech, Image Service).
    """
    state = request.app.state.shared

    rag_info = {
        "enabled": state.vector_store is not None,
        "vector_store": state.vector_store is not None,
        "embedding_model": state.embedding_model is not None,
    }

    if state.vector_store is not None:
        try:
            collection_name = "museum_text"
            count = state.vector_store.count(collection_name).count
            rag_info["collection"] = {
                "name": collection_name,
                "count": count,
            }
        except Exception as e:
            logger.warning(f"Could not get collection info: {e}")
            rag_info["collection"] = None

    speech_info: Dict[str, Any] = {
        "stt_enabled": state.speech_service is not None,
        "tts_enabled": state.speech_service is not None,
    }
    if state.speech_service is not None:
        speech_info["stt_language"] = state.speech_service.default_language
        svc = state.speech_service
        # The voice each audience actually gets, not the edge-tts table: with
        # TTS_DEFAULT_VOICE set (the self-hosted TTS), every audience uses it.
        speech_info["tts_voices"] = {a: svc.get_voice_for_audience(a) for a in svc.DEFAULT_VOICES}
        client = getattr(svc, "tts_client", None)
        if getattr(svc, "tts_backend", "local") == "remote" and client is not None:
            speech_info["tts_available_voices"] = await client.list_voices()

    image_info: Dict[str, Any] = {
        "configured": bool(state.image_service_url),
        "url": state.image_service_url,
    }
    if state.image_service_url:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                probe = await client.get(f"{state.image_service_url}/stats")
            image_info["reachable"] = probe.status_code == 200
            if probe.status_code == 200:
                image_info["indexed_images"] = probe.json().get("indexed_images")
        except Exception:
            image_info["reachable"] = False

    return {
        "status": "healthy",
        "version": VERSION,
        "endpoints": [
            "GET  /health",
            "POST /chat/stream",
            "POST /chat/voice",
            "POST /speech/transcribe",
            "POST /speech/synthesize",
            "POST /images/search",
            "GET  /demo",
        ],
        "llm": {
            # A keyed endpoint is a proxy; a bare one is the vLLM server itself.
            "provider": "litellm" if getattr(state, "llm_api_key", None) else "vllm",
            "endpoint": state.llm_api_url,
            "model": state.model_name,
            "ready": True,
        },
        "rag": rag_info,
        "speech": speech_info,
        "image_service": image_info,
        "audience_profiles": ["children", "students", "adults", "experts"],
    }


@router.get("/health/models")
async def health_models(request: Request):
    """Live model-service health: actually probes each model endpoint.

    Unlike /health (which reports whether clients are configured), this pings
    the real endpoints concurrently and reports up/down + latency for each of
    LLM, embedding, STT, TTS, and CLIP. Use it to see immediately which model
    is down. Credentials are never included in the response.
    """
    state = request.app.state.shared

    probes = await asyncio.gather(
        _probe_llm(state),
        _probe_embedding(state),
        _probe_stt(state),
        _probe_tts(state),
        _probe_clip(state),
        _probe_runpod_stt(state),
        _probe_runpod_tts(state),
        return_exceptions=True,
    )

    models = []
    for p in probes:
        if p is None:
            continue  # optional monitor not configured (no URL set)
        if isinstance(p, Exception):
            models.append(_result("unknown", "unknown", "unknown", None, "down", None, type(p).__name__))
        else:
            models.append(p)

    up = sum(1 for m in models if m["status"] == "up")
    down = sum(1 for m in models if m["status"] == "down")
    return {
        "summary": {"total": len(models), "up": up, "down": down},
        "models": models,
    }


@router.get("/demo")
async def demo():
    """Redirect to the demo UI."""
    return RedirectResponse(url="/static/index.html")
