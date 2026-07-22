"""Health, root, and demo endpoints."""

import logging
from typing import Dict, Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

logger = logging.getLogger(__name__)
router = APIRouter()

VERSION = "3.3.0"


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
        speech_info["tts_voices"] = state.speech_service.DEFAULT_VOICES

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
            "provider": "runpod",
            "endpoint": state.llm_api_url,
            "model": state.model_name,
            "ready": True,
        },
        "rag": rag_info,
        "speech": speech_info,
        "image_service": image_info,
        "audience_profiles": ["children", "students", "adults", "experts"],
    }


@router.get("/demo")
async def demo():
    """Redirect to the demo UI."""
    return RedirectResponse(url="/static/index.html")
