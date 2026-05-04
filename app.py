#!/usr/bin/env python3
"""
Museum Chat API with RAG and Speech — Application entrypoint.

All endpoint handlers live in routers/.
Shared state and init logic live in state.py.
Pydantic models live in models.py.
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware
from dotenv import load_dotenv

from services.database import init_db
from services.session_service import SessionService
from services.state import (
    AppState,
    initialize_rag_system,
    initialize_speech_service,
    preload_few_shot_messages,
)
from routers import health, chat, speech, images, session

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB, load models, build state. Shutdown: log."""
    logger.info("Starting Museum Chat API with RAG...")

    await init_db()
    logger.info("SQLite database initialized")
    session_service = SessionService()
    
    llm_api_url = os.getenv("LLM_API_URL")
    model_name = os.getenv("MODEL_NAME")
    llm_timeout = float(os.getenv("LLM_TIMEOUT", "120"))
    llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    llm_top_p = float(os.getenv("LLM_TOP_P", "0.9"))
    llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "512"))
    rag_n_results = int(os.getenv("RAG_N_RESULTS", "3"))
    rag_distance_threshold = float(os.getenv("RAG_DISTANCE_THRESHOLD", "25.0"))
    logger.info(f"LLM API URL: {llm_api_url}")
    logger.info(f"Model Name: {model_name}")
    
    vector_store, embedding_model = initialize_rag_system()
    few_shot_cache = preload_few_shot_messages()
    speech_svc = initialize_speech_service()

    image_service_url = os.getenv("IMAGE_SERVICE_URL")
    if image_service_url:
        logger.info(f"Image service URL: {image_service_url}")
    else:
        logger.warning("IMAGE_SERVICE_URL not set — /images/search will be unavailable")

    app.state.shared = AppState(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_api_url=llm_api_url,
        model_name=model_name,
        llm_timeout=llm_timeout,
        llm_temperature=llm_temperature,
        llm_top_p=llm_top_p,
        llm_max_tokens=llm_max_tokens,
        rag_n_results=rag_n_results,
        rag_distance_threshold=rag_distance_threshold,
        few_shot_cache=few_shot_cache,
        speech_service=speech_svc,
        session_service=session_service,
        image_service_url=image_service_url,
    )
    
    logger.info("App state initialized successfully")
    yield
    logger.info("Shutting down Museum Chat API...")


# ── App factory ─────────────────────────────────────────────────────────────


app = FastAPI(
    lifespan=lifespan,
    title="Museum Chat API",
    description="""\
Sensorium Backend

Visitors can ask questions about exhibits via **text** or **voice**, and the owl responds
with audience-adapted answers, optionally enriched by RAG retrieval from the museum knowledge base.

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Check backend readiness (LLM, RAG, Speech) |
| `POST /chat/stream` | Text chat with SSE streaming |
| `POST /chat/voice` | Voice pipeline: Audio in → STT → LLM → TTS → Audio + Text out |
| `POST /speech/transcribe` | Standalone STT: audio file → transcribed text |
| `POST /speech/synthesize` | Standalone TTS: text → base64 MP3 |
| `POST /images/search` | Search museum exhibit images by text query (proxies to image service) |

## Audience Profiles

`children` · `students` · `adults` · `experts` — each adapts language complexity and TTS voice.
    """,
    version="3.2.0",
)


# ── Middleware ───────────────────────────────────────────────────────────────


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LimitUploadSizeMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_upload_size: int):
        super().__init__(app)
        self.max_upload_size = max_upload_size

    async def dispatch(self, request: Request, call_next):
        if request.method == "POST":
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > self.max_upload_size:
                return JSONResponse(
                    {"error": "Request too large", "error_type": "request_too_large"},
                    status_code=413,
                )
        return await call_next(request)


app.add_middleware(LimitUploadSizeMiddleware, max_upload_size=6 * 1024 * 1024)


# ── Exception handlers ──────────────────────────────────────────────────────


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation Error",
            "detail": str(exc),
            "error_type": "validation_error",
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "error_type": "internal_error",
        },
    )


# ── Routers ─────────────────────────────────────────────────────────────────


app.include_router(health.router)
app.include_router(chat.router, prefix="/chat", tags=["Chat"])
app.include_router(speech.router, prefix="/speech", tags=["Speech"])
app.include_router(images.router, prefix="/images", tags=["Images"])
app.include_router(session.router, prefix="/session", tags=["Session"])


# ── Static files & Demo UI ──────────────────────────────────────────────────


app.mount("/static", StaticFiles(directory="static", html=True), name="static")


# ── Entrypoint ──────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8888")),
    )
