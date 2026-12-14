"""
OpenAI-compatible STT server around Cohere Transcribe 2 on Apple Silicon MLX (`mlx-audio`).

Mirrors the NVIDIA `vllm/vllm-openai:cohere-asr-v2` container's API so the Docker
backend (`RemoteSTTClient`) talks to both identically:
  POST /v1/audio/transcriptions   multipart (file, model, language, response_format) -> JSON
  GET  /v1/models                 liveness probe used by the backend's health dashboard
"""

import asyncio
import io
import logging
import os
import subprocess
import time
import wave
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("stt_service")

MODEL_ID = os.getenv("STT_MODEL", "mlx-community/cohere-transcribe-2.0-8bit")
SERVED_MODEL_NAME = os.getenv("STT_SERVED_NAME", "cohere")
DEFAULT_LANGUAGE = os.getenv("STT_DEFAULT_LANGUAGE", "de")
TARGET_SR = 16000


def decode_audio_to_float32(audio_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode any audio container (webm, wav, mp3, ogg, m4a) to 16 kHz mono float32 via ffmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "wav",
            "-acodec", "pcm_s16le",
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise ValueError(f"ffmpeg failed to decode audio: {err or 'empty output'}")

    with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    wav = pcm.astype(np.float32) / 32768.0
    duration = len(wav) / float(TARGET_SR)
    return wav, duration


@asynccontextmanager
async def lifespan(app: FastAPI):
    from mlx_audio.stt.utils import load_model

    logger.info(f"Loading MLX STT model: {MODEL_ID}")
    model = load_model(MODEL_ID)

    # Short silent warmup to compile MLX Metal graphs once at startup.
    t0 = time.perf_counter()
    try:
        silent = np.zeros(int(TARGET_SR * 0.5), dtype=np.float32)
        _ = model.generate(silent, sample_rate=TARGET_SR, language=DEFAULT_LANGUAGE, max_tokens=16)
        logger.info(f"MLX STT warmup complete in {time.perf_counter() - t0:.2f}s")
    except Exception as e:
        logger.warning(f"MLX STT warmup skipped: {e}")

    app.state.model = model
    app.state.lock = asyncio.Lock()
    logger.info(f"Ready (engine=mlx, model={MODEL_ID}, served_as={SERVED_MODEL_NAME}, lang={DEFAULT_LANGUAGE})")
    yield


app = FastAPI(title="Cohere Transcribe 2 MLX STT Service", lifespan=lifespan)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default=""),
    language: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
):
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")

    try:
        wav, duration = await asyncio.to_thread(decode_audio_to_float32, audio_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    lang = (language or DEFAULT_LANGUAGE or "auto").strip()
    t0 = time.perf_counter()
    async with app.state.lock:
        result = await asyncio.to_thread(
            app.state.model.generate,
            wav,
            sample_rate=TARGET_SR,
            language=lang,
        )
    wall = time.perf_counter() - t0
    rtf = wall / duration if duration > 0 else 0.0

    text = (getattr(result, "text", None) or "").strip()
    detected_lang = getattr(result, "language", None) or lang
    raw_segments = getattr(result, "segments", None) or []
    segments = [
        {
            "start": round(float(s.get("start", 0.0)), 2),
            "end": round(float(s.get("end", duration)), 2),
            "text": (s.get("text") or "").strip(),
        }
        for s in raw_segments
        if isinstance(s, dict)
    ]

    logger.info(
        f"Transcribed {duration:.2f}s audio in {wall:.2f}s (RTF={rtf:.2f}, lang={detected_lang}): "
        f"'{text[:80]}'"
    )

    if response_format == "text":
        return text

    return {
        "text": text,
        "language": detected_lang,
        "duration": round(duration, 2),
        "segments": segments,
    }


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {"id": SERVED_MODEL_NAME, "object": "model", "root": MODEL_ID},
            {"id": MODEL_ID, "object": "model", "root": MODEL_ID},
        ],
    }
