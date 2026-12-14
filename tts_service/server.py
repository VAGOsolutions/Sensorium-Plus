"""
OpenAI-compatible TTS server around Qwen3-TTS Base (voice cloning).

The backend's RemoteTTSClient talks to this exactly like any other speech endpoint:
  POST /v1/audio/speech         {model, input, voice, response_format} -> audio bytes
  GET  /v1/audio/speech/voices  available voice ids
  GET  /v1/models               liveness probe used by the backend's health dashboard

Base has no preset speakers: every voice is a reference clip in VOICES_DIR, as
<id>.wav plus <id>.txt holding its exact transcript. Without a .txt the voice is
cloned from the speaker embedding alone (x-vector mode), which sounds less close.
Clone prompts are built once at startup, so a request only pays for generation.
"""

import asyncio
import io
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

# Allow unsupported PyTorch MPS ops (e.g. certain audio/STFT kernels) to fall back
# cleanly to CPU instead of crashing on Apple Silicon. Must be set before importing torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import wave
import soundfile as sf
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from huggingface_hub import snapshot_download
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("tts_service")

def _resolve_device() -> str:
    requested = os.getenv("TTS_DEVICE", "auto").strip().lower()
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(device: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    requested = os.getenv("TTS_DTYPE", "").strip().lower()
    if requested in mapping:
        return mapping[requested]
    return torch.bfloat16


def _resolve_voices_dir() -> Path:
    env_dir = os.getenv("VOICES_DIR")
    if env_dir:
        return Path(env_dir)
    docker_dir = Path("/app/voices")
    if docker_dir.is_dir():
        return docker_dir
    return Path(__file__).resolve().parent / "voices"


MODEL_ID = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
LANGUAGE = os.getenv("TTS_LANGUAGE", "german")
DEVICE = _resolve_device()
DTYPE = _resolve_dtype(DEVICE)
VOICES_DIR = _resolve_voices_dir()
# Requests naming an unknown voice get this one.
DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "children_voice")

# Map backend audience names and legacy edge-tts defaults to local voice files.
VOICE_ALIASES = {
    "children": "children_voice",
    "de-DE-AmalaNeural": "children_voice",
    "students": "student_voice_david",
    "de-DE-KatjaNeural": "student_voice_david",
    "adults": "adult_voice_daryoush",
    "de-DE-ConradNeural": "adult_voice_daryoush",
    "experts": "adult_voice_daryoush",
    "de-DE-KillianNeural": "adult_voice_daryoush",
}

MEDIA_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav"}


class SpeechRequest(BaseModel):
    input: str
    voice: str = ""
    model: str = ""
    response_format: str = "mp3"


def load_voices(model: Qwen3TTSModel) -> dict:
    voices = {}
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        ref_text = txt.read_text(encoding="utf-8").strip() if txt.exists() else None
        voices[wav.stem] = model.create_voice_clone_prompt(
            ref_audio=str(wav),
            ref_text=ref_text,
            x_vector_only_mode=ref_text is None,
        )
        logger.info(f"Voice '{wav.stem}' loaded ({'ICL' if ref_text else 'x-vector only'})")
    return voices


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Resolve to a local snapshot first: with HF_HUB_OFFLINE=1 this is a cache lookup,
    # and a local path keeps qwen-tts from fetching speech_tokenizer/ from the hub again.
    path = snapshot_download(MODEL_ID)
    logger.info(f"Loading {MODEL_ID} on {DEVICE} (dtype={DTYPE})")
    model = Qwen3TTSModel.from_pretrained(
        path, device_map=DEVICE, dtype=DTYPE, attn_implementation="sdpa"
    )
    voices = load_voices(model)
    if not voices:
        raise RuntimeError(f"No reference voices in {VOICES_DIR} (expected <id>.wav + <id>.txt)")
    default = DEFAULT_VOICE if DEFAULT_VOICE in voices else next(iter(voices))

    app.state.model = model
    app.state.voices = voices
    app.state.default_voice = default
    # One GPU, one generation at a time; the rest queue here instead of fighting for VRAM.
    app.state.lock = asyncio.Lock()
    logger.info(f"Ready: voices={list(voices)}, default={default}, language={LANGUAGE}")
    yield


app = FastAPI(title="Qwen3-TTS Service", lifespan=lifespan)


def encode(wav, sr: int, fmt: str) -> bytes:
    wav_np = np.asarray(wav, dtype=np.float32)
    wav_np = np.clip(wav_np, -1.0, 1.0)
    pcm_16 = (wav_np * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)       # Mono
        wf.setsampwidth(2)       # 16-bit PCM
        wf.setframerate(sr)      # Sample rate (24000)
        wf.writeframes(pcm_16.tobytes())

    wav_bytes = buf.getvalue()
    if fmt == "wav":
        return wav_bytes

    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-f", "mp3", "-b:a", "128k", "pipe:1"],
        input=wav_bytes, capture_output=True, check=True,
    )
    return proc.stdout


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    if not req.input.strip():
        raise HTTPException(status_code=400, detail="input is empty")
    fmt = req.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(status_code=400, detail=f"response_format must be one of {list(MEDIA_TYPES)}")

    requested_voice = VOICE_ALIASES.get(req.voice, req.voice)
    voice = requested_voice if requested_voice in app.state.voices else app.state.default_voice
    if req.voice and voice != req.voice:
        logger.info(f"Mapped voice '{req.voice}' -> '{voice}'")

    async with app.state.lock:
        wavs, sr = await asyncio.to_thread(
            app.state.model.generate_voice_clone,
            text=req.input,
            language=LANGUAGE,
            voice_clone_prompt=app.state.voices[voice],
        )
    audio = await asyncio.to_thread(encode, wavs[0], sr, fmt)
    logger.info(f"Synthesized {len(req.input)} chars with '{voice}' -> {len(audio)} bytes {fmt}")
    return Response(content=audio, media_type=MEDIA_TYPES[fmt])


@app.get("/v1/audio/speech/voices")
async def list_voices():
    return {"voices": list(app.state.voices), "default": app.state.default_voice}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
