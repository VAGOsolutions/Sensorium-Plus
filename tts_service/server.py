"""
OpenAI-compatible TTS server around Qwen3-TTS Base (voice cloning).

Supports two hardware-accelerated backends automatically behind the same API:
  - MLX (`mlx-audio`, Apple Silicon macOS): ~0.28 RTF (~1.1s per sentence)
  - PyTorch (`qwen-tts`, NVIDIA CUDA GPU / CPU fallback): ~0.4-0.8 RTF on GPU

Endpoints (matching the backend's RemoteTTSClient):
  POST /v1/audio/speech         {model, input, voice, response_format} -> audio bytes
  GET  /v1/audio/speech/voices  available voice ids
  GET  /v1/models               liveness probe used by the backend's health dashboard

Base has no preset speakers: every voice is a reference clip in VOICES_DIR, as
<id>.wav plus <id>.txt holding its exact transcript. Without a .txt the voice is
cloned from the speaker embedding alone (x-vector mode), which sounds less close.
"""

import asyncio
import importlib.util
import io
import logging
import os
import platform
import subprocess
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

# Allow unsupported PyTorch MPS ops to fall back cleanly if torch+mps is used.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("tts_service")


def _resolve_engine() -> str:
    requested = os.getenv("TTS_ENGINE", "auto").strip().lower()
    if requested in ("mlx", "torch"):
        return requested
    if platform.system() == "Darwin" and importlib.util.find_spec("mlx_audio") is not None:
        return "mlx"
    return "torch"


def _resolve_voices_dir() -> Path:
    env_dir = os.getenv("VOICES_DIR")
    if env_dir:
        return Path(env_dir)
    docker_dir = Path("/app/voices")
    if docker_dir.is_dir():
        return docker_dir
    return Path(__file__).resolve().parent / "voices"


ENGINE = _resolve_engine()
DEFAULT_MODEL = (
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit"
    if ENGINE == "mlx"
    else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
)
MODEL_ID = os.getenv("TTS_MODEL", DEFAULT_MODEL)
LANGUAGE = os.getenv("TTS_LANGUAGE", "german")
VOICES_DIR = _resolve_voices_dir()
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


def _max_audio_tokens(text: str) -> int:
    """Cap generated codec tokens proportionally to text length (12 Hz ≈ 12 tok/s)
    so an occasional missed EOS token can never cause a 25-second runaway clip.
    """
    return max(96, min(768, int(len(text) * 1.8) + 64))


# ── Engine loaders & synthesizers ───────────────────────────────────────────

def _load_mlx_engine():
    from mlx_audio.tts.utils import load_model

    logger.info(f"Loading MLX TTS model: {MODEL_ID}")
    model = load_model(MODEL_ID)

    voices = {}
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        ref_text = txt.read_text(encoding="utf-8").strip() if txt.exists() else None
        voices[wav.stem] = {"ref_audio": str(wav), "ref_text": ref_text}
        logger.info(f"Voice '{wav.stem}' registered for MLX ({'ICL' if ref_text else 'x-vector'})")

    if not voices:
        raise RuntimeError(f"No reference voices in {VOICES_DIR} (expected <id>.wav + <id>.txt)")

    default = DEFAULT_VOICE if DEFAULT_VOICE in voices else next(iter(voices))

    # Warm up MLX Metal graphs once at startup so the first live visitor request
    # runs at full speed (~0.28 RTF) instead of paying shader-compile latency.
    t0 = time.perf_counter()
    ref = voices[default]
    _ = list(
        model.generate(
            text="Hallo.",
            lang_code=LANGUAGE,
            ref_audio=ref["ref_audio"],
            ref_text=ref["ref_text"],
            max_tokens=48,
        )
    )
    logger.info(f"MLX warmup complete in {time.perf_counter() - t0:.2f}s")
    return model, voices, default


def _synthesize_mlx(model, voice_entry: dict, text: str) -> tuple[np.ndarray, int]:
    results = list(
        model.generate(
            text=text,
            lang_code=LANGUAGE,
            ref_audio=voice_entry["ref_audio"],
            ref_text=voice_entry["ref_text"],
            max_tokens=_max_audio_tokens(text),
        )
    )
    if not results:
        raise RuntimeError("MLX TTS produced no audio chunks")
    sr = int(results[0].sample_rate)
    chunks = [np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in results]
    return (chunks[0] if len(chunks) == 1 else np.concatenate(chunks)), sr


def _load_torch_engine():
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    requested_device = os.getenv("TTS_DEVICE", "auto").strip().lower()
    if requested_device and requested_device != "auto":
        device = requested_device
    elif torch.cuda.is_available():
        device = "cuda:0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map.get(os.getenv("TTS_DTYPE", "").strip().lower(), torch.bfloat16)

    # Resolve to a local snapshot first: with HF_HUB_OFFLINE=1 this is a cache lookup,
    # and a local path keeps qwen-tts from fetching speech_tokenizer/ from the hub again.
    path = snapshot_download(MODEL_ID)
    logger.info(f"Loading PyTorch TTS model {MODEL_ID} on {device} (dtype={dtype})")
    model = Qwen3TTSModel.from_pretrained(
        path, device_map=device, dtype=dtype, attn_implementation="sdpa"
    )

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

    if not voices:
        raise RuntimeError(f"No reference voices in {VOICES_DIR} (expected <id>.wav + <id>.txt)")

    default = DEFAULT_VOICE if DEFAULT_VOICE in voices else next(iter(voices))
    return model, voices, default


def _synthesize_torch(model, voice_entry, text: str) -> tuple[np.ndarray, int]:
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=LANGUAGE,
        voice_clone_prompt=voice_entry,
        non_streaming_mode=True,
        max_new_tokens=_max_audio_tokens(text),
    )
    return np.asarray(wavs[0], dtype=np.float32), int(sr)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if ENGINE == "mlx":
        model, voices, default = _load_mlx_engine()
    else:
        model, voices, default = _load_torch_engine()

    app.state.engine = ENGINE
    app.state.model = model
    app.state.voices = voices
    app.state.default_voice = default
    # One GPU, one generation at a time; concurrent requests queue cleanly.
    app.state.lock = asyncio.Lock()
    logger.info(
        f"Ready (engine={ENGINE}, model={MODEL_ID}, voices={list(voices)}, "
        f"default={default}, language={LANGUAGE})"
    )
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

    t0 = time.perf_counter()
    synth_fn = _synthesize_mlx if app.state.engine == "mlx" else _synthesize_torch
    async with app.state.lock:
        wav, sr = await asyncio.to_thread(
            synth_fn, app.state.model, app.state.voices[voice], req.input
        )
    audio = await asyncio.to_thread(encode, wav, sr, fmt)
    wall = time.perf_counter() - t0
    dur = len(wav) / sr if sr else 0.0
    rtf = wall / dur if dur > 0 else 0.0
    logger.info(
        f"Synthesized {len(req.input)} chars with '{voice}' ({app.state.engine}) -> "
        f"{len(audio)} bytes {fmt} ({dur:.2f}s audio in {wall:.2f}s, RTF={rtf:.2f})"
    )
    return Response(content=audio, media_type=MEDIA_TYPES[fmt])


@app.get("/v1/audio/speech/voices")
async def list_voices():
    return {"voices": list(app.state.voices), "default": app.state.default_voice}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
