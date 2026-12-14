# Sensorium – Museum Chat API

Backend for **Pfiffikus**, the **Sensorium museum owl** — a voice-enabled German chatbot for museum visitors. Provides concise plain-text chat (strictly 1–2 spoken sentences, cold-start clarification, sanitized streaming output), RAG-enhanced knowledge retrieval, voice interaction (STT + Qwen3-TTS voice cloning), and CLIP museum image search.

## Architecture

```
Unity XR / Web Client ──HTTP──▶ FastAPI Backend (:8888)
                                  ├── STT (Cohere Transcribe 2, :8003 · or faster-whisper local fallback)
                                  │    ├── macOS (MLX):  mlx-audio · mlx-community/cohere-transcribe-2.0-8bit
                                  │    └── NVIDIA CUDA:  vLLM      · CohereLabs/cohere-transcribe-2.0-vllm
                                  ├── LLM (Gemma 4 12B, OpenAI-compatible)
                                  │    ├── macOS (MLX):  mlx-community/gemma-4-12B-it-4bit via vllm serve (:8000)
                                  │    ├── NVIDIA CUDA:  google/gemma-4-12B-it-qat-w4a16-ct via vLLM (:8001)
                                  │    └── pre-filtered image search (native tools + JSON fallback)
                                  ├── TTS (Qwen3-TTS Base voice cloning, :8002 · or edge-tts fallback)
                                  │    ├── macOS (MLX):  mlx-audio · Qwen3-TTS-12Hz-1.7B-Base-6bit (~0.28 RTF)
                                  │    └── NVIDIA CUDA:  qwen-tts  · Qwen3-TTS-12Hz-1.7B-Base (bfloat16)
                                  ├── RAG (Qdrant `museum_text` + Qwen3-Embedding-0.6B, in-process)
                                  └── proxy ──▶ Image Service (:8000 internal / :8001 host)
                                                  └── CLIP embeddings ──▶ Qdrant `clip`

                        Shared Qdrant (:6333) ◀── both `museum_text` & `clip`
```

### Hardware-specific inference frameworks

| Component | macOS (Apple Silicon) | Linux (NVIDIA GPU) |
| --- | --- | --- |
| **Core stack** (`backend`, `qdrant`, `image_service`) | Docker Compose (`docker-compose.yml`) | Docker Compose (`docker-compose.yml --profile gpu` or `docker-compose.gpu.yml`) |
| **Chat LLM** | Native host `scripts/mac_llm.sh` (**MLX**): `mlx-community/gemma-4-12B-it-4bit` (`:8000`) | Docker `vllm/vllm-openai:v0.32.0` (**CUDA**, GPU 1): `google/gemma-4-12B-it-qat-w4a16-ct` (`:8001`) |
| **TTS (`tts_service`)** | Native host `scripts/mac_tts.sh` (**`mlx-audio`**, 6-bit, ~1.1 s/sentence) (`:8002`) | Docker `tts` container (**`qwen-tts` / PyTorch CUDA**, GPU 0, `bfloat16`) (`:8002`) |
| **STT** | Native host `scripts/mac_stt.sh` (**`mlx-audio`**): `mlx-community/cohere-transcribe-2.0-8bit` (`:8003`) | Docker `vllm/vllm-openai:cohere-asr-v2` (**CUDA**, GPU 1): `CohereLabs/cohere-transcribe-2.0-vllm` (`:8003`) |
| **Embeddings** | In-process CPU inside `backend` (`Qwen3-Embedding-0.6B`) | In-process CPU inside `backend` (`Qwen3-Embedding-0.6B`) |

> Docker Desktop on macOS runs a Linux VM without Apple Metal/MLX passthrough, so LLM and TTS run natively on macOS and the Docker backend reaches them via `http://host.docker.internal`. On Linux with NVIDIA GPUs, everything runs inside Docker with CUDA passthrough.

## Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /health` | Backend readiness (LLM, RAG, Speech, Image Service) |
| `GET /health/models` | Live per-model probe (up/down + latency) for the dashboard |
| `POST /chat/stream` | Text chat with sanitized SSE streaming + optional `image` event |
| `POST /chat/voice` | Voice pipeline: Audio → STT → LLM → TTS → Audio + Text + (optional) Image |
| `POST /speech/transcribe` | Standalone STT: audio → text |
| `POST /speech/synthesize` | Standalone TTS: text → base64 MP3 (audience-mapped cloned voices) |
| `POST /images/search` | Museum image search (proxied to image service) |
| `POST /session/create` | Create visitor session |

Audience profiles: `children` · `students` · `adults` · `experts` (each adapts Pfiffikus's language register; all use the single default cloned voice `children_voice`).

## Quick Start

- **Production Dual-GPU (offline):** see **[DEPLOY.md](./DEPLOY.md)** (`bash scripts/gpu_up.sh`)
- **Local Development (macOS Apple Silicon MLX / Linux Dev Compose):** see **[dev-deploy.md](./dev-deploy.md)**

### macOS (Apple Silicon / MLX)

```bash
# 1. Terminal 1 — Start MLX LLM (Gemma 4 12B)
bash scripts/mac_llm.sh

# 2. Terminal 2 — Start MLX Qwen3-TTS (~0.28 RTF)
bash scripts/mac_tts.sh

# 3. Terminal 3 — Start MLX Cohere Transcribe 2 STT (:8003)
bash scripts/mac_stt.sh

# 4. Terminal 4 — Start Docker stack (backend :8888, image_service :8001, qdrant :6333)
[ -f .env ] || cp env.example .env
docker compose up -d --build

# 5. First time only — Import Qdrant snapshots (`museum_text` + `clip`)
QDRANT_URL=http://localhost:6333 uv run --with httpx python scripts/qdrant_snapshot.py import qdrant_snapshots
```

### Linux (NVIDIA Dual-GPU: GPU 1 = Gemma 4 W4A16, GPU 0 = Qwen3-TTS)

```bash
# Online / dev dual-GPU stack:
docker compose --profile gpu up -d --build

# Offline production dual-GPU stack:
bash scripts/gpu_up.sh
```

### Verify & UIs

```bash
curl -s http://localhost:8888/health | python3 -m json.tool
curl -s http://localhost:8888/health/models | python3 -m json.tool
```

- **Swagger UI:** http://localhost:8888/docs
- **Demo UI:** http://localhost:8888/demo — conversation demo (with post-LLM sentence-by-sentence TTS playback) and **Backend Services** health dashboard
- **Image Service:** http://localhost:8001/home

### Common Commands

```bash
docker compose logs -f backend          # follow API logs
docker compose up -d --build backend    # rebuild backend after code/prompt edits
docker compose down                     # stop containers (volumes stay intact)
```

## Layout

```
app.py                # FastAPI entrypoint
routers/              # Endpoint handlers (chat, speech, images, session, health)
services/             # Business logic (RAG, speech, sessions, sanitizer, image tools)
prompts/              # Audience-adapted German Pfiffikus system prompts & few-shots
tts_service/          # Dual-engine Qwen3-TTS server (mlx-audio on macOS / qwen-tts on CUDA)
stt_service/          # Apple Silicon MLX Cohere Transcribe 2 server (mirrors NVIDIA vLLM STT)
image_service/        # CLIP image-search microservice
scripts/              # mac_llm.sh, mac_tts.sh, mac_stt.sh, gpu_up.sh, Qdrant snapshot utilities
static/               # Demo web UI (conversation + service health panel)
docs/                 # Unity integration guide + backend onboarding
docker-compose.yml    # Standard stack (macOS host MLX or Linux --profile gpu)
docker-compose.gpu.yml # Full offline dual-GPU production stack
DEPLOY.md             # Production Dual-GPU deployment guide (docker-compose.gpu.yml)
dev-deploy.md         # Local development deployment guide (macOS MLX & Linux dev compose)
```

## API Usage

The **[Unity Integration Guide](./docs/unity-integration.md)** is the primary contract reference for client/XR integration — full request/response formats, SSE events, and curl examples. The live Swagger schema is at `/docs`.

```bash
# Health check
curl http://localhost:8888/health

# Text chat (SSE) — the main client entrypoint
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hallo!"}], "audience": "children"}'
```

## Changelog

See [`CHANGELOG.md`](./CHANGELOG.md) — feature history by version.
