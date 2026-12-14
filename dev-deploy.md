# Development Deployment (`docker-compose.yml`)

Use `docker-compose.yml` for local development on **macOS (Apple Silicon / MLX)** or an online
**Linux Dual-GPU (NVIDIA CUDA)** workstation.

> For the offline production dual-GPU machine (`docker-compose.gpu.yml`), see
> [`DEPLOY.md`](./DEPLOY.md).

## Overview

| Platform | LLM Framework & Model | STT Framework & Model | TTS Framework & Model |
| --- | --- | --- | --- |
| **macOS (Apple Silicon)** | `scripts/mac_llm.sh` (`vllm serve` MLX, `:8000`) — `mlx-community/gemma-4-12B-it-4bit` | `scripts/mac_stt.sh` (`mlx-audio`, `:8003`) — `mlx-community/cohere-transcribe-2.0-8bit` (~0.01 RTF) | `scripts/mac_tts.sh` (`mlx-audio`, `:8002`) — `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit` (~0.28 RTF) |
| **Linux (NVIDIA Dual-GPU)** | `vllm/vllm-openai:v0.32.0` (CUDA, GPU 1, `:8001`) — `google/gemma-4-12B-it-qat-w4a16-ct` | `vllm/vllm-openai:cohere-asr-v2` (CUDA, GPU 1, `:8003`) — `CohereLabs/cohere-transcribe-2.0-vllm` | `tts_service` (`qwen-tts` / PyTorch CUDA, GPU 0, `:8002`) — `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |

> **Why do LLM, STT and TTS run natively on macOS instead of inside Docker?**  
> Docker Desktop on macOS runs containers inside a Linux VM without Apple Metal/MLX/MPS
> passthrough. Running Gemma 4, Cohere Transcribe 2 and Qwen3-TTS natively on **MLX** delivers
> fast local inference (~0.01 RTF STT, ~0.28 RTF TTS) while the Docker backend reaches them via
> `host.docker.internal`.
>
> **Sequential LLM → TTS on macOS:**  
> On Apple Silicon (shared GPU), the demo UI (`static/index.html`) lets the LLM finish streaming
> at full speed first and then synthesizes sentence-by-sentence so Sentence 1 plays immediately
> while Sentence 2 generates during playback — avoiding GPU bandwidth contention.

## Service layout & ports

| Service | Host Port | Internal Address | Notes |
| --- | --- | --- | --- |
| `backend` | `8888` | `http://backend:8888` | FastAPI API, local RAG embeddings (`Qwen3-Embedding-0.6B`), fallback `faster-whisper` |
| `image_service` | `8001` → `8000` | `http://image_service:8000` | CLIP image search (host port `8001` leaves `:8000` free for the host LLM) |
| `qdrant` | `6333`, `6334` | `http://qdrant:6333` | Vector database (`museum_text`, `clip`) |
| `llm` (`--profile gpu` / `scripts/mac_llm.sh`) | `8000` | `http://llm:8001` (NVIDIA) or `http://host.docker.internal:8000` (macOS) | Gemma 4 12B |
| `tts` (`--profile gpu` / `scripts/mac_tts.sh`) | `8002` | `http://tts:8002` (NVIDIA) or `http://host.docker.internal:8002` (macOS) | Qwen3-TTS (`children_voice`) |
| `stt` (`--profile gpu` / `scripts/mac_stt.sh`) | `8003` | `http://stt:8003` (NVIDIA) or `http://host.docker.internal:8003` (macOS) | Cohere Transcribe 2 (`cohere`) |

## 1. Prerequisites

- **Docker** with Compose v2 (`docker compose version`).
  - On Docker Desktop (macOS), allocate at least **8 GB RAM** (16 GB recommended).
- **[uv](https://docs.astral.sh/uv/)** on the host.
- **macOS (Apple Silicon / MLX) only:**
  - Homebrew `sox` and `ffmpeg`:
    ```bash
    brew install sox ffmpeg
    ```
  - `vllm` (with MLX backend) installed on the host for `scripts/mac_llm.sh`.
- **Linux (NVIDIA Dual-GPU) only:** NVIDIA driver + NVIDIA Container Toolkit (`docker run --rm --gpus all ubuntu nvidia-smi -L`).

## 2. Configure `.env` and `image_service/.env`

```bash
[ -f .env ] || cp env.example .env
cat <<'EOF' > image_service/.env
QDRANT_URL=http://qdrant:6333
HF_HUB_DISABLE_SYMLINKS_WARNING=1
EOF
```

- **Important (`LLM_API_URL`):** Do **not** append `/v1` — the backend appends `/v1/models` and
  `/v1/chat/completions` automatically. Inside Docker, use `host.docker.internal` (not
  `localhost`) to reach host services.

### `.env` for macOS (Apple Silicon / MLX)

```env
LLM_API_URL=http://host.docker.internal:8000
MODEL_NAME=mlx-community/gemma-4-12B-it-4bit
LITELLM_API_KEY=
LLM_MAX_TOKENS=150

EMBEDDING_BACKEND=local

STT_BACKEND=remote
STT_API_URL=http://host.docker.internal:8003
STT_MODEL=cohere
STT_RESPONSE_FORMAT=json

TTS_BACKEND=remote
TTS_API_URL=http://host.docker.internal:8002
TTS_MODEL=qwen3-tts
TTS_DEFAULT_VOICE=children_voice
TTS_TIMEOUT=120
```

### `.env` for Linux NVIDIA Dual-GPU (`--profile gpu`)

```env
LLM_API_URL=http://llm:8001
MODEL_NAME=google/gemma-4-12B-it-qat-w4a16-ct
LITELLM_API_KEY=
LLM_MAX_TOKENS=150

EMBEDDING_BACKEND=local

STT_BACKEND=remote
STT_API_URL=http://stt:8003
STT_MODEL=cohere
STT_RESPONSE_FORMAT=json

TTS_BACKEND=remote
TTS_API_URL=http://tts:8002
TTS_MODEL=qwen3-tts
TTS_DEFAULT_VOICE=children_voice
TTS_TIMEOUT=120
```

## 3. Start the stack

### On macOS (Apple Silicon / MLX)

```bash
# Terminal 1 — MLX Gemma 4 12B LLM (:8000)
bash scripts/mac_llm.sh

# Terminal 2 — MLX Qwen3-TTS (:8002)
bash scripts/mac_tts.sh

# Terminal 3 — MLX Cohere Transcribe 2 STT (:8003)
bash scripts/mac_stt.sh

# Terminal 4 — Core Docker containers (backend :8888, image_service :8001, qdrant :6333)
docker compose up -d --build
```

### On Linux with NVIDIA Dual-GPU (`--profile gpu`)

```bash
docker compose --profile gpu up -d --build
```

GPU 1 runs `llm` (`0.55` VRAM) + `stt` (`0.30` VRAM); GPU 0 runs `tts` (`~5 GB` VRAM).

## 4. Import Qdrant snapshots (first start only)

```bash
QDRANT_URL=http://localhost:6333 uv run --with httpx python scripts/qdrant_snapshot.py import qdrant_snapshots
```

## 5. Verify

```bash
docker compose ps
curl -s http://localhost:8888/health | python3 -m json.tool
curl -s http://localhost:8888/health/models | python3 -m json.tool
```

All five active models (`llm`, `embedding`, `stt`, `tts`, `clip`) should report `"status": "up"`.

- **Swagger UI:** http://localhost:8888/docs
- **Demo UI:** http://localhost:8888/demo
- **Image Service:** http://localhost:8001/home

## Voice configuration

A single reference voice (`children_voice` from `tts_service/voices/children_voice.wav` +
`children_voice.txt`) is used across all audience profiles (`children`, `students`, `adults`,
`experts`). Legacy Edge-TTS voice aliases are no longer used.

## Common commands & troubleshooting

```bash
docker compose logs -f backend image_service   # follow container logs
docker compose up -d                           # apply .env changes
docker compose up -d --build backend           # rebuild backend after code/prompt edits
docker compose down                            # stop containers (volumes stay intact)
```

- **Container name conflict (`Conflict. The container name "/qdrant" is already in use`):**
  Remove old stopped containers (volumes are preserved):
  ```bash
  docker rm qdrant sensorium-backend sensorium-image-service
  ```
- **`tts` / `stt` shows `ConnectError` right after startup:**
  On first start, the audio servers download their weights, load the model, and run a short
  warmup before opening ports `8002`/`8003`. Watch progress in the respective terminal or via
  `docker compose --profile gpu logs -f stt tts`.
- **Port `8000` already in use:**
  `image_service` is mapped to host port `8001:8000` so port `8000` stays free for the host
  LLM server. Inside Docker, `backend` reaches it at `http://image_service:8000`.
