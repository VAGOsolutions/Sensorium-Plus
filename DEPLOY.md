# Deploying Sensorium

Sensorium supports three Docker setups depending on the host hardware:

| Setup | Compose file | LLM (Framework & Model) | TTS (`Qwen3-TTS`) | Best for |
| --- | --- | --- | --- | --- |
| **Production Dual-GPU (Linux NVIDIA)** | `docker-compose.gpu.yml` | `vllm/vllm-openai:v0.32.0` (CUDA, GPU 1): `google/gemma-4-12B-it-qat-w4a16-ct` | `qwen-tts` / PyTorch CUDA (GPU 0): `Qwen3-TTS-12Hz-1.7B-Base` | Offline production museum machine (both GPUs) |
| **Dev Dual-GPU (Linux NVIDIA)** | `docker-compose.yml --profile gpu` | `vllm/vllm-openai:v0.32.0` (CUDA, GPU 1, `:8001`): `google/gemma-4-12B-it-qat-w4a16-ct` | `qwen-tts` / PyTorch CUDA (GPU 0, `:8002`): `Qwen3-TTS-12Hz-1.7B-Base` | Online Linux dual-GPU workstation / dev server |
| **macOS (Apple Silicon / MLX)** | `docker-compose.yml` + `scripts/mac_*.sh` | `vllm serve` (MLX, host `:8000`): `mlx-community/gemma-4-12B-it-4bit` | `mlx-audio` (MLX, host `:8002`): `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit` (~0.28 RTF) | Fast local development on Mac (also supports MLX Cohere Transcribe 2 STT on `:8003`) |

---

## Option A: Production Dual-GPU machine (`docker-compose.gpu.yml`)

This guide sets up the whole backend on the production machine `sensorium`. The chat LLM,
TTS, STT, embeddings, image search and the vector database all run locally on it, with no
external services. The Unity frontend can run on the same machine and talk to the backend
over `localhost`. The stack is defined in `docker-compose.gpu.yml`.


## What runs

| Service         | Image                               | Port | Runs on      | Does                                                       |
| --------------- | ----------------------------------- | ---- | ------------ | ---------------------------------------------------------- |
| `qdrant`        | `qdrant/qdrant:v1.12.4`             | 6333 | CPU          | Vector database (`museum_text`, `clip`)                    |
| `llm`           | `vllm/vllm-openai:v0.32.0`          | 8001 | GPU 1 (3090) | Chat LLM, `google/gemma-4-12B-it-qat-w4a16-ct` (W4A16)     |
| `stt`           | `vllm/vllm-openai:cohere-asr-v2`    | 8003 | GPU 1 (3090) | STT, `CohereLabs/cohere-transcribe-2.0-vllm` (`cohere`)    |
| `tts`           | `sensorium-tts-service`             | 8002 | GPU 0 (4090) | Qwen3-TTS-12Hz-1.7B-Base, voice cloning (`children_voice`) |
| `backend`       | `sensorium-backend`                 | 8888 | CPU          | The API clients talk to; local RAG embeddings              |
| `image_service` | `sensorium-image-service`           | 8000 | CPU          | CLIP image search                                          |

The services share compose's default network (`sensorium_default`) and reach each other by
service name, e.g. the backend calls `http://llm:8001`. Each one restarts on its own.
Only the backend port (8888) is published, on loopback only. Production is this machine
alone: Unity can run here and reaches the backend at `http://localhost:8888`.

The demo UI is at `/static/index.html` and the API schema at `/docs`. 

All state lives under `./.stack/` in the repo checkout and survives `down` and rebuilds:

```
.stack/cache/huggingface   model weights, shared by every service (~27 GB)
.stack/cache/vllm          vLLM's torch.compile cache (makes restarts faster)
.stack/qdrant              vector database
.stack/db                  SQLite chat history
.stack/logs                backend logs
```

## GPU layout

| Card | Used by | VRAM |
| --- | --- | --- |
| GPU 1, 3090 (default `LLM_GPU_ID=1`, `STT_GPU_ID=1`) | vLLM LLM (`google/gemma-4-12B-it-qat-w4a16-ct`) + vLLM STT (`CohereLabs/cohere-transcribe-2.0-vllm`) | LLM `0.55` (~13.2 GB) + STT `0.30` (~7.2 GB) = **~20.4 / 24 GB** |
| GPU 0, 4090 (default `TTS_GPU_ID=0`) | TTS, the desktop, Unity | TTS ~5 GB, desktop ~0.1 GB, **~19 GB left for Unity** |

The NVIDIA setup always uses **both GPUs** by default: GPU 1 hosts both vLLM servers (Gemma 4 12B W4A16 + Cohere Transcribe 2) and GPU 0 runs Qwen3-TTS alongside the display/Unity.

## 1. Prerequisites

- **NVIDIA driver** 580 or newer (the vLLM image needs CUDA 13.0). Check with `nvidia-smi`.
- **Docker** with the compose plugin. The machine runs Docker 29.9 and Compose v5.5.
  The `sensorium` user is in the `docker` group.
- **NVIDIA Container Toolkit** (installed), so containers can use the GPUs. Check that
  containers see both cards:
  ```bash
  docker run --rm --gpus all ubuntu nvidia-smi -L
  ```
- **Python 3 with [uv](https://docs.astral.sh/uv/)** on the host, to download the models.
- **Disk**: about 75 GB of images under `/var/lib/docker`, 27 GB of models, and room for
  builds. Check with `df -h / <repo dir>`.
- **Network** on first setup only, to pull images, Python packages and models (~100 GB).
  After that the stack runs offline.

## 2. Start

From the repo folder, run:

```bash
cd /home/sensorium/backend/sensorium
bash scripts/gpu_up.sh
```

That's all. It builds, downloads what's missing and starts everything. Run it again after a
`git pull`, or any time you want to make sure everything is up.

The backend is ready about 1–2 minutes later. Check it with [3. Verify](#3-verify). If the
LLM is still down after 5 minutes, restart it once:

```bash
docker compose -f docker-compose.gpu.yml restart llm
```

## 3. Verify

```bash
curl -s localhost:8888/health/models
```

All five models should report `"status": "up"` and `"location": "local"`: `llm`,
`embedding`, `stt`, `tts` and `clip`. Then try a chat and a TTS request:

```bash
curl -N localhost:8888/chat/stream -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Was kann ich im Museum sehen?"}],"rag":true}'

curl -s localhost:8888/speech/synthesize -H 'Content-Type: application/json' \
  -d '{"text":"Herzlich willkommen im Museum."}' | head -c 200
```

Measured on this machine: a short chat answer streams in about 2 seconds, longer ones run
at ~44 tokens/s, a tool call takes ~0.7 seconds, and TTS takes about 4 seconds for a short
sentence.

## Operating it

```bash
docker compose -f docker-compose.gpu.yml ps                # status
docker compose -f docker-compose.gpu.yml logs -f backend   # API logs
docker compose -f docker-compose.gpu.yml restart backend   # restart one service
docker compose -f docker-compose.gpu.yml down              # stop; .stack/ is kept
```

- **Reboots**: Docker is enabled at boot and every service has `restart: unless-stopped`,
  so the stack comes back by itself.
- **Updating**: `git pull`, then `bash scripts/gpu_up.sh`. Backend code is baked into the
  image, so a code change needs a rebuild, not just a restart.
- **Changing a model**: add it to `scripts/download_models.py`, run that script, then
  change the service. With `HF_HUB_OFFLINE=1` the services never download anything.
- **Changing the voice**: put `<id>.wav` and its transcript `<id>.txt` in
  `tts_service/voices/`, then start with `TTS_VOICE=<id>`.

## Tuning the LLM

The vLLM flags are in the `llm` service's `command`:

- `--gpu-memory-utilization ${VLLM_GPU_MEM_UTIL:-0.55}` for `llm` and `${STT_GPU_MEM_UTIL:-0.30}`
  for `stt`: lets Gemma 4 12B W4A16 (~7.5 GB weights) and Cohere Transcribe 2 (~4–5 GB weights)
  co-locate cleanly on GPU 1 (`0.55 + 0.30 = 0.85` of 24 GB) while leaving GPU 0 free for TTS and Unity.
- `--max-model-len 16384`: longest request (prompt + answer). Lower it if vLLM can't fit
  its KV cache on smaller cards.
- `--max-num-seqs 8`: concurrent requests.
- `--tool-call-parser gemma4` and `--reasoning-parser gemma4`, per vLLM `0.32.0` for Gemma 4.
  The backend turns thinking off per request (`enable_thinking: false`) and applies
  anti-repetition penalties + automatic `"thought\nthought"` loop recovery.

---

## Option B: Standard Docker Compose (`docker-compose.yml`) — macOS (MLX) & Linux Dual-GPU (Dev)

Use `docker-compose.yml` when running the core stack (`backend`, `qdrant`, `image_service`) in
Docker while accelerating the LLM and TTS models with the native inference framework for your
hardware:

| Platform | LLM Framework & Default Model | TTS Framework & Default Model | Measured TTS Speed |
| --- | --- | --- | --- |
| **macOS (Apple Silicon)** | `vllm serve` (MLX) — `mlx-community/gemma-4-12B-it-4bit` | `mlx-audio` (`TTS_ENGINE=mlx`) — `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit` | **~1.1 s / sentence (RTF ~0.28)** |
| **Linux (NVIDIA Dual-GPU)** | `vllm/vllm-openai:v0.32.0` (CUDA, GPU 1) — `google/gemma-4-12B-it-qat-w4a16-ct` | `qwen-tts` / PyTorch CUDA (`TTS_ENGINE=torch`, GPU 0) — `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`bfloat16`) | ~2–4 s / sentence |

> **Why do LLM and TTS run natively on macOS instead of inside Docker?**  
> Docker Desktop on macOS runs containers inside a Linux VM without Apple Metal/MLX/MPS
> passthrough. Running `Qwen3-TTS` on CPU inside Docker takes ~40 s for a single word, and
> PyTorch MPS still sits around ~0.78 RTF (~3.8 s/sentence). Running both `gemma-4-12B-it-4bit`
> and `Qwen3-TTS-12Hz-1.7B-Base-6bit` natively on **MLX** cuts TTS latency to **~1.1 s per
> sentence (RTF ~0.28)** while the Docker backend reaches them via `host.docker.internal`.
>
> **Why sequential LLM → TTS (post-LLM sentence splitting)?**  
> On single-GPU / Apple Silicon hosts, running MLX LLM and TTS in parallel causes GPU memory
> bandwidth contention and slows token generation. The demo UI (`static/index.html`) therefore
> lets the LLM finish streaming at full speed first, then splits the reply into sentences so
> Sentence 1 starts playing after ~1.1 s while Sentence 2 synthesizes cleanly during playback.

### Service layout & ports

| Service | Host Port | Internal Address | Notes |
| --- | --- | --- | --- |
| `backend` | `8888` | `http://backend:8888` | FastAPI API, STT (`faster-whisper`), local embeddings (`Qwen3-Embedding-0.6B`) |
| `image_service` | `8001` → `8000` | `http://image_service:8000` | CLIP image search (host port `8001` keeps host port `8000` free for the host LLM) |
| `qdrant` | `6333`, `6334` | `http://qdrant:6333` | Vector database (`museum_text`, `clip`) |
| `llm` (`--profile gpu`) | `8000` → `8001` | `http://llm:8001` (NVIDIA Docker) or `http://host.docker.internal:8000` (macOS MLX) | `google/gemma-4-12B-it-qat-w4a16-ct` on NVIDIA CUDA; `mlx-community/gemma-4-12B-it-4bit` on macOS MLX |
| `stt` (`--profile gpu` / `scripts/mac_stt.sh`) | `8003` | `http://stt:8003` (NVIDIA Docker) or `http://host.docker.internal:8003` (macOS MLX) | `CohereLabs/cohere-transcribe-2.0-vllm` on NVIDIA CUDA; `mlx-community/cohere-transcribe-2.0-8bit` on macOS MLX (or set `STT_BACKEND=local` for `faster-whisper`) |
| `tts` (`tts_service`) | `8002` | `http://tts:8002` (NVIDIA Docker) or `http://host.docker.internal:8002` (macOS MLX) | Dual-engine `Qwen3-TTS` server (`mlx-audio` on macOS, `qwen-tts` on CUDA) |

### 1. Prerequisites

- **Docker** with Compose v2 (`docker compose version`).
  - On Docker Desktop (macOS), allocate at least **8 GB RAM** (16 GB recommended if running
    additional containers).
- **[uv](https://docs.astral.sh/uv/)** on the host (for Qdrant snapshot seeding and macOS MLX TTS).
- **macOS (Apple Silicon / MLX) only:**
  - `sox` and `ffmpeg` installed via Homebrew:
    ```bash
    brew install sox ffmpeg
    ```
  - `vllm` (with MLX backend) installed on the host to serve `mlx-community/gemma-4-12B-it-4bit`.
- **Linux (NVIDIA GPU) only:** NVIDIA driver + NVIDIA Container Toolkit (`docker run --rm --gpus all ubuntu nvidia-smi -L`).

### 2. Configure `.env` and `image_service/.env`

Create both environment files once:

```bash
[ -f .env ] || cp env.example .env
cat <<'EOF' > image_service/.env
QDRANT_URL=http://qdrant:6333
HF_HUB_DISABLE_SYMLINKS_WARNING=1
EOF
```

Then configure LLM and TTS in `.env`:

- **Important (`LLM_API_URL`):** Do **not** append `/v1` — the backend appends `/v1/models` and
  `/v1/chat/completions` automatically. Inside Docker, use `host.docker.internal` (not
  `localhost`) to reach services running on the host.

**For macOS (Apple Silicon — MLX Gemma 4 on `:8000` + MLX Qwen3-TTS on `:8002` + MLX Cohere Transcribe 2 on `:8003`):**

```env
LLM_API_URL=http://host.docker.internal:8000
# MODEL_NAME=mlx-community/Qwen3.8-27B-4bit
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

**For Linux with NVIDIA Dual-GPU (CUDA `vllm` Gemma 4 + Cohere Transcribe 2 STT on GPU 1, `qwen-tts` on GPU 0 via `--profile gpu`):**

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

### 3. Start the stack

#### On macOS (Apple Silicon / MLX)

1. Start the local MLX Gemma 4 server on port `8000`:
   ```bash
   bash scripts/mac_llm.sh
   ```
   *(Runs `vllm serve mlx-community/gemma-4-12B-it-4bit --port 8000 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`. Even if started without tool-calling flags, the backend automatically falls back to JSON-based image-intent routing.)*
2. Start the native MLX TTS server in a second terminal (creates `tts_service/.venv` with
   Python 3.12 + `tts_service/requirements-mac.txt` on first run, uses `TTS_ENGINE=mlx` and
   warms up Metal graphs on startup):
   ```bash
   bash scripts/mac_tts.sh
   ```
3. Start the native MLX Cohere Transcribe 2 STT server in a third terminal (reuses
   `tts_service/.venv`, serves `mlx-community/cohere-transcribe-2.0-8bit` on port `8003`):
   ```bash
   bash scripts/mac_stt.sh
   ```
4. Build and start the Docker containers (`backend`, `qdrant`, `image_service`):
   ```bash
   docker compose up -d --build
   ```

#### On Linux with NVIDIA Dual-GPU

Both NVIDIA Compose stacks use **GPU 1** for `google/gemma-4-12B-it-qat-w4a16-ct` (`0.55` VRAM)
+ `CohereLabs/cohere-transcribe-2.0-vllm` (`0.30` VRAM) and **GPU 0** for `Qwen3-TTS` (~5 GB VRAM):

- **Online / dev stack (`docker-compose.yml --profile gpu`):**
  ```bash
  docker compose --profile gpu up -d --build
  ```
- **Offline production stack (`docker-compose.gpu.yml`):**
  ```bash
  bash scripts/gpu_up.sh
  ```

`tts_service/server.py` automatically selects `TTS_ENGINE=mlx` on macOS (when `mlx-audio` is
installed) and `TTS_ENGINE=torch` on Linux/NVIDIA (`TTS_DEVICE=cuda:0`, `TTS_DTYPE=bfloat16`).
Both engines share a dynamic `max_tokens` / `max_new_tokens` cap proportional to input length
to prevent runaway generations. You can override engine, model, device, or precision via
`TTS_ENGINE`, `TTS_MODEL`, `TTS_DEVICE`, and `TTS_DTYPE`.

### 4. Import Qdrant snapshots (first start only)

Pre-built vector snapshots for `museum_text` (RAG) and `clip` (image search) live in
`qdrant_snapshots/`. Import them once after Qdrant is up (collections that already contain
points are skipped safely):

```bash
QDRANT_URL=http://localhost:6333 uv run --with httpx python scripts/qdrant_snapshot.py import qdrant_snapshots
```

### 5. Verify

Check all services and run a live TTS test:

```bash
docker compose ps
curl -s http://localhost:8888/health | python3 -m json.tool
curl -s http://localhost:8888/health/models | python3 -m json.tool
```

All five active models (`llm`, `embedding`, `stt`, `tts`, `clip`) should report `"status": "up"`,
with `tts` showing `"provider": "openai-compatible"` (not `edge-tts`).

Test TTS synthesis end-to-end:

```bash
curl -s -X POST http://localhost:8888/speech/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"text":"Herzlich willkommen im Museum!","audience":"children"}' | head -c 200
```

- **Swagger UI:** http://localhost:8888/docs
- **Demo UI:** http://localhost:8888/demo
- **Image Service:** http://localhost:8001/home

### Voice configuration

A single reference voice (`children_voice` from `tts_service/voices/children_voice.wav` +
`children_voice.txt`) is used as the default voice across all audience profiles (`children`,
`students`, `adults`, and `experts`). Legacy Edge-TTS voice aliases are no longer used.

### Common operations & troubleshooting

```bash
docker compose logs -f backend image_service   # follow container logs
docker compose up -d                           # apply .env changes
docker compose up -d --build                   # rebuild after code changes
docker compose down                            # stop stack (volumes stay intact)
```

- **Container name conflict (`Conflict. The container name "/qdrant" is already in use`):**
  Remove old stopped containers from previous runs (volumes are preserved):
  ```bash
  docker rm qdrant sensorium-backend sensorium-image-service
  ```
- **`tts` shows `ConnectError` right after startup:**
  On first start, the TTS server downloads `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit`
  (macOS MLX) or `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Linux CUDA), loads the reference voices,
  and runs a short warmup before opening port `8002`. Follow progress via
  `docker compose logs -f tts` (Linux GPU) or the terminal running `scripts/mac_tts.sh` (macOS).
- **Port `8000` already in use:**
  `image_service` is mapped to host port `8001:8000` specifically to leave port `8000` free
  for a local LLM server on the host. Inside Docker, `backend` still reaches it at
  `http://image_service:8000`.
