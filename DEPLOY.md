# Deploying Sensorium

Sensorium supports three Docker setups depending on the host hardware:

| Setup | Compose file | LLM | TTS (`Qwen3-TTS`) | Best for |
| --- | --- | --- | --- | --- |
| **Production Dual-GPU (Linux)** | `docker-compose.gpu.yml` | vLLM on GPU 1 (3090) | Container on GPU 0 (4090) | Production museum machine (fully offline) |
| **macOS (Apple Silicon / MPS)** | `docker-compose.yml` + `scripts/mac_tts.sh` | Native MLX on host (`:8000`) | Native MPS on host (`:8002`) | Fast local development on Mac |
| **Single NVIDIA GPU (Linux)** | `docker-compose.yml --profile gpu` | External or host LLM | Container on NVIDIA GPU (`:8002`) | Linux GPU workstation / dev server |

---

## Option A: Production Dual-GPU machine (`docker-compose.gpu.yml`)

This guide sets up the whole backend on the production machine `sensorium`. The chat LLM,
TTS, STT, embeddings, image search and the vector database all run locally on it, with no
external services. The Unity frontend can run on the same machine and talk to the backend
over `localhost`. The stack is defined in `docker-compose.gpu.yml`.


## What runs

| Service         | Image                       | Port | Runs on         | Does                                        |
| --------------- | --------------------------- | ---- | --------------- | ------------------------------------------- |
| `qdrant`        | `qdrant/qdrant:v1.12.4`     | 6333 | CPU             | Vector database (`museum_text`, `clip`)     |
| `llm`           | `vllm/vllm-openai:v0.31.0`  | 8001 | GPU 1 (3090)    | Chat LLM, Qwen3.8-27B (AWQ INT4), served as `llm` |
| `tts`           | `sensorium-tts-service`     | 8002 | GPU 0 (4090)    | Qwen3-TTS-12Hz-1.7B-Base, voice cloning     |
| `backend`       | `sensorium-backend`         | 8888 | CPU             | The API clients talk to; STT and embeddings |
| `image_service` | `sensorium-image-service`   | 8000 | CPU             | CLIP image search                           |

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
| GPU 1, 3090 | vLLM, alone | ~23 of 24 GB: 18.4 GiB weights, ~3.7 GiB KV cache (~46k tokens) |
| GPU 0, 4090 | TTS, the desktop, Unity | TTS ~5 GB, desktop ~0.1 GB, **~19 GB left for Unity** |

The LLM sits on the 3090 because the card it runs on is practically full. Unity renders on
the card that drives the display, the 4090, so the 4090 needs free room for Unity. The two
cards are close in decode speed: the LLM measured 46.5 tokens/s on the 4090 and 43.8 tokens/s
on the 3090.

Keep everything else off GPU 1. If vLLM can't get its 96% at startup it fails to start.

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

- `--gpu-memory-utilization 0.96`: the card fraction vLLM takes. At 0.92 it failed to
  start. Don't go higher; the CUDA context needs the rest.
- `--max-model-len 16384`: longest request (prompt + answer). Lower it if vLLM can't fit
  its KV cache.
- `--max-num-seqs 8`: concurrent requests. The KV cache covers about 2.8 full-length
  requests at once; shorter ones share it, so 8 short chats run in parallel fine.
- `--tool-call-parser qwen3_coder` and `--reasoning-parser qwen3`, per the vLLM recipe for
  Qwen3.8. The older `hermes` parser doesn't match this model's tool-call format. The
  backend turns thinking off per request (`enable_thinking: false`).

---

## Option B: Standard Docker Compose (`docker-compose.yml`) — macOS (MPS) & Single NVIDIA GPU

Use `docker-compose.yml` when running the core stack (`backend`, `qdrant`, `image_service`) in
Docker while accelerating the heavy models on either **Apple Silicon (MPS / MLX)** or a
**single NVIDIA GPU (CUDA)**.

> **Why not run `Qwen3-TTS` on CPU inside Docker?**  
> On CPU, `Qwen/Qwen3-TTS-12Hz-1.7B-Base` takes ~40 s for a single word. On Apple Silicon MPS
> (`bfloat16`) or NVIDIA CUDA (`bfloat16`), a full sentence synthesizes in **~2–4 s**.
> Because Docker Desktop on macOS runs containers inside a Linux VM without Apple Metal/MPS
> passthrough, the GPU-accelerated LLM and TTS services run natively on the Mac host while the
> Docker backend connects to them over `host.docker.internal`.

### Service layout & ports

| Service | Host Port | Internal Address | Notes |
| --- | --- | --- | --- |
| `backend` | `8888` | `http://backend:8888` | FastAPI API, STT (`faster-whisper`), local embeddings (`Qwen3-Embedding-0.6B`) |
| `image_service` | `8001` → `8000` | `http://image_service:8000` | CLIP image search (host port `8001` keeps host port `8000` free for a local LLM) |
| `qdrant` | `6333`, `6334` | `http://qdrant:6333` | Vector database (`museum_text`, `clip`) |
| `tts` (`tts_service`) | `8002` | `http://tts:8002` (NVIDIA) or `http://host.docker.internal:8002` (Mac MPS) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` voice cloning |

### 1. Prerequisites

- **Docker** with Compose v2 (`docker compose version`).
  - On Docker Desktop (macOS), allocate at least **8 GB RAM** (16 GB recommended if running
    additional containers).
- **[uv](https://docs.astral.sh/uv/)** on the host (for Qdrant snapshot seeding and macOS MPS TTS).
- **macOS (MPS) only:** `sox` and `ffmpeg` installed via Homebrew:
  ```bash
  brew install sox ffmpeg
  ```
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

**For macOS (Apple Silicon — local MLX LLM on `:8000` + native MPS TTS on `:8002`):**

```env
LLM_API_URL=http://host.docker.internal:8000
# MODEL_NAME=mlx-community/Qwen3.8-27B-4bit
MODEL_NAME=mlx-community/gemma-4-12B-it-4bit
LITELLM_API_KEY=

EMBEDDING_BACKEND=local

TTS_BACKEND=remote
TTS_API_URL=http://host.docker.internal:8002
TTS_MODEL=qwen3-tts
TTS_TIMEOUT=120
```

**For Linux with a single NVIDIA GPU (TTS running in Docker via `--profile gpu`):**

```env
LLM_API_URL=https://llm.sklm-factory.de   # or your local/host LLM URL (no /v1)
MODEL_NAME=<your-model-name>
LITELLM_API_KEY=<key-if-needed>

EMBEDDING_BACKEND=local

TTS_BACKEND=remote
TTS_API_URL=http://tts:8002
TTS_MODEL=qwen3-tts
TTS_TIMEOUT=120
```

### 3. Start the stack

#### On macOS (Apple Silicon / MPS)

1. Make sure your local MLX LLM server is running on port `8000` (if using a local LLM).
2. Start the native MPS TTS server in a terminal (creates `tts_service/.venv` with Python 3.12
   on first run, uses `TTS_DEVICE=mps` and `TTS_DTYPE=bfloat16`):
   ```bash
   bash scripts/mac_tts.sh
   ```
3. Build and start the Docker containers (`backend`, `qdrant`, `image_service`):
   ```bash
   docker compose up -d --build
   ```

#### On Linux with NVIDIA GPU

Build and start the full stack including the GPU-accelerated `tts` container:

```bash
docker compose --profile gpu up -d --build
```

`tts_service/server.py` automatically selects `cuda:0` when CUDA is available (and `mps` on
macOS). You can override the device or precision via `TTS_DEVICE` and `TTS_DTYPE`
(`bfloat16`, `float16`, `float32`).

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

### Voices & audience mapping

Reference voices live in `tts_service/voices/` (`<id>.wav` + `<id>.txt` transcript). The TTS
server automatically maps audience profiles and legacy Edge-TTS voice names:

| Audience / Backend voice | Cloned voice in `tts_service/voices/` |
| --- | --- |
| `children` / `de-DE-AmalaNeural` | `children_voice` |
| `students` / `de-DE-KatjaNeural` | `student_voice_david` |
| `adults` / `experts` / `de-DE-ConradNeural` / `de-DE-KillianNeural` | `adult_voice_daryoush` |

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
  The TTS server downloads `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (~3.5 GB) into its cache on the
  very first start and only opens port `8002` once the model and voices are loaded. Follow
  progress via `docker compose logs -f tts` (Linux GPU) or the terminal running
  `scripts/mac_tts.sh` (macOS).
- **Port `8000` already in use:**
  `image_service` is mapped to host port `8001:8000` specifically to leave port `8000` free
  for a local LLM server on the host. Inside Docker, `backend` still reaches it at
  `http://image_service:8000`.
