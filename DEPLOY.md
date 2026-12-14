# Deploying Sensorium on the GPU machine

This guide sets up the full backend on the production Dual-GPU machine `sensorium` using
`docker-compose.gpu.yml`. The chat LLM, STT, TTS, embeddings, image search and vector database
all run locally on this machine, with no external services. The Unity frontend runs on the same
machine and talks to the backend over `localhost`.

> For local development setups (macOS Apple Silicon / MLX or online dev compose), see
> [`dev-deploy.md`](./dev-deploy.md).

## What runs

| Service         | Image                            | Port | Runs on      | Does                                                       |
| --------------- | -------------------------------- | ---- | ------------ | ---------------------------------------------------------- |
| `qdrant`        | `qdrant/qdrant:v1.12.4`          | 6333 | CPU          | Vector database (`museum_text`, `clip`)                    |
| `llm`           | `vllm/vllm-openai:v0.32.0`       | 8001 | GPU 1 (3090) | Chat LLM, `google/gemma-4-12B-it-qat-w4a16-ct` (W4A16)     |
| `stt`           | `vllm/vllm-openai:cohere-asr-v2` | 8003 | GPU 1 (3090) | STT, `CohereLabs/cohere-transcribe-2.0-vllm` (`cohere`)    |
| `tts`           | `sensorium-tts-service`          | 8002 | GPU 0 (4090) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, voice cloning (`children_voice`) |
| `backend`       | `sensorium-backend`              | 8888 | CPU          | The API clients talk to; local RAG embeddings              |
| `image_service` | `sensorium-image-service`        | 8000 | CPU          | CLIP image search                                          |

The services share compose's default network and reach each other by service name
(`http://llm:8001`, `http://stt:8003`, `http://tts:8002`, `http://image_service:8000`). Each
service has `restart: unless-stopped`. Only the backend port (`8888`) is published, on loopback
only (`127.0.0.1:8888`), so Unity and local browsers reach it at `http://localhost:8888`.

- **Demo UI:** http://localhost:8888/demo (or `/static/index.html`)
- **Swagger / API schema:** http://localhost:8888/docs

All state lives under `./.stack/` in the repo checkout and survives `down` and rebuilds:

```text
.stack/cache/huggingface   model weights, shared by every service
.stack/cache/vllm          vLLM's torch.compile cache (makes restarts faster)
.stack/qdrant              vector database
.stack/db                  SQLite chat history
.stack/logs                backend logs
.stack/image-logs          image service logs
```

## GPU layout

| Card | Used by | VRAM |
| --- | --- | --- |
| GPU 1, RTX 3090 (`LLM_GPU_ID=1`, `STT_GPU_ID=1`) | vLLM LLM (`google/gemma-4-12B-it-qat-w4a16-ct`) + vLLM STT (`CohereLabs/cohere-transcribe-2.0-vllm`) | LLM `0.55` (~13.2 GB) + STT `0.30` (~7.2 GB) = **~20.4 / 24 GB** |
| GPU 0, RTX 4090 (`TTS_GPU_ID=0`) | TTS (`Qwen3-TTS`), desktop, Unity | TTS ~5 GB, desktop ~0.1 GB, **~19 GB left for Unity** |

Both GPUs are always used: GPU 1 runs both vLLM servers headlessly so GPU 0 keeps ~19 GB free
for Unity rendering. Embeddings (`Qwen3-Embedding-0.6B`) and CLIP run on the CPU.

## 1. Prerequisites

- **NVIDIA driver** 580 or newer (the vLLM image needs CUDA 13.0). Check with `nvidia-smi`.
- **Docker** with the Compose v2 plugin (`docker compose version`). The user should be in the
  `docker` group.
- **NVIDIA Container Toolkit** installed so containers can access both GPUs:
  ```bash
  docker run --rm --gpus all ubuntu nvidia-smi -L
  ```
- **Python 3 with [uv](https://docs.astral.sh/uv/)** on the host, to download the models.
- **Disk:** enough free space for Docker images, Hugging Face model weights in `./.stack/cache`,
  and builds (`df -h / <repo dir>`).
- **Network** on first setup only, to pull images, Python packages and model weights. After
  that the stack runs completely offline (`HF_HUB_OFFLINE=1`).

## 2. Start

From the repo folder, run:

```bash
cd /home/sensorium/backend/sensorium
bash scripts/gpu_up.sh
```

`scripts/gpu_up.sh` handles everything end-to-end (and is safe to re-run after a `git pull`):
1. Builds `sensorium-backend`, `sensorium-image-service`, and `sensorium-tts-service`.
2. Ensures `qdrant/qdrant:v1.12.4`, `vllm/vllm-openai:v0.32.0`, and `vllm/vllm-openai:cohere-asr-v2` are present locally.
3. Downloads all missing model weights into `./.stack/cache/huggingface` via `scripts/download_models.py`.
4. Starts all six services (`qdrant`, `llm`, `stt`, `tts`, `image_service`, `backend`).
5. Imports Qdrant snapshots from `qdrant_snapshots/` (`museum_text`, `clip`) if the collections are empty.

The LLM and Cohere STT take 1–3 minutes to load; follow startup with:

```bash
docker compose -f docker-compose.gpu.yml logs -f llm stt tts
```

If a vLLM service fails to start after 5 minutes, restart it once:

```bash
docker compose -f docker-compose.gpu.yml restart llm stt
```

## 3. Verify

```bash
curl -s http://localhost:8888/health/models | python3 -m json.tool
```

All five models should report `"status": "up"` and `"location": "local"`: `llm`, `embedding`,
`stt`, `tts` and `clip`. Then test chat and TTS end-to-end:

```bash
curl -N http://localhost:8888/chat/stream -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Was kann ich im Museum sehen?"}],"rag":true}'

curl -s http://localhost:8888/speech/synthesize -H 'Content-Type: application/json' \
  -d '{"text":"Herzlich willkommen im Museum."}' | head -c 200
```
