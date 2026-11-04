# Deploying Sensorium on the GPU machine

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
