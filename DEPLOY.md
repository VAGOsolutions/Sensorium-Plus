# Deploying Sensorium to a GPU machine

This guide sets up the whole backend on one Linux machine with an NVIDIA GPU, with nothing
external: the chat LLM, TTS, STT, embeddings, image search and the vector database all run
locally. It uses `docker-compose.gpu.yml`.

If you only need the API and are fine calling an external LLM, the plain `docker-compose.yml`
described in `README.md` is simpler and needs no GPU.

## What runs

| Service         | Image                          | Port | Runs on | Does                                         |
| --------------- | ------------------------------ | ---- | ------- | -------------------------------------------- |
| `qdrant`        | `qdrant/qdrant:v1.12.4`        | 6333 | CPU     | Vector database (`museum_text`, `clip`)      |
| `llm`           | `vllm/vllm-openai:v0.31.0`     | 8001 | GPU     | Chat LLM, Qwen3-14B-AWQ, served as `llm`     |
| `tts`           | `sensorium-tts-service`        | 8002 | GPU     | Qwen3-TTS-12Hz-1.7B-Base, voice cloning      |
| `backend`       | `sensorium-backend`            | 8888 | CPU     | The API clients talk to; STT and embeddings  |
| `image_service` | `sensorium-image-service`      | 8000 | CPU     | CLIP image search                            |
| `seed`          | `sensorium-backend`            | —    | CPU     | Fills an empty Qdrant on start, then exits   |

All services share the `qdrant` container's network namespace and talk over `localhost`. Only
the backend port (8888) is published. All state is under `./.stack/` in the repo checkout:

```
.stack/cache/huggingface   model weights, shared by every service (~16 GB)
.stack/qdrant              vector database
.stack/db                  SQLite chat history
.stack/logs                backend logs
```

The vector database ships with the repo, as Qdrant snapshots in `qdrant_snapshots/`. The
first start loads them automatically.

## 1. Requirements

Tested on an RTX 4090 (24 GB), driver 595.71, 32 cores, 62 GB RAM.

- **GPU**: NVIDIA, **24 GB VRAM**. The stack uses about 19.5 GB: vLLM takes 65% of the card
  (~15.6 GB) and the TTS about 4.6 GB. For other card sizes, see [Tuning for other
  GPUs](#tuning-for-other-gpus).
- **Driver**: new enough for CUDA 13.0, which the vLLM image requires (driver 580 or newer).
  Check with `nvidia-smi`.
- **Docker** with the **compose v2 plugin** and the **NVIDIA Container Toolkit**. Check that
  containers can see the GPU:
  ```bash
  docker run --rm --gpus all ubuntu nvidia-smi
  ```
- **Disk**:
  - About **60 GB** under Docker's data directory (usually `/var/lib/docker`) for the images:
    vLLM 32 GB, backend 12 GB, TTS 11 GB, image service 2 GB. A build needs extra space
    while it runs; leave 15 GB or more spare on top.
  - About **20 GB** wherever the repo is checked out, for `.stack/`.

  Docker's data directory is often on the root partition even when a larger data disk is
  mounted elsewhere. Check both with `df -h / <repo dir>`.
- **RAM**: 32 GB or more.
- **Network** on first setup, to pull images, Python packages and models (about 75 GB in
  total). After that the stack runs without it. Python 3 with
  [uv](https://docs.astral.sh/uv/) is used to download the models.

## 2. Get the code

```bash
git clone https://github.com/Chenyue-vago/sensorium.git
cd sensorium
git checkout feat/vago-cluster
```

No `.env` is needed: `docker-compose.gpu.yml` sets everything the stack uses. Don't copy
`env.example` to `.env` here, because its LLM proxy key and RunPod URLs are for the external
setup.

## 3. Build the images

Compose can't build these images (they use `pull_policy: never`), so build them with plain
`docker build`:

```bash
docker build -t sensorium-backend .
docker build -t sensorium-image-service image_service
docker build -t sensorium-tts-service tts_service
```

The first build installs PyTorch and CUDA libraries and takes 10–20 minutes. The vLLM and
Qdrant images are pulled automatically on first `up`.

## 4. Download the models

```bash
uv run --no-project --with huggingface_hub --with hf_xet python scripts/download_models.py
```

This downloads into `.stack/cache/huggingface` (~16 GB):

| Model                                               | Used by                  | Size    |
| --------------------------------------------------- | ------------------------ | ------- |
| Qwen/Qwen3-14B-AWQ                                  | `llm`                    | 10.0 GB |
| Qwen/Qwen3-TTS-12Hz-1.7B-Base                       | `tts`                    | 4.5 GB  |
| Qwen/Qwen3-Embedding-0.6B                           | `backend` (RAG)          | 1.2 GB  |
| sentence-transformers/clip-ViT-B-32                 | `image_service`          | 0.6 GB  |
| sentence-transformers/clip-ViT-B-32-multilingual-v1 | `image_service`          | 0.5 GB  |
| Systran/faster-whisper-base                         | `backend` (STT)          | 0.15 GB |

Without this step the services download the models themselves on first start, which works but
makes the first start slow and harder to follow.

## 5. Open the port to clients

The compose file publishes the backend on loopback only (`127.0.0.1:8888`), because it was
written for a dev session behind a proxy. For Unity clients on the network to reach it, edit
the `ports` entry of the `qdrant` service in `docker-compose.gpu.yml`:

```yaml
    ports:
      - "8888:8888"
```

## 6. Start

```bash
docker compose -f docker-compose.gpu.yml up -d
docker compose -f docker-compose.gpu.yml logs -f seed llm tts
```

On a first start:

- `tts` loads in under a minute and logs `Ready: voices=[...]`.
- `llm` takes 1–2 minutes (model load, then `torch.compile` and CUDA graph capture) and logs
  `Application startup complete`.
- `seed` loads the vector database and exits with code 0 within seconds:
  ```
  imported museum_text <- /snapshots/museum_text.snapshot (1617 points)
  imported clip <- /snapshots/clip.snapshot (5 points)
  ```
  On later starts it finds the data there and prints `skipped ...: collection already has
  data`.

## 7. Verify

```bash
curl -s localhost:8888/health/models
```

All five models should report `"status": "up"`: `llm`, `embedding`, `stt`, `tts`, `clip`.
Then try a chat and a TTS request:

```bash
curl -N localhost:8888/chat/stream -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Was kann ich im Museum sehen?"}],"rag":true}'

curl -s localhost:8888/speech/synthesize -H 'Content-Type: application/json' \
  -d '{"text":"Herzlich willkommen im Museum."}' | head -c 200
```

On the test machine the chat answered in about 1 second and the TTS took about 4 seconds for a
short sentence. The demo page is at `http://<host>:8888/static/index.html`.

## Operating it

```bash
docker compose -f docker-compose.gpu.yml ps                # status
docker compose -f docker-compose.gpu.yml logs -f backend   # API logs
docker compose -f docker-compose.gpu.yml restart backend   # restart one service
docker compose -f docker-compose.gpu.yml down              # stop; .stack/ is kept
```

## Machines without internet (not yet tested)

The setup above downloads during steps 3–4. For a machine with no network, prepare everything
on a connected machine and copy it over. The images and `.stack/` work as-is, but this flow
has not been run end to end yet:

1. On the connected machine, after steps 3–4:
   ```bash
   docker save sensorium-backend sensorium-image-service sensorium-tts-service \
     vllm/vllm-openai:v0.31.0 qdrant/qdrant:v1.12.4 | gzip > sensorium-images.tar.gz
   tar czf sensorium-models.tar.gz .stack/cache
   ```
2. On the target machine, with the repo checked out at the same commit:
   ```bash
   docker load < sensorium-images.tar.gz
   tar xzf sensorium-models.tar.gz
   ```
   Then continue from step 5.
3. Every service needs `HF_HUB_OFFLINE=1`; otherwise libraries try to reach the Hugging Face
   hub and hang on retries. `docker-compose.gpu.yml` does not set it yet; add it to the
   `environment` of `llm`, `tts`, `backend`, `image_service` and `seed` before starting.
