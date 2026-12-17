#!/usr/bin/env bash
# Option A (Single-GPU NVIDIA stack):
# Builds local images, ensures GPU images (vLLM LLM + Cohere STT) and HF models
# are cached, starts ALL services (qdrant, llm, stt, tts, image_service, backend)
# on GPU 0, and seeds Qdrant snapshots if collections are empty.
#
# Safe to re-run (e.g. after a git pull): unchanged Docker layers use cache,
# already-downloaded models and populated Qdrant collections are skipped.
# See DEPLOY.md.
set -euo pipefail
cd "$(dirname "$0")/.."

# GPU settings: defaults live in docker-compose.gpu.yml (museum, 32 GB); override them per
# machine in .env (e.g. 24 GB cards need LLM_QUANTIZATION=fp8, see the compose header).
# Not exported here, because shell variables would silently override .env.

# Ensure persistent state directories exist under ./.stack/.
mkdir -p .stack/cache/huggingface .stack/cache/vllm .stack/qdrant .stack/db .stack/logs .stack/image-logs

# 1. Build locally maintained service images (pull_policy: never in compose).
echo "==> Building local images (backend, image_service, tts)..."
docker build -t sensorium-backend .
docker build -t sensorium-image-service image_service
docker build -t sensorium-tts-service tts_service

# 2. Ensure remote GPU/DB images exist locally (safe when running offline if already pulled).
for img in \
  "qdrant/qdrant:v1.12.4" \
  "vllm/vllm-openai:v0.32.0" \
  "vllm/vllm-openai:cohere-asr-v2"; do
  if ! docker image inspect "$img" >/dev/null 2>&1; then
    echo "==> Pulling $img..."
    docker pull "$img"
  else
    echo "==> Image already present: $img"
  fi
done

# 3. Pre-fetch all Hugging Face weights (NVIDIA Nemotron-3.5-Bolt-E4B-BF16 LLM,
#    Cohere Transcribe 2 STT, Qwen3-TTS, Qwen3-Embedding, CLIP) so containers
#    can boot with HF_HUB_OFFLINE=1.
echo "==> Ensuring all models are cached in ./.stack/cache/huggingface..."
uv run --no-project --with huggingface_hub --with hf_xet python scripts/download_models.py

# 4. Start the full stack: Qdrant + LLM (GPU 0) + STT (GPU 0) + TTS (GPU 0) + Image Service + Backend.
#    Compose starts llm, waits until healthy, then stt, then tts (can take several minutes).
echo "==> Starting all services (qdrant, llm, stt, tts, image_service, backend)..."
docker compose -f docker-compose.gpu.yml up -d qdrant llm stt tts image_service backend

# 5. Import Qdrant snapshots once if collections are missing/empty (idempotent).
if [ -d "qdrant_snapshots" ] && [ -f "qdrant_snapshots/museum_text.snapshot" ]; then
  echo "==> Checking Qdrant collections (importing snapshots if empty)..."
  docker compose -f docker-compose.gpu.yml run --rm --no-deps \
    -v "$PWD/qdrant_snapshots:/snapshots:ro" \
    backend uv run --frozen --no-dev python -c "
import os, subprocess, sys, time, httpx
url = os.environ['QDRANT_URL'].rstrip('/')
for _ in range(30):
    try:
        if httpx.get(f'{url}/readyz', timeout=2).status_code == 200:
            break
    except Exception:
        pass
    time.sleep(1)
sys.exit(subprocess.call([sys.executable, 'scripts/qdrant_snapshot.py', 'import', '/snapshots']))
" || echo "Warning: Qdrant snapshot import skipped/failed; check qdrant logs."
fi

cat <<'EOF'

Started all Option A services (single GPU 0):
  - llm           (GPU 0, :8001) — nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (vLLM)
  - stt           (GPU 0, :8003) — CohereLabs/cohere-transcribe-2.0-vllm (vLLM)
  - tts           (GPU 0, :8002) — Qwen/Qwen3-TTS-12Hz-1.7B-Base (children_voice)
  - backend       (CPU,   :8888) — FastAPI API + Qwen3-Embedding-0.6B
  - image_service (CPU,   :8000) — CLIP exhibit image search
  - qdrant        (CPU,   :6333) — vector database (museum_text, clip)

LLM and Cohere STT take 1-3 minutes to load; follow startup with:
  docker compose -f docker-compose.gpu.yml logs -f llm stt tts

Ready when all five models report "up":
  curl -s http://localhost:8888/health/models | python3 -m json.tool

Demo UI: http://localhost:8888/demo
Swagger: http://localhost:8888/docs
EOF
