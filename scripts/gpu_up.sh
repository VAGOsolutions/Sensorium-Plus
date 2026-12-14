#!/usr/bin/env bash
# Builds the images, fetches the models and starts the whole stack in docker-compose.gpu.yml.
# Safe to re-run, e.g. after a git pull: unchanged images rebuild from cache, models already
# in ./.stack/cache are skipped. See DEPLOY.md.
set -euo pipefail
cd "$(dirname "$0")/.."

# Compose can't build these images (pull_policy: never), so plain docker build.
docker build -t sensorium-backend .
docker build -t sensorium-image-service image_service
docker build -t sensorium-tts-service tts_service

# The stack runs with HF_HUB_OFFLINE=1, so every model must be in the cache before it starts.
uv run --no-project --with huggingface_hub --with hf_xet python scripts/download_models.py

docker compose -f docker-compose.gpu.yml up -d

cat <<'EOF'

Started. The LLM and Cohere STT take 1-3 minutes to load; follow them with
  docker compose -f docker-compose.gpu.yml logs -f llm stt tts
Ready when all five models report "up":
  curl -s localhost:8888/health/models
Demo UI: http://localhost:8888/static/index.html
EOF
