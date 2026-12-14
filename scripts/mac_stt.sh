#!/usr/bin/env bash
# Runs Cohere Transcribe 2 natively on macOS with Apple Silicon MLX acceleration (`mlx-audio`).
# Docker Desktop on macOS cannot run the NVIDIA CUDA `vllm/vllm-openai:cohere-asr-v2` image,
# so the Docker backend reaches this server via http://host.docker.internal:8003.
set -euo pipefail
cd "$(dirname "$0")/.."

# Shares the MLX Python 3.12 venv with tts_service (same mlx-audio + fastapi stack).
VENV_DIR="tts_service/.venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating Python 3.12 venv for MLX audio services..."
  uv venv --python 3.12 "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -r tts_service/requirements-mac.txt
fi

export STT_MODEL="${STT_MODEL:-mlx-community/cohere-transcribe-2.0-8bit}"
export STT_SERVED_NAME="${STT_SERVED_NAME:-cohere}"
export STT_DEFAULT_LANGUAGE="${STT_DEFAULT_LANGUAGE:-de}"

exec "$VENV_DIR/bin/python" -m uvicorn --app-dir stt_service server:app --host 0.0.0.0 --port "${STT_PORT:-8003}"
