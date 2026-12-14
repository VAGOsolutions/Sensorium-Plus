#!/usr/bin/env bash
# Runs tts_service natively on macOS with Apple Silicon MLX acceleration (RTF ~0.28).
# Docker Desktop on macOS runs a Linux VM without Metal/MLX passthrough, so the
# Docker backend reaches this server via http://host.docker.internal:8002.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="tts_service/.venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating Python 3.12 venv for tts_service (MLX)..."
  uv venv --python 3.12 "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -r tts_service/requirements-mac.txt
fi

export TTS_ENGINE="${TTS_ENGINE:-mlx}"
export TTS_MODEL="${TTS_MODEL:-mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit}"
export TTS_LANGUAGE="${TTS_LANGUAGE:-german}"
export VOICES_DIR="${VOICES_DIR:-$PWD/tts_service/voices}"

exec "$VENV_DIR/bin/python" -m uvicorn --app-dir tts_service server:app --host 0.0.0.0 --port "${TTS_PORT:-8002}"
