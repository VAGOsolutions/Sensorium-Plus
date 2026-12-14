#!/usr/bin/env bash
# Runs tts_service natively on macOS with Apple Silicon GPU acceleration (MPS).
# Docker Desktop on macOS runs a Linux VM without Metal/MPS passthrough, so the
# Docker backend reaches this server via http://host.docker.internal:8002.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="tts_service/.venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating Python 3.12 venv for tts_service (MPS)..."
  uv venv --python 3.12 "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -r tts_service/requirements.txt
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export TTS_DEVICE="${TTS_DEVICE:-mps}"
export TTS_DTYPE="${TTS_DTYPE:-bfloat16}"
export TTS_LANGUAGE="${TTS_LANGUAGE:-german}"
export VOICES_DIR="${VOICES_DIR:-$PWD/tts_service/voices}"

exec "$VENV_DIR/bin/python" -m uvicorn --app-dir tts_service server:app --host 0.0.0.0 --port "${TTS_PORT:-8002}"
