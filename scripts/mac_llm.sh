#!/usr/bin/env bash
# Runs Gemma 4 12B natively on macOS with Apple Silicon MLX acceleration via vllm-metal.
# Docker Desktop on macOS runs a Linux VM without Metal/MLX passthrough, so the
# Docker backend reaches this server via http://host.docker.internal:8000.
set -euo pipefail

MODEL="${LLM_MODEL:-mlx-community/gemma-4-12B-it-4bit}"
PORT="${LLM_PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name "$MODEL" \
  --port "$PORT" \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
