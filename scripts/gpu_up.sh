#!/usr/bin/env bash
# Post-create for a concierge dev session on a GPU box: builds and starts the whole stack in
# docker-compose.gpu.yml. Safe to re-run, e.g. after a git pull or in a new session.
set -euo pipefail
cd "$(dirname "$0")/.."

# The dev container only has the static docker CLI. Compose v2, not v5: v5 always lists
# networks, which the docker-socket-proxy (NETWORKS=0) answers with 403.
COMPOSE_VERSION=v2.40.3
bin="${XDG_BIN_HOME:-$HOME/.local/bin}/docker-compose-$COMPOSE_VERSION"  # under $WS: survives release
if [ ! -x "$bin" ]; then
  mkdir -p "$(dirname "$bin")"
  curl -fsSL -o "$bin.tmp" "https://github.com/docker/compose/releases/download/$COMPOSE_VERSION/docker-compose-linux-x86_64"
  chmod +x "$bin.tmp" && mv "$bin.tmp" "$bin"
fi
mkdir -p ~/.docker/cli-plugins && ln -sf "$bin" ~/.docker/cli-plugins/docker-compose

# No buildx either, so compose can't build: plain docker build (legacy builder) instead.
docker build -t sensorium-backend .
docker build -t sensorium-image-service image_service
docker build -t sensorium-tts-service tts_service
docker compose -f docker-compose.gpu.yml up -d

cat <<'EOF'

Started. The first start downloads ~20 GB of models and seeds Qdrant, which takes a while:
  docker compose -f docker-compose.gpu.yml logs -f seed llm tts
Ready when the seed log says "indexed" and this answers:
  curl localhost:8888/health
Demo UI: https://<this IDE host>/proxy/8888/static/index.html
EOF
