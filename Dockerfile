FROM python:3.11-slim

WORKDIR /app

# uv resolves from the committed uv.lock, so container and host get identical deps.
RUN pip install --no-cache-dir uv

# Dependency layer: only invalidated when the manifests change, not on code edits.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev

COPY app.py ./
COPY routers/ ./routers/
COPY services/ ./services/
COPY prompts/ ./prompts/
COPY scripts/ ./scripts/
COPY static/ ./static/
COPY data/ ./data/

# faster-whisper downloads its model on first use; caching it on a volume keeps
# restarts fast. logs/ and the SQLite file are written at runtime.
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p logs .cache/huggingface

EXPOSE 8888

CMD ["uv", "run", "--frozen", "--no-dev", "python", "app.py"]
