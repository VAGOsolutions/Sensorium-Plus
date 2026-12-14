FROM python:3.12-slim

WORKDIR /app

# sox backs qwen-tts' audio utils; libsndfile1 backs soundfile; ffmpeg encodes mp3.
RUN apt-get update && apt-get install -y --no-install-recommends sox libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout=300 --retries=3 -r requirements.txt

COPY server.py .

# Weights come from the mounted cache, not the image, so the image stays code + deps only.
ENV HF_HOME=/root/.cache/huggingface

EXPOSE 8002

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8002"]
