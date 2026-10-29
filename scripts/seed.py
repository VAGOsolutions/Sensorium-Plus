"""One-shot seeding for a fresh stack (docker-compose.gpu.yml): fills the vector database, skipping
whatever is already there.

A collection with a snapshot in SEED_SNAPSHOTS (<collection>.snapshot, see qdrant_snapshot.py) is
restored from it. Anything still missing is built from source: RAG documents into Qdrant and the
bundled exhibit images into the image service, which takes minutes of CPU embedding.

Usage (from the project root): python scripts/seed.py
"""
import os
import sys
import time
from pathlib import Path

import httpx
from qdrant_client import QdrantClient

# Run as a plain script, not `-m scripts.seed`: load_documents (and scripts/__init__.py, which
# imports it) only works with scripts/ itself on sys.path, which running the file directly gives.
from load_documents import DocumentLoader
from qdrant_snapshot import COLLECTIONS, restore_collection

QDRANT_URL = os.environ["QDRANT_URL"]
IMAGE_SERVICE_URL = os.environ["IMAGE_SERVICE_URL"]
IMAGES = Path(os.getenv("SEED_IMAGES", "/seed-images"))
SNAPSHOTS = Path(os.getenv("SEED_SNAPSHOTS", "/snapshots"))


def wait_for(url: str, timeout_s: int = 1200) -> httpx.Response:
    # the image service only answers once its CLIP models are downloaded and loaded
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            r = httpx.get(url, timeout=10)
            if r.status_code == 200:
                return r
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            sys.exit(f"seed: gave up waiting for {url}")
        time.sleep(5)


wait_for(f"{QDRANT_URL}/readyz")
for name in COLLECTIONS:
    snapshot = SNAPSHOTS / f"{name}.snapshot"
    if snapshot.exists():
        restore_collection(name, snapshot)

if QdrantClient(url=QDRANT_URL).collection_exists("museum_text"):
    print("seed: museum_text already loaded")
elif not DocumentLoader().run():
    sys.exit(1)

if wait_for(f"{IMAGE_SERVICE_URL}/stats").json()["indexed_images"]:
    print("seed: images already indexed")
else:
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in sorted(IMAGES.glob("*.jpg"))]
    httpx.post(f"{IMAGE_SERVICE_URL}/index", files=files, timeout=900).raise_for_status()
    print(f"seed: indexed {len(files)} images")
