# Text RAG Migration: ChromaDB → Qdrant

**Date:** 2026-07-22
**Status:** Approved (design)

## Goal

Migrate the main backend's text RAG store from embedded ChromaDB to the shared
Qdrant instance already used by the image service, so that text and image
vectors live in one Qdrant engine (separate collections). Remove ChromaDB
entirely.

## Motivation

- The system currently runs two vector stores: Qdrant (images, in `image_service/`)
  and embedded ChromaDB (text RAG, main backend). Unifying onto Qdrant removes a
  second stack to maintain.
- `chroma_db/chroma.sqlite3` is git-tracked and its bytes change every time the
  ChromaDB client initializes (internal maintenance writes under
  `journal_mode=delete`), producing binary diff noise. Migration removes this.
- Qdrant is production-grade (standalone service, concurrency, scaling); the
  embedded ChromaDB is prototype-grade.

## Current State (verified facts)

| Aspect | Text (ChromaDB) | Image (Qdrant) |
|---|---|---|
| Store | ChromaDB, collection `museum_knowledge` | Qdrant, collection `clip` |
| Embedder | RunPod `Qwen/Qwen3-Embedding-0.6B` | CLIP `clip-ViT-B-32` |
| Dimension | **1024** (verified from live store) | **512** |
| Normalized | **Yes** (L2 norm = 1.0, verified) | (CLIP, cosine) |
| Metric | ChromaDB default L2, threshold `distance <= 25.0` | Cosine |
| Raw text stored | Yes (returned as `content`) | filename/description/keywords |

Key read path: `services/state.py` `search_documents()`.
Key write path: `scripts/load_documents.py` `store_in_database()`.
Chunk metadata: `{chunk_id, source, total_chunks, type, filename, parser}`.

## Architecture & Topology

Promote Qdrant from an image-service-internal service to a top-level shared
infrastructure service. Both services connect to it as equals.

```
Before:
  image_service (docker-compose) ── Qdrant (subordinate to image_service, :6333)
  main backend (bare uv run) ────── ChromaDB (in-process, chroma_db/ files)

After:
  top-level docker-compose ── Qdrant (shared, :6333, own volume)
                               ├── collection "clip"        (512d, cosine, image_service)
                               └── collection "museum_text" (1024d, cosine, main backend)
  image_service ──connects──┘
  main backend  ──connects──┘   (http://localhost:6333)
```

**Trade-off:** the main backend's RAG now depends on the shared Qdrant being up.
Startup order becomes: `docker compose up` (Qdrant) → `uv run python app.py`.

### Collection config

- `clip`: 512d, cosine (existing, unchanged).
- `museum_text`: 1024d, **cosine** (Qwen3 vectors verified normalized, so cosine
  is natural and consistent with the image side).

## Component Changes (8 areas)

Updated after spec review — added health.py, split pyproject, concrete threshold.

1. **New top-level `docker-compose.yml`** (repo root): shared Qdrant only,
   pinned image `qdrant/qdrant:v1.12.4`, named volume `qdrant_storage`, ports
   `6333:6333`, on an **external shared Docker network** `sensorium_net`.
2. **`image_service/docker-compose.yml`**: remove its own `qdrant` service and
   volume; `app` joins the same external network `sensorium_net` and keeps
   `QDRANT_URL=http://qdrant:6333` (resolves via the shared network's Qdrant
   service name). `image_service/pipelines.py` code is unchanged.
   - **Network wiring (review finding #2):** both compose files declare
     `networks: { sensorium_net: { external: true } }`; the shared compose
     names its Qdrant service `qdrant` so the DNS name `qdrant` resolves for
     image_service. The main backend runs bare on the host and connects via
     `http://localhost:6333` (published port).
3. **`services/state.py`** (read path):
   - `initialize_rag_system()`: ChromaDB `PersistentClient` → `QdrantClient`
     (`QDRANT_URL`, default `http://localhost:6333`).
   - `search_documents()`: L2 `collection.query` + `distance <= 25.0` → Qdrant
     cosine `query_points` + `score >= threshold`. Return dicts use key
     **`score`** (not `distance`) — higher = closer. `routers/chat.py` only
     reads `content` so its logic is unchanged, but the returned key changes
     `distance` → `score` (review finding #6).
4. **`routers/health.py`** (review finding #1 — was missing): `/health` currently
   calls ChromaDB `vector_store.get_collection("museum_knowledge").count()`.
   Change to Qdrant `client.count("museum_text")` and the new collection name.
5. **`scripts/load_documents.py`** (write path):
   - `store_in_database()`: `collection.add(...)` → Qdrant recreate-collection
     + upsert. parse→chunk→embed via RunPod unchanged.
   - metadata `{chunk_id, source, total_chunks, type, filename, parser}` → Qdrant
     payload; raw text → payload `content`.
6. **Threshold rename + concrete value (review finding #4):** the L2 default
   `25.0` lives in 3 code sites (`AppState.rag_distance_threshold` state.py:30,
   `search_documents` param state.py:126, env default `app.py:54`) plus `.env`.
   Rename to `rag_score_threshold` / `RAG_SCORE_THRESHOLD`, flip comparison to
   `>=`, default **`0.4`** cosine (tunable via the baseline-comparison step).
7. **Both `pyproject.toml` files (review finding #5):** remove `chromadb`, add
   `qdrant-client>=1.12,<2` in **root `pyproject.toml`** (read path) AND
   **`scripts/pyproject.toml`** (write path — `load_documents.py` runs under it).
8. **`README.md` + env templates (review finding #7):** no root `env.example`
   exists — create env guidance / update root `.env` usage: add `QDRANT_URL`,
   add `RAG_SCORE_THRESHOLD=0.4`, remove `CHROMA_DB_PATH` and
   `RAG_DISTANCE_THRESHOLD`. Add `QDRANT_URL` to `image_service/env.example`.
   Update Quick Start: `docker compose up` (shared Qdrant) → `uv run python app.py`.
   Fix the pre-existing README `:8000`/`:8888` backend-port inconsistency.

**Data migration (no embedding needed):** the existing 1618 vectors in ChromaDB
are already-computed 1024-d vectors. A one-off script reads them out
(`collection.get(include=["embeddings","documents","metadatas"])`) and upserts
into the Qdrant `museum_text` collection. This does NOT call the RunPod embedder,
so it works even though the RunPod endpoint is currently offline (404).

Cleanup: `git rm --cached chroma_db/`, add to `.gitignore`.

## Known Blocker (external)

The RunPod embedding endpoint (`EMBEDDING_API_URL`) is currently **offline (404)**.
This does not block the code/infrastructure migration or the vector data
migration (existing vectors are copied directly). It only blocks: (a) re-running
`load_documents.py` to re-embed, and (b) end-to-end query recall verification,
since a live query must be embedded. Those verification steps are deferred until
the embedding endpoint is restored.

## Data Flow (after migration, read path)

```
user query → RunPodEmbeddingClient (Qwen3, 1024d) → Qdrant "museum_text"
           → cosine ANN → filter score >= threshold → {content, metadata}
           → injected into LLM system prompt
```

Only the storage engine changes (ChromaDB → Qdrant); embedding and RAG logic
are unchanged.

## Error Handling

1. **Qdrant unreachable at startup**: `initialize_rag_system()` logs an error,
   marks RAG unavailable, but the backend still starts (pure LLM chat works).
   `/health` `rag` section reflects the real state. (Matches current ChromaDB
   graceful-degrade behavior.)
2. **Collection missing**: `load_documents.py` creates it (recreate semantics).
   `search_documents` degrades to "no RAG context" instead of crashing.
3. **Dimension mismatch**: `museum_text` is created with explicit 1024d. If the
   RunPod model changes output dim, Qdrant rejects the upsert with a clear
   error — safer than ChromaDB's silent first-vector inference.

## Testing Strategy (TDD)

**Unit (no external services, mock Qdrant client):**
- `search_documents` maps Qdrant results to `{content, metadata, distance/score}`
  and applies the threshold correctly (cosine: keep `score >= threshold`).
- Existing `tests/test_chat_history.py` stays green (proves the chat.py call
  boundary is intact).

**Integration (script / partial — embedding endpoint offline):**
- Copy existing 1618 vectors into Qdrant → `/health` shows
  `rag.collection.count == 1618` (works now, no embedding needed).
- Regression: image search still works (shared Qdrant `clip` collection intact).

**Deferred until embedding endpoint restored:**
- Re-run `load_documents.py` (needs embedder).
- End-to-end query recall: ask a museum-knowledge question (Rhino robot /
  Synchrotron), confirm RAG hit and grounded answer (query must be embedded).

**Baseline comparison:** before migration, record recall for representative
queries against current ChromaDB; after migration, run the same queries against
Qdrant and compare retrieved docs to guard against recall regression.

## Out of Scope

- Unifying text and image into one vector *space* (would require a shared
  embedding model, e.g. multimodal CLIP; separate future decision).
- Changing the embedding model or RunPod deployment.
- Voice pipeline changes.
