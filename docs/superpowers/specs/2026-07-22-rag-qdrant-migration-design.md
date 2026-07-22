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

## Component Changes (6 areas)

1. **New top-level `docker-compose.yml`** (repo root): shared Qdrant only,
   named volume `qdrant_storage`, ports `6333:6333`.
2. **`image_service/docker-compose.yml`**: remove its own `qdrant` service and
   volume; `app` connects to the external shared Qdrant via `QDRANT_URL`.
   `image_service/pipelines.py` is unchanged (already reads `QDRANT_URL`).
3. **`services/state.py`** (read path):
   - `initialize_rag_system()`: ChromaDB `PersistentClient` → Qdrant client
     (`QDRANT_URL`, default `http://localhost:6333`).
   - `search_documents()`: L2 `collection.query` + `distance <= 25.0` → Qdrant
     cosine search + `score >= threshold`. Return shape `{content, metadata,
     distance/score}` preserved so `routers/chat.py` needs no change.
4. **`scripts/load_documents.py`** (write path):
   - `store_in_database()`: `collection.add(...)` → Qdrant upsert (recreate
     collection semantics preserved). parse→chunk→embed via RunPod unchanged.
   - metadata `{chunk_id, source, total_chunks, type, filename, parser}` → Qdrant
     payload; raw text → payload `content`.
5. **`pyproject.toml`**: remove `chromadb`, add `qdrant-client`.
6. **`README.md` + `env.example`**: update Quick Start startup order, add
   `QDRANT_URL`, remove `CHROMA_DB_PATH`.

Cleanup: `git rm --cached chroma_db/`, add to `.gitignore`.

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

**Integration (needs Qdrant + RunPod online, manual/script):**
- Run `load_documents.py` → `/health` shows `rag.collection.count == 1618`.
- End-to-end: ask a museum-knowledge question (Rhino robot / Synchrotron),
  confirm RAG hit and grounded answer.
- Regression: image search still works (shared Qdrant `clip` collection intact).

**Baseline comparison:** before migration, record recall for representative
queries against current ChromaDB; after migration, run the same queries against
Qdrant and compare retrieved docs to guard against recall regression.

## Out of Scope

- Unifying text and image into one vector *space* (would require a shared
  embedding model, e.g. multimodal CLIP; separate future decision).
- Changing the embedding model or RunPod deployment.
- Voice pipeline changes.
