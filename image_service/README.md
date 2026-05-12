Semantic image search using CLIP embeddings, Haystack, Qdrant and FastAPI.

## How it works

Images are indexed using a CLIP image encoder and stored in Qdrant as vectors. A text query is encoded using a matching CLIP text encoder and compared against the stored image vectors to find the most similar images. Search results not only return the image itself, but metadata such as the image description and keywords. Used as an external image service for the Sensorium+ museum chatbot.

Additionally, a single page website offers the possibility to bulk index images with additional metadata. The indexed images can be retrieved via the search function, which also serves as the search endpoint for the chatbot.

## Setup

Copy `env.example` to `.env` and fill in the secrets:
```bash
cp env.example .env
```
Ask Lucas or Yoli for the `QDRANT_API_KEY`. For `HF_TOKEN`, create a read-only token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

## Running

Make sure [Docker Desktop](https://www.docker.com/products/docker-desktop/) is installed and running, then:

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000`.

To stop the container:
```bash
docker compose down
```

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/index` | Upload and index images |
| `POST` | `/search` | Search images with a text query |
| `GET` | `/stats` | Number of indexed images |

# Session-Based Search

Each search request is tied to a global session ID as default, generated once at application startup. This session ID is combined with the query and `top_k` value to form a unique cache key. A session ID can be provided by external applications and services.

## How it works

1. App starts → session ID is generated once and stored in `app.state`
2. Incoming search request → cache key is built from `session_id + query + top_k`
3. Cache hit → results returned immediately, pipeline is skipped
4. Cache miss → pipeline runs, results are stored in cache

## Cache Key

```python
cache_key = make_cache_key(session_id, query, top_k)
# e.g. "abc-123:apfel:3"
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `query` | `string` | Natural language search query |
| `top_k` | `int` | Number of results to return |
| `session_id` | `string` (optional) | Session ID if provided externally |


## Caching

Search results are cached in-memory using a TTL cache (`cachetools`). Repeated queries with the same text and `top_k` value are served directly from cache without hitting the Qdrant index or re-reading images from disk.

| Property | Value |
|---|---|
| Max entries | 256 |
| TTL | 600s (10 minutes) |
| Cache key | MD5 hash of normalized query + `top_k` |
| Invalidation | Cache is cleared automatically on every `/index` call |

## Notes

- The session ID resets on every application restart
- Cache entries expire after 5 minutes (TTL)

# Fuzzy Reranker

After the initial CLIP retrieval, results are reranked using fuzzy string matching against the document metadata. This improves result ordering when image filenames, descriptions or keywords partially match the search query.

## How it works

1. CLIP retriever returns top candidates ranked by vector similarity
2. For each document, a fuzzy score is computed by matching the query against available metadata
3. The combined score (CLIP score + fuzzy score) determines the final ranking
4. If no metadata is present, the original CLIP ranking is preserved

## Scoring

```python
combined_score = clip_score + fuzzy_score
```

The fuzzy score is calculated using `partial_ratio` from `rapidfuzz`:

| Metadata field | Matching strategy |
|---|---|
| `description` | `partial_ratio` against full description |
| `keywords` | `partial_ratio` per keyword, best match wins |
| `file_path` | Used as fallback if no other metadata present |

## Example

```
Query: "roboter ameca"

Before reranking:
  1. rhino_roboter.jpg                             CLIP: 0.2956
  2. kreisbeschleuninger_teilchenbeschleuniger.jpg  CLIP: 0.2771
  3. ameca_roboter.jpg                             CLIP: 0.2092

After reranking:
  1. ameca_roboter.jpg                             Combined: 0.8821
  2. rhino_roboter.jpg                             Combined: 0.6201
  3. kreisbeschleuninger_teilchenbeschleuniger.jpg  Combined: 0.3814
```

## Notes

- Reranking only runs when at least one document has `description` or `keywords` metadata
- Uses `rapidfuzz` — no ML model required, runs in microseconds
- The reranked score replaces the original CLIP score in the response

## Frontend

Open `static/search_index.html` in a browser to access the search and indexing UI.

## Models

| Task | Model |
|---|---|
| Image Embedding | `clip-ViT-B-32` |
| Text Embedding | `clip-ViT-B-32-multilingual-v1` |