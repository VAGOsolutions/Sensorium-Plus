"""Unit tests for the Qdrant-backed search_documents read path.

These use a mocked Qdrant client + embedding model, so they run without a
live Qdrant server or the (currently offline) RunPod embedding endpoint.
"""

from types import SimpleNamespace

import numpy as np

from services.state import search_documents


class FakeEmbedding:
    """Stand-in for RunPodEmbeddingClient.encode -> np.ndarray."""

    def __init__(self, vector=None):
        self._vector = vector if vector is not None else [0.1, 0.2, 0.3]

    def encode(self, sentences):
        return np.array([self._vector])


def make_point(content, score, metadata=None):
    """Mimic a qdrant_client ScoredPoint: .payload dict + .score float."""
    payload = {"content": content}
    if metadata:
        payload.update(metadata)
    return SimpleNamespace(payload=payload, score=score)


class FakeQdrant:
    """Records the query_points call and returns preset scored points."""

    def __init__(self, points):
        self._points = points
        self.last_call = None

    def query_points(self, collection_name, query, limit, **kwargs):
        self.last_call = {
            "collection_name": collection_name,
            "query": query,
            "limit": limit,
            "kwargs": kwargs,
        }
        return SimpleNamespace(points=self._points)


def test_returns_content_metadata_and_score_key():
    """Result dicts must carry content, metadata, and a `score` key (not distance)."""
    qdrant = FakeQdrant([
        make_point("Rhino robot info", 0.82, {"source": "rhino.pdf", "chunk_id": 1}),
    ])
    results = search_documents(
        query="tell me about the rhino robot",
        vector_store=qdrant,
        embedding_model=FakeEmbedding(),
        n_results=3,
        score_threshold=0.4,
    )
    assert len(results) == 1
    r = results[0]
    assert r["content"] == "Rhino robot info"
    assert r["score"] == 0.82
    assert "distance" not in r
    assert r["metadata"]["source"] == "rhino.pdf"


def test_filters_below_score_threshold():
    """Cosine: higher = closer. Points with score < threshold are dropped."""
    qdrant = FakeQdrant([
        make_point("relevant", 0.75),
        make_point("borderline", 0.41),
        make_point("irrelevant", 0.10),
    ])
    results = search_documents(
        query="q",
        vector_store=qdrant,
        embedding_model=FakeEmbedding(),
        n_results=5,
        score_threshold=0.4,
    )
    contents = [r["content"] for r in results]
    assert contents == ["relevant", "borderline"]


def test_queries_museum_text_collection_with_flat_vector():
    """Query must hit the museum_text collection with a flat 1-D vector."""
    qdrant = FakeQdrant([make_point("x", 0.9)])
    search_documents(
        query="q",
        vector_store=qdrant,
        embedding_model=FakeEmbedding(vector=[0.5, 0.6, 0.7]),
        n_results=2,
        score_threshold=0.4,
    )
    call = qdrant.last_call
    assert call["collection_name"] == "museum_text"
    assert call["limit"] == 2
    # query must be a flat list of floats, not nested [[...]]
    assert list(call["query"]) == [0.5, 0.6, 0.7]


def test_no_vector_store_returns_empty():
    assert search_documents("q", None, FakeEmbedding()) == []


def test_no_embedding_model_returns_empty():
    assert search_documents("q", FakeQdrant([]), None) == []


def test_embedding_failure_degrades_to_empty():
    """If the embedder raises (e.g. endpoint offline), return [] not a crash."""

    class BrokenEmbedding:
        def encode(self, sentences):
            raise RuntimeError("RunPod API error: 404")

    results = search_documents("q", FakeQdrant([]), BrokenEmbedding())
    assert results == []
