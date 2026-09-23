"""
Embedding clients, selected via EMBEDDING_BACKEND:

  local   — Qwen3-Embedding-0.6B loaded in-process (no network at query time)
  runpod  — self-hosted Qwen3-Embedding pod (no auth, model=Qwen/Qwen3-Embedding-0.6B)
  litellm — LiteLLM proxy (Bearer key, model=qwen3-embedding-0-6b-4k)

All three run the same Qwen3-Embedding-0.6B and return 1024-dim vectors —
measured cosine between local and proxy output on indexed chunks is 0.9995 —
so switching backends does not require re-indexing.
"""
import os
import httpx
import numpy as np
from typing import List, Optional, Union
import logging

logger = logging.getLogger(__name__)

# Per-backend defaults for endpoint URL, model id and API key, applied when the
# generic EMBEDDING_* vars are unset.
_BACKEND_DEFAULTS = {
    "runpod": {
        "url_env": "RUNPOD_EMBEDDING_URL",
        "key_env": "RUNPOD_EMBEDDING_API_KEY",
        "model": "Qwen/Qwen3-Embedding-0.6B",
    },
    "litellm": {
        "url_env": "LITELLM_API_URL",
        "key_env": "LITELLM_API_KEY",
        "model": "qwen3-embedding-0-6b-4k",
    },
}

DEFAULT_BACKEND = "local"

LOCAL_MODEL_DEFAULT = "Qwen/Qwen3-Embedding-0.6B"


class EmbeddingClient:
    """OpenAI-compatible embedding client with pluggable backend."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        backend: Optional[str] = None,
        timeout: float = 120.0,
    ):
        """
        Args:
            endpoint_url: Base URL. Defaults to $EMBEDDING_API_URL, then the
                backend-specific URL var.
            api_key: Bearer token. Defaults to $EMBEDDING_API_KEY, then the
                backend-specific key var. Omitted from requests when empty.
            model: Model id. Defaults to $EMBEDDING_MODEL, then the backend default.
            backend: "runpod" or "litellm". Defaults to $EMBEDDING_BACKEND.
        """
        self.backend = (backend or os.getenv("EMBEDDING_BACKEND") or DEFAULT_BACKEND).lower()
        defaults = _BACKEND_DEFAULTS.get(self.backend)
        if defaults is None:
            raise ValueError(
                f"Unknown EMBEDDING_BACKEND={self.backend!r}. "
                f"Expected one of: local, {', '.join(_BACKEND_DEFAULTS)}"
            )

        endpoint_url = (
            endpoint_url
            or os.getenv("EMBEDDING_API_URL")
            or os.getenv(defaults["url_env"])
        )
        if not endpoint_url:
            raise ValueError(
                f"endpoint_url, EMBEDDING_API_URL or {defaults['url_env']} must be set "
                f"(EMBEDDING_BACKEND={self.backend})"
            )

        self.endpoint_url = endpoint_url.rstrip("/")
        self.embedding_endpoint = f"{self.endpoint_url}/v1/embeddings"
        self.api_key = api_key or os.getenv("EMBEDDING_API_KEY") or os.getenv(defaults["key_env"])
        self.model = model or os.getenv("EMBEDDING_MODEL") or defaults["model"]
        self.timeout = timeout

        logger.info(
            f"Initialized Embedding client: backend={self.backend} "
            f"url={self.endpoint_url} model={self.model} auth={'yes' if self.api_key else 'no'}"
        )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def encode(
        self,
        sentences: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True
    ) -> np.ndarray:
        """
        Generate text embeddings

        Args:
            sentences: Single text string or list of texts
            batch_size: Batch size
            show_progress_bar: Whether to show progress bar
            convert_to_numpy: Whether to convert to numpy array

        Returns:
            Embedding vector array
        """
        if isinstance(sentences, str):
            sentences = [sentences]

        all_embeddings = []

        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i+batch_size]

            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        self.embedding_endpoint,
                        headers=self._headers(),
                        json={
                            "model": self.model,
                            "input": batch
                        }
                    )

                    if response.status_code == 200:
                        data = response.json()
                        # Endpoints may return results out of order; sort by index
                        # so vectors line up with the input batch.
                        items = sorted(data["data"], key=lambda x: x.get("index", 0))
                        embeddings = [item["embedding"] for item in items]
                        all_embeddings.extend(embeddings)
                    else:
                        error_msg = (
                            f"Embedding API error ({self.backend}): "
                            f"{response.status_code} - {response.text[:200]}"
                        )
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)

            except httpx.HTTPError as e:
                error_msg = f"HTTP error calling embedding API ({self.backend}): {e}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            except RuntimeError:
                raise
            except Exception as e:
                error_msg = f"Error calling embedding API ({self.backend}): {e}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e

        if convert_to_numpy:
            return np.array(all_embeddings)
        else:
            return all_embeddings


# Backwards-compatible alias: the client is no longer RunPod-specific.
RunPodEmbeddingClient = EmbeddingClient


class LocalEmbeddingClient:
    """In-process sentence-transformers client — no network at query time.

    The model is loaded lazily on first use so app startup stays fast; weights
    are cached under $HF_HOME, which docker-compose mounts on a volume so the
    download happens once rather than on every rebuild.
    """

    backend = "local"

    def __init__(
        self,
        model: Optional[str] = None,
        device: Optional[str] = None,
        endpoint_url: Optional[str] = None,  # accepted for interface parity
    ):
        self.model = model or os.getenv("EMBEDDING_MODEL") or LOCAL_MODEL_DEFAULT
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.endpoint_url = f"local:{self.model}"
        self.api_key = None
        self._st = None
        logger.info(
            f"Initialized Embedding client: backend=local model={self.model} device={self.device}"
        )

    def _headers(self) -> dict:
        """Present for interface parity with the HTTP client (health probe)."""
        return {}

    def _load(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading local embedding model {self.model} (device={self.device})")
            try:
                # Prefer the cached copy: without local_files_only the hub is
                # contacted for a revision check on every load, so an offline
                # host hangs on retries even though the weights are present.
                self._st = SentenceTransformer(
                    self.model, device=self.device, local_files_only=True
                )
            except Exception:
                logger.info("Model not in cache — downloading (needs network, once)")
                self._st = SentenceTransformer(self.model, device=self.device)
            logger.info("Local embedding model ready")
        return self._st

    def encode(
        self,
        sentences: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        if isinstance(sentences, str):
            sentences = [sentences]
        return self._load().encode(
            sentences,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=convert_to_numpy,
        )


def build_embedding_client(backend: Optional[str] = None, **kwargs):
    """Return the client for EMBEDDING_BACKEND: local, runpod or litellm."""
    backend = (backend or os.getenv("EMBEDDING_BACKEND") or DEFAULT_BACKEND).lower()
    if backend == "local":
        return LocalEmbeddingClient(**kwargs)
    return EmbeddingClient(backend=backend, **kwargs)
