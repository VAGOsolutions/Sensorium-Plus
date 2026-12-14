"""Application state container and initialization helpers."""

import json
import os
import logging
from typing import List, Dict, Any, Optional

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient

from services.embedding_client import build_embedding_client
from services.speech_service import SpeechService

logger = logging.getLogger(__name__)


class AppState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: Any = None
    embedding_model: Any = None
    llm_api_url: str
    llm_api_key: Optional[str] = None
    model_name: str
    llm_timeout: float = 120.0
    llm_temperature: float = 0.7
    llm_top_p: float = 0.9
    llm_max_tokens: int = 512
    rag_n_results: int = 3
    rag_score_threshold: float = 0.4
    few_shot_cache: Dict[str, List[Dict]] = {}
    speech_service: Any = None
    session_service: Any = None
    image_service_url: Optional[str] = None


def initialize_rag_system() -> tuple:
    """Initialize RAG system components and return them."""
    try:
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        vector_store = QdrantClient(url=qdrant_url)

        embedding_model = build_embedding_client()

        logger.info(
            f"RAG system initialized with Qdrant at {qdrant_url} "
            f"and {embedding_model.backend} embedding endpoint: "
            f"{embedding_model.endpoint_url} (model={embedding_model.model})"
        )
        return vector_store, embedding_model

    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        return None, None


def initialize_speech_service() -> Optional[SpeechService]:
    """Initialize Speech service (STT + TTS) and return it."""
    try:
        whisper_model = os.getenv("WHISPER_MODEL", "base")
        whisper_device = os.getenv("WHISPER_DEVICE", "auto")
        whisper_compute = os.getenv("WHISPER_COMPUTE_TYPE", "auto")
        default_voice = os.getenv("TTS_DEFAULT_VOICE", "children_voice")
        default_language = os.getenv("STT_DEFAULT_LANGUAGE", "de")

        # Backend selection: "local" (default) or "remote" (OpenAI-compatible endpoint).
        stt_backend = os.getenv("STT_BACKEND", "local").lower()
        tts_backend = os.getenv("TTS_BACKEND", "local").lower()

        stt_client = None
        tts_client = None

        if stt_backend == "remote":
            stt_url = os.getenv("STT_API_URL")
            if not stt_url:
                logger.warning("STT_BACKEND=remote but STT_API_URL unset — falling back to local")
                stt_backend = "local"
            else:
                from services.remote_speech_client import RemoteSTTClient
                stt_client = RemoteSTTClient(
                    endpoint_url=stt_url,
                    api_key=os.getenv("STT_API_KEY") or os.getenv("SPEECH_API_KEY"),
                    model=os.getenv("STT_MODEL", "cohere"),
                    response_format=os.getenv("STT_RESPONSE_FORMAT", "json"),
                )

        if tts_backend == "remote":
            tts_url = os.getenv("TTS_API_URL")
            if not tts_url:
                logger.warning("TTS_BACKEND=remote but TTS_API_URL unset — falling back to local")
                tts_backend = "local"
            else:
                from services.remote_speech_client import RemoteTTSClient
                tts_client = RemoteTTSClient(
                    endpoint_url=tts_url,
                    api_key=os.getenv("TTS_API_KEY") or os.getenv("SPEECH_API_KEY"),
                    model=os.getenv("TTS_MODEL", "qwen3-tts"),
                    audio_format=os.getenv("TTS_AUDIO_FORMAT", "mp3"),
                    timeout=float(os.getenv("TTS_TIMEOUT", "300")),
                )

        logger.info(
            f"Speech config: stt_backend={stt_backend}, tts_backend={tts_backend}, "
            f"whisper={whisper_model}, lang={default_language}"
        )

        service = SpeechService(
            whisper_model_size=whisper_model,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute,
            default_tts_voice=default_voice or None,
            default_language=default_language,
            stt_backend=stt_backend,
            tts_backend=tts_backend,
            stt_client=stt_client,
            tts_client=tts_client,
        )

        logger.info(f"Speech service initialized (stt={stt_backend}, tts={tts_backend}, lang={default_language})")
        return service

    except Exception as e:
        logger.error(f"Failed to initialize speech service: {e}")
        return None


def load_few_shot_messages(profile: str = "adults") -> List[Dict]:
    """Load few-shot messages based on audience profile."""
    profile_files = {
        "children": "prompts/children.json",
        "students": "prompts/students.json",
        "adults": "prompts/adults.json",
        "experts": "prompts/experts.json",
    }

    filepath = profile_files.get(profile, "prompts/adults.json")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except FileNotFoundError:
        logger.error(f"Few-shot file not found: {filepath}")
        return []
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {filepath}: {e}")
        return []
    except Exception as e:
        logger.error(f"Error loading {filepath}: {e}")
        return []


def preload_few_shot_messages() -> Dict[str, List[Dict]]:
    """Preload all few-shot messages at startup."""
    profiles = ["children", "students", "adults", "experts"]
    cache = {}
    for profile in profiles:
        messages = load_few_shot_messages(profile)
        cache[profile] = messages
        logger.info(f"Preloaded {len(messages)} messages for {profile}")
    return cache


def search_documents(
    query: str,
    vector_store: Any,
    embedding_model: Any,
    audience_profile: str = "adults",
    n_results: int = 3,
    score_threshold: float = 0.4,
) -> List[Dict]:
    """Search for relevant documents using RAG (Qdrant cosine similarity).

    Returns dicts of {content, metadata, score} where higher score == closer.
    Only points with score >= score_threshold are returned.
    """
    if not vector_store or not embedding_model:
        return []

    try:
        query_embedding = embedding_model.encode([query])
        # encode returns a 2-D array/list ([[...]]); Qdrant wants a flat vector.
        query_vector = list(query_embedding[0])

        response = vector_store.query_points(
            collection_name="museum_text",
            query=query_vector,
            limit=n_results,
            with_payload=True,
        )
        points = response.points

        logger.info(f"Search results: {len(points)} documents found")
        logger.info(f"Scores: {[p.score for p in points]}")

        formatted_results = []
        for point in points:
            if point.score >= score_threshold:
                payload = dict(point.payload or {})
                content = payload.pop("content", "")
                formatted_results.append({
                    "content": content,
                    "metadata": payload,
                    "score": point.score,
                })

        return formatted_results

    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        return []
