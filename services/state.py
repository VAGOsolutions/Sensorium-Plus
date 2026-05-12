"""Application state container and initialization helpers."""

import json
import os
import logging
from typing import List, Dict, Any, Optional

from pydantic import BaseModel, ConfigDict
import chromadb
from chromadb.config import Settings

from services.embedding_client import RunPodEmbeddingClient
from services.speech_service import SpeechService

logger = logging.getLogger(__name__)


class AppState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: Any = None
    embedding_model: Any = None
    llm_api_url: str
    model_name: str
    llm_timeout: float = 120.0
    llm_temperature: float = 0.7
    llm_top_p: float = 0.9
    llm_max_tokens: int = 512
    rag_n_results: int = 3
    rag_distance_threshold: float = 25.0
    few_shot_cache: Dict[str, List[Dict]] = {}
    speech_service: Any = None
    session_service: Any = None
    image_service_url: Optional[str] = None


def initialize_rag_system() -> tuple:
    """Initialize RAG system components and return them."""
    try:
        chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        vector_store = chromadb.PersistentClient(
            path=chroma_db_path,
            settings=Settings(anonymized_telemetry=False),
        )

        embedding_endpoint = os.getenv("EMBEDDING_API_URL")
        embedding_model = RunPodEmbeddingClient(endpoint_url=embedding_endpoint)

        logger.info(f"RAG system initialized with RunPod embedding endpoint: {embedding_endpoint}")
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
        default_voice = os.getenv("TTS_DEFAULT_VOICE", "")
        default_language = os.getenv("STT_DEFAULT_LANGUAGE", "de")
        logger.info(f"Speech config: whisper={whisper_model}, device={whisper_device}, lang={default_language}")

        service = SpeechService(
            whisper_model_size=whisper_model,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute,
            default_tts_voice=default_voice or None,
            default_language=default_language,
        )

        logger.info(f"Speech service initialized (whisper={whisper_model}, lang={default_language})")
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
    distance_threshold: float = 25.0,
) -> List[Dict]:
    """Search for relevant documents using RAG."""
    if not vector_store or not embedding_model:
        return []

    try:
        collection = vector_store.get_or_create_collection(
            name="museum_knowledge",
            metadata={"description": "Museum knowledge base for RAG system"},
        )

        query_embedding = embedding_model.encode([query])
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results,
        )

        logger.info(f"Search results: {len(results['documents'][0])} documents found")
        logger.info(f"Distances: {results['distances'][0]}")

        if not results["documents"][0]:
            return []

        formatted_results = []
        for doc, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            if distance < distance_threshold:
                formatted_results.append({
                    "content": doc,
                    "metadata": metadata,
                    "distance": distance,
                })

        return formatted_results

    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        return []
