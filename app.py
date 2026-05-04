#!/usr/bin/env python3
"""
Museum Chat API with RAG and Speech
"""

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Any, Optional
import json
import os
import logging
from dotenv import load_dotenv
import httpx
import asyncio
from contextlib import asynccontextmanager

from database import init_db
from session_service import SessionService

# Load environment variables from .env file
load_dotenv()

# RAG imports
import chromadb
from chromadb.config import Settings
from embedding_client import RunPodEmbeddingClient
import numpy as np

# Structured logging
from logger import get_interaction_logger
import uuid
import time

# Speech service
from speech_service import SpeechService

# Shared utilities
from utils import strip_emojis

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    logger.info("Starting Museum Chat API with RAG...")

    await init_db()
    logger.info("SQLite database initialized")
    session_service = SessionService()
    
    # Load configuration from environment
    llm_api_url = os.getenv("LLM_API_URL")
    model_name = os.getenv("MODEL_NAME")
    llm_timeout = float(os.getenv("LLM_TIMEOUT", "120"))
    llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    llm_top_p = float(os.getenv("LLM_TOP_P", "0.9"))
    llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "512"))
    rag_n_results = int(os.getenv("RAG_N_RESULTS", "3"))
    rag_distance_threshold = float(os.getenv("RAG_DISTANCE_THRESHOLD", "25.0"))
    logger.info(f"LLM API URL: {llm_api_url}")
    logger.info(f"Model Name: {model_name}")
    
    # Initialize RAG system
    vector_store, embedding_model = initialize_rag_system()
    
    # Preload few-shot messages
    few_shot_cache = preload_few_shot_messages()
    
    # Initialize Speech service
    speech_service = initialize_speech_service()
    
    # Store in app.state for sharing across requests
    app.state.shared = AppState(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_api_url=llm_api_url,
        model_name=model_name,
        llm_timeout=llm_timeout,
        llm_temperature=llm_temperature,
        llm_top_p=llm_top_p,
        llm_max_tokens=llm_max_tokens,
        rag_n_results=rag_n_results,
        rag_distance_threshold=rag_distance_threshold,
        few_shot_cache=few_shot_cache,
        speech_service=speech_service,
        session_service=session_service
    )
    
    logger.info("App state initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Museum Chat API...")

app = FastAPI(
    lifespan=lifespan,
    title="Museum Chat API",
    description="""
Sensorium Backend

Visitors can ask questions about exhibits via **text** or **voice**, and the owl responds
with audience-adapted answers, optionally enriched by RAG retrieval from the museum knowledge base.

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Check backend readiness (LLM, RAG, Speech) |
| `POST /chat/stream` | Text chat with SSE streaming |
| `POST /chat/voice` | Voice pipeline: Audio in → STT → LLM → TTS → Audio + Text out |
| `POST /speech/transcribe` | Standalone STT: audio file → transcribed text |
| `POST /speech/synthesize` | Standalone TTS: text → base64 MP3 |

## Audience Profiles

`children` · `students` · `adults` · `experts` — each adapts language complexity and TTS voice.
    """,
    version="3.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Limits upload size to max 6 MB
class LimitUploadSizeMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_upload_size: int):
        super().__init__(app)
        self.max_upload_size = max_upload_size

    async def dispatch(self, request: Request, call_next):
        if request.method == "POST":
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > self.max_upload_size:
                return JSONResponse(
                    {"error": "Request too large", "error_type": "request_too_large"},
                    status_code=413
                )
        return await call_next(request)

app.add_middleware(LimitUploadSizeMiddleware, max_upload_size=6 * 1024 * 1024)  # 6 MB




# ── Unified error handling ─────────────────────────────────────────────────
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a consistent JSON error for malformed requests."""
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation Error",
            "detail": str(exc),
            "error_type": "validation_error",
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Catch-all handler to return a consistent JSON error."""
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "error_type": "internal_error",
        },
    )

# Pydantic model for shared state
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

def initialize_rag_system() -> tuple:
    """Initialize RAG system components and return them"""
    try:
        # Initialize vector store
        chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        vector_store = chromadb.PersistentClient(
            path=chroma_db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize embedding model (RunPod endpoint)
        embedding_endpoint = os.getenv("EMBEDDING_API_URL")
        embedding_model = RunPodEmbeddingClient(endpoint_url=embedding_endpoint)
        
        logger.info(f"RAG system initialized with RunPod embedding endpoint: {embedding_endpoint}")
        return vector_store, embedding_model
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        return None, None

def initialize_speech_service() -> Optional[SpeechService]:
    """Initialize Speech service (STT + TTS) and return it"""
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


def preload_few_shot_messages() -> Dict[str, List[Dict]]:
    """Preload all few-shot messages at startup"""
    profiles = ["children", "students", "adults", "experts"]
    cache = {}
    
    for profile in profiles:
        messages = load_few_shot_messages(profile)
        cache[profile] = messages
        logger.info(f"Preloaded {len(messages)} messages for {profile}")
    
    return cache

# Load few-shot prompts for different audience profiles
def load_few_shot_messages(profile: str = "adults") -> List[Dict]:
    """Load few-shot messages based on audience profile"""
    profile_files = {
        "children": "few_shot_children.json",
        "students": "few_shot_students.json", 
        "adults": "few_shot_prompt.json",
        "experts": "few_shot_experts.json"
    }
    
    filepath = profile_files.get(profile, "few_shot_prompt.json")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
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

def search_documents(query: str, vector_store: Any, embedding_model: Any, audience_profile: str = "adults", n_results: int = 3, distance_threshold: float = 25.0) -> List[Dict]:
    """Search for relevant documents using RAG"""
    if not vector_store or not embedding_model:
        return []
    
    try:
        # Get collection
        collection = vector_store.get_or_create_collection(
            name="museum_knowledge",
            metadata={"description": "Museum knowledge base for RAG system"}
        )
        
        # Generate query embedding
        query_embedding = embedding_model.encode([query])
        
        # Search for similar documents
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        
        logger.info(f"Search results: {len(results['documents'][0])} documents found")
        logger.info(f"Distances: {results['distances'][0]}")
        
        if not results['documents'][0]:
            return []
        
        # Format results
        formatted_results = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            if distance < distance_threshold:
                formatted_results.append({
                    "content": doc,
                    "metadata": metadata,
                    "distance": distance
                })
        
        return formatted_results
        
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        return []


class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender (user or assistant)")
    content: str = Field(..., description="Content of the message")

class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "messages": [
                    {"role": "user", "content": "How does the robot work?"}
                ],
                "stream": True,
                "audience": "adults"
            }
        }
    )
    
    messages: List[Message] = Field(..., description="List of chat messages")
    stream: bool = Field(default=True, description="Enable streaming responses")
    audience: str = Field(default="adults", description="Target audience profile")
    rag: bool = Field(default=False, description="Enable RAG functionality")
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for persistent chat history. If omitted, history is not stored."
    )

async def generate_stream(request: ChatRequest, app_state: AppState):
    # Initialize tracking for structured logging
    session_id = str(uuid.uuid4())
    start_time = time.time()
    interaction_logger = get_interaction_logger()
    
    # Use RunPod model endpoint
    logger.info(f"[{session_id}] Using RunPod model endpoint")
    logger.info(f"Using audience profile: {request.audience}")

    history_messages = []
    if request.session_id:
        svc: SessionService = app_state.session_service
        if not await svc.session_exists(request.session_id):
            await svc.create_session(request.session_id, request.audience)
            logger.info(f"Created new session: {request.session_id}")
        history_messages = await svc.get_history(request.session_id)
        logger.info(f"Loaded {len(history_messages)} history messages for session {request.session_id}")
    
    # Get few-shot examples from cache
    few_shot_messages = app_state.few_shot_cache.get(request.audience, [])
    logger.info(f"Using {len(few_shot_messages)} cached few-shot messages for {request.audience} profile")
    
    # Build system prompt with few-shot examples
    system_content = ""
    if few_shot_messages:
        # Extract system content from first few-shot message if it exists
        for msg in few_shot_messages:
            if msg.get("role") == "system":
                system_content = msg.get("content", "")
                break
    
    # If no system content found in few-shot, create basic one
    if not system_content:
        basic_system_messages = {
            "children": "You are a friendly museum assistant who explains scientific concepts to children aged 6-12 in simple and fun language. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "students": "You are an educational museum assistant who provides moderate technical explanations to students aged 13-18. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "adults": "You are a professional museum assistant who provides accurate and concise explanations to adult visitors. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "experts": "You are a technical expert museum assistant who provides precise technical details to professionals. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>"
        }
        system_content = basic_system_messages.get(request.audience, basic_system_messages["adults"])
    
    # Ensure no-emoji instruction is always present in system prompt
    if "emoji" not in system_content.lower():
        system_content += "\nIMPORTANT: Do NOT use any emojis in your responses."
    
    # Add few-shot examples to system prompt
    if few_shot_messages:
        system_content += "\n\nHere are some examples of how to respond:\n"
        for msg in few_shot_messages:
            if msg.get("role") == "user":
                system_content += f"\nUser: {msg.get('content', '')}"
            elif msg.get("role") == "assistant":
                system_content += f"\nAssistant: {msg.get('content', '')}"
        
        logger.info(f"Added {len(few_shot_messages)} few-shot examples to system prompt for {request.audience} profile")
    
    system_message = {
        "role": "system",
        "content": system_content
    }
    
    # Add RAG context when enabled
    rag_context = ""
    retrieved_docs = []  # Initialize for structured logging
    if request.rag:
        # Get the last user message for RAG search
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if user_messages:
            last_user_message = user_messages[-1].content
            logger.info(f"[{session_id}] Searching for RAG context: {last_user_message}")
            
            try:
                # Search for relevant documents
                retrieved_docs = search_documents(
                    query=last_user_message,
                    vector_store=app_state.vector_store,
                    embedding_model=app_state.embedding_model,
                    audience_profile=request.audience,
                    n_results=app_state.rag_n_results,
                    distance_threshold=app_state.rag_distance_threshold
                )
                
                if retrieved_docs:
                    # Build RAG context
                    context_parts = []
                    for i, doc in enumerate(retrieved_docs, 1):
                        context_parts.append(f"Reference {i}: {doc['content']}")
                    
                    rag_context = "\n\n".join(context_parts)
                    logger.info(f"Added RAG context with {len(retrieved_docs)} documents")
                else:
                    logger.info("No relevant documents found for RAG context")
            except Exception as e:
                logger.error(f"RAG search failed: {e}. Continuing without RAG context.")
                # Continue without RAG context (graceful degradation)
    
    # Build messages: system message + user messages
    full_messages = [system_message]
    
    # Add RAG context if available
    if rag_context:
        rag_system_message = {
            "role": "system", 
            "content": f"Answer the question based on the following reference documents:\n\n{rag_context}\n\nPlease provide accurate and well-founded answers based on the reference documents."
        }
        full_messages.append(rag_system_message)
    
    # Add user messages
    full_messages.extend([msg.model_dump() for msg in request.messages])
    
    # Convert messages to API format
    api_messages = []
    for i, msg in enumerate(full_messages):
        content = msg["content"]
        
        # Always add /nothink prefix to the last user message to disable thinking process
        if msg["role"] == "user" and i == len(full_messages) - 1:
            content = "/nothink " + content
            logger.info("Added /nothink prefix to disable model thinking process")
        
        api_messages.append({
            "role": msg["role"],
            "content": content
        })
    
    # Prepare RunPod API request 
    api_payload = {
        "model": app_state.model_name,  # Pin the model name
        "messages": api_messages,
        "stream": request.stream,
        "temperature": app_state.llm_temperature,
        "top_p": app_state.llm_top_p,
        "max_tokens": app_state.llm_max_tokens
    }
    
    logger.info(f"Making request to RunPod with {len(api_messages)} messages")
    logger.info(f"RunPod payload: {json.dumps(api_payload, indent=2, ensure_ascii=False)}")
    
    try:
        async with httpx.AsyncClient(timeout=app_state.llm_timeout) as client:
            async with client.stream(
                "POST", 
                f"{app_state.llm_api_url}/v1/chat/completions", 
                json=api_payload
            ) as response:
                logger.info(f"RunPod response status: {response.status_code}")
                
                if response.status_code != 200:
                    error_detail = f"RunPod API request failed with status {response.status_code}"
                    try:
                        error_body = await response.text()
                        error_detail += f": {error_body}"
                        logger.error(f"Error response body: {error_body}")
                    except Exception as read_error:
                        logger.error(f"Failed to read error response body: {str(read_error)}")
                    
                    error_message = f"data: {json.dumps({'error': error_detail, 'error_type': 'runpod_error'})}\n\n"
                    yield error_message
                    return
                
                logger.info("Streaming RunPod response...")
                full_response = ""
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            # Handle SSE format: "data: {...}"
                            if line.startswith("data: "):
                                line = line[6:]  # Remove "data: " prefix
                            
                            if line == "[DONE]":
                                # Log the complete interaction BEFORE breaking
                                logger.info(f"[{session_id}] RunPod response completed successfully (DONE)")
                                response_time_ms = (time.time() - start_time) * 1000
                                user_query = request.messages[-1].content if request.messages else ""
                                
                                interaction_logger.log_interaction(
                                    session_id=session_id,
                                    user_query=user_query,
                                    audience=request.audience,
                                    rag_enabled=request.rag,
                                    retrieved_documents=retrieved_docs,
                                    full_prompt_messages=api_messages,
                                    llm_response=full_response,
                                    response_time_ms=response_time_ms,
                                    metadata={
                                        "model": app_state.model_name,
                                        "rag_context_length": len(rag_context),
                                        "num_retrieved_docs": len(retrieved_docs)
                                    }
                                )
                                 # ── NEW: Persist user + assistant messages ─
                                if request.session_id and full_response:
                                    await app_state.session_service.append_messages(
                                        request.session_id,
                                        [
                                            {"role": "user",      "content": user_query},
                                            {"role": "assistant", "content": full_response},
                                        ]
                                    )
                                    logger.info(f"Saved 2 messages for session {request.session_id}")
                                # ──────────────────────────────────────────
                        
                                logger.info(f"[{session_id}] Logged interaction: {response_time_ms:.2f}ms")
                                break
                            
                            data = json.loads(line)
                            
                            # Handle OpenAI-compatible streaming format
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    # Remove emojis from model output
                                    content = strip_emojis(content)
                                    full_response += content
                                    # Stream each chunk immediately
                                    if content:
                                        sse_data = json.dumps({"content": content})
                                        yield f"data: {sse_data}\n\n"
                            
                            # Check if this is the final message
                            if data.get("choices", [{}])[0].get("finish_reason"):
                                # Log the complete interaction BEFORE breaking
                                logger.info(f"[{session_id}] RunPod response completed successfully")
                                response_time_ms = (time.time() - start_time) * 1000
                                user_query = request.messages[-1].content if request.messages else ""
                                
                                interaction_logger.log_interaction(
                                    session_id=session_id,
                                    user_query=user_query,
                                    audience=request.audience,
                                    rag_enabled=request.rag,
                                    retrieved_documents=retrieved_docs,
                                    full_prompt_messages=api_messages,
                                    llm_response=full_response,
                                    response_time_ms=response_time_ms,
                                    metadata={
                                        "model": app_state.model_name,
                                        "rag_context_length": len(rag_context),
                                        "num_retrieved_docs": len(retrieved_docs)
                                    }
                                )

                                # ── NEW: Persist user + assistant messages ─
                                if request.session_id and full_response:
                                    await app_state.session_service.append_messages(
                                        request.session_id,
                                        [
                                            {"role": "user",      "content": user_query},
                                            {"role": "assistant", "content": full_response},
                                        ]
                                    )
                                    logger.info(f"Saved 2 messages for session {request.session_id}")
                                # ──────────────────────────────────────────
                                
                                logger.info(f"[{session_id}] Logged interaction: {response_time_ms:.2f}ms")
                                break
                                
                        except json.JSONDecodeError:
                            continue
        
    except httpx.TimeoutException as e:
        error_msg = f"RunPod request timeout: {str(e)}"
        logger.error(f"RunPod timeout: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_timeout'})}\n\n"
        yield error_message
    except httpx.ConnectError as e:
        error_msg = f"RunPod connection error: {str(e)}"
        logger.error(f"RunPod connection error: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_connection'})}\n\n"
        yield error_message
    except Exception as e:
        error_msg = f"RunPod generation failed: {str(e)}"
        logger.error(f"RunPod error: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_error'})}\n\n"
        yield error_message

@app.get("/")
async def root():
    return {"message": "Museum Chat API with RAG and Speech", "version": "3.1.0"}

@app.post("/session/create")
async def create_session(
    request: Request,
    session_id: str = Form(...),
    audience: str = Form(default="adults"),
):
    state = request.app.state.shared
    await state.session_service.create_session(session_id, audience)
    return {"session_id": session_id, "audience": audience}

@app.get("/health")
async def health(request: Request):
    """
    Health check endpoint.
    
    Returns the operational status of all subsystems (LLM, RAG, Speech).
    """
    state = request.app.state.shared
    
    # Get RAG details if available
    rag_info = {
        "enabled": state.vector_store is not None,
        "vector_store": state.vector_store is not None,
        "embedding_model": state.embedding_model is not None,
    }
    
    # Add collection details if RAG is enabled
    if state.vector_store is not None:
        try:
            collection = state.vector_store.get_collection("museum_knowledge")
            rag_info["collection"] = {
                "name": collection.name,
                "count": collection.count(),
            }
        except Exception as e:
            logger.warning(f"Could not get collection info: {e}")
            rag_info["collection"] = None
    
    # Speech service details
    speech_info: Dict[str, Any] = {
        "stt_enabled": state.speech_service is not None,
        "tts_enabled": state.speech_service is not None,
    }
    if state.speech_service is not None:
        speech_info["stt_language"] = state.speech_service.default_language
        speech_info["tts_voices"] = state.speech_service.DEFAULT_VOICES
    
    return {
        "status": "healthy",
        "version": "3.1.0",
        "endpoints": [
            "GET  /health",
            "POST /chat/stream",
            "POST /chat/voice",
            "POST /speech/transcribe",
            "POST /speech/synthesize",
            "GET  /demo",
        ],
        "llm": {
            "provider": "runpod",
            "endpoint": state.llm_api_url,
            "model": state.model_name,
            "ready": True,
        },
        "rag": rag_info,
        "speech": speech_info,
        "audience_profiles": ["children", "students", "adults", "experts"],
    }

@app.post("/chat/stream")
async def chat_stream(request_body: ChatRequest, request: Request):
    """
    Streaming chat endpoint (SSE).
    
    Returns Server-Sent Events with `data: {"content": "..."}` chunks.
    Final event: `data: [DONE]`
    
    This is the primary chat endpoint for real-time text streaming.
    """
    state = request.app.state.shared
    return StreamingResponse(
        generate_stream(request_body, state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


# ── Speech Endpoints (used by demo UI) ─────────────────────────────────────


class SynthesizeRequest(BaseModel):
    """Request body for text-to-speech synthesis."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Hallo! Willkommen im Museum.",
                "audience": "children",
                "voice": None,
                "rate": "+0%",
                "volume": "+0%",
            }
        }
    )
    
    text: str = Field(..., description="Text to synthesize to speech")
    audience: str = Field(default="adults", description="Audience profile for voice selection")
    voice: Optional[str] = Field(default=None, description="TTS voice name override")
    rate: str = Field(default="+0%", description="Speech rate adjustment (e.g. '+10%', '-20%')")
    volume: str = Field(default="+0%", description="Volume adjustment (e.g. '+10%', '-20%')")


@app.post("/speech/synthesize")
async def speech_synthesize(request_body: SynthesizeRequest, request: Request):
    """
    Text-to-Speech: Send text and get back audio (MP3).
    
    Returns JSON with base64-encoded MP3 audio.
    Voice is auto-selected based on audience profile.
    """
    state = request.app.state.shared
    
    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")
    
    if not request_body.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    logger.info(f"TTS request: audience={request_body.audience}, text_length={len(request_body.text)}")
    
    try:
        result = await state.speech_service.synthesize(
            text=request_body.text,
            voice=request_body.voice,
            audience=request_body.audience,
            rate=request_body.rate,
            volume=request_body.volume,
        )
        return result
        
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


@app.post("/speech/transcribe")
async def speech_transcribe(
    request: Request,
    audio: UploadFile = File(..., description="Audio file to transcribe (wav, mp3, ogg, webm)"),
    language: Optional[str] = Form(default=None, description="Language code (e.g. 'de', 'en'). None for auto-detect."),
):
    """
    Standalone Speech-to-Text endpoint.

    Accepts an audio file and returns the transcribed text plus metadata.
    Unity can call this independently, then pass the text to `/chat/stream`.

    Returns JSON:
    ```json
    {
      "text": "Was ist das für ein Roboter?",
      "language": "de",
      "language_probability": 0.98,
      "duration": 2.35,
      "segments": [{"start": 0.0, "end": 2.35, "text": "Was ist das für ein Roboter?"}]
    }
    ```
    """
    state = request.app.state.shared

    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    logger.info(f"STT request: filename={audio.filename}, size={len(audio_bytes)} bytes, language={language}")

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: state.speech_service.transcribe(audio_bytes, language=language),
        )
    except Exception as e:
        logger.error(f"STT transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    if not result.get("text", "").strip():
        raise HTTPException(status_code=400, detail="Could not recognize any speech in the audio")

    logger.info(f"STT result: lang={result.get('language')}, duration={result.get('duration')}s, text='{result['text'][:80]}'")
    return result


async def generate_full_response(chat_request: ChatRequest, app_state: AppState) -> str:
    """
    Generate a complete (non-streaming) LLM response.
    Collects all streamed chunks into a single string.
    Used by the voice pipeline where we need the full text before TTS.
    """
    full_text = ""
    async for chunk in generate_stream(chat_request, app_state):
        # Parse SSE chunks to extract content
        if chunk.startswith("data: "):
            try:
                data = json.loads(chunk[6:].strip())
                content = data.get("content", "")
                full_text += content
            except json.JSONDecodeError:
                continue
    return full_text


@app.post("/chat/voice")
async def chat_voice(
    request: Request,
    session_id: Optional[str] = Form(default=None),
    audio: UploadFile = File(..., description="Audio file with user's speech"),
    audience: str = Form(default="adults", description="Target audience profile"),
    rag: bool = Form(default=False, description="Enable RAG"),
    language: Optional[str] = Form(default=None, description="STT language code"),
    tts_voice: Optional[str] = Form(default=None, description="TTS voice override"),
    tts_rate: str = Form(default="+0%", description="TTS speech rate"),
    conversation_history: Optional[str] = Form(
        default=None,
        description='JSON array of previous messages (fallback when no session_id)',
    ),
):
    """
    Full Voice Pipeline: Audio In → Text Out + Audio Out.

    1. Transcribes the uploaded audio to text (STT)
    2. Sends the text to the chatbot (LLM + RAG) with conversation context
    3. Converts the response to speech (TTS)
    4. Returns both text and audio

    **Session mode** (recommended): pass `session_id` — backend loads history
    from DB, appends the new exchange, and persists it. Unity only needs to
    send the session_id, not the full conversation history.

    **Stateless mode** (legacy): omit `session_id` and optionally pass
    `conversation_history` as a JSON string. Nothing is persisted.

    For finer control, use the split endpoints instead:
    `POST /speech/transcribe` → `POST /chat/stream` → `POST /speech/synthesize`
    """
    state = request.app.state.shared

    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")

    # ── Step 1: Speech-to-Text ──
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    logger.info(f"Voice pipeline: STT starting (size={len(audio_bytes)} bytes)")

    try:
        stt_result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: state.speech_service.transcribe(audio_bytes, language=language),
        )
    except Exception as e:
        logger.error(f"Voice pipeline STT failed: {e}")
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {str(e)}")

    user_text = stt_result.get("text", "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Could not recognize any speech in the audio")

    logger.info(f"Voice pipeline: STT result = '{user_text}'")

    # ── Build messages for LLM ──
    # With session_id: generate_stream loads history from DB via ChatRequest.session_id
    # Without session_id: parse inline conversation_history (legacy / stateless)
    all_messages = [Message(role="user", content=user_text)]

    if not session_id and conversation_history:
        history_messages: List[Message] = []
        try:
            raw = json.loads(conversation_history)
            if isinstance(raw, list):
                for msg in raw:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role in ("user", "assistant") and content:
                        history_messages.append(Message(role=role, content=content))
                logger.info(f"Voice pipeline: loaded {len(history_messages)} inline history messages")
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"Voice pipeline: invalid conversation_history, ignoring: {e}")
        all_messages = history_messages + all_messages

    # ── Step 2: Chat with LLM ──
    # Pass session_id through so generate_stream handles DB history + persistence
    chat_request = ChatRequest(
        messages=all_messages,
        stream=True,
        audience=audience,
        rag=rag,
        session_id=session_id,
    )

    logger.info(f"Voice pipeline: LLM request (audience={audience}, rag={rag}, session={session_id}, msgs={len(all_messages)})")

    try:
        llm_response = await generate_full_response(chat_request, state)
    except Exception as e:
        logger.error(f"Voice pipeline LLM failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {str(e)}")

    if not llm_response.strip():
        raise HTTPException(status_code=500, detail="LLM returned empty response")

    logger.info(f"Voice pipeline: LLM response length = {len(llm_response)}")

    # ── Step 3: Text-to-Speech ──
    try:
        tts_result = await state.speech_service.synthesize(
            text=llm_response,
            voice=tts_voice,
            audience=audience,
            rate=tts_rate,
        )
    except Exception as e:
        logger.error(f"Voice pipeline TTS failed: {e}")
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {str(e)}")

    logger.info("Voice pipeline: Complete")

    return {
        "user_text": user_text,
        "user_language": stt_result.get("language", ""),
        "response_text": llm_response,
        "audio_base64": tts_result.get("audio_base64", ""),
        "audio_format": tts_result.get("audio_format", "mp3"),
        "tts_voice": tts_result.get("voice", ""),
    }


# ── Static files & Demo UI ─────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static", html=True), name="static")


@app.get("/demo")
async def demo():
    """Redirect to the demo UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8888")),
    )