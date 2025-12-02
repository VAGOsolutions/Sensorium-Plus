#!/usr/bin/env python3
"""
Museum Chat API with RAG
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Any, Optional
import json
import os
import logging
from dotenv import load_dotenv
import httpx
import asyncio
from contextlib import asynccontextmanager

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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    logger.info("Starting Museum Chat API with RAG...")
    
    # Load configuration from environment
    llm_api_url = os.getenv("LLM_API_URL", "https://85x4uzv8e6h2up-8000.proxy.runpod.net")
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-4B-AWQ")
    logger.info(f"LLM API URL: {llm_api_url}")
    logger.info(f"Model Name: {model_name}")
    
    # Initialize RAG system
    vector_store, embedding_model = initialize_rag_system()
    
    # Preload few-shot messages
    few_shot_cache = preload_few_shot_messages()
    
    # Store in app.state for sharing across requests
    app.state.shared = AppState(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_api_url=llm_api_url,
        model_name=model_name,
        few_shot_cache=few_shot_cache
    )
    
    logger.info("App state initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Museum Chat API...")

app = FastAPI(
    lifespan=lifespan,
    title="Museum Chat API",
    description="""
    A streaming chat API with RAG capabilities for museum visitors. 
    
    ## Parameters
    - `messages` (required): List of chat messages (user and assistant roles only)
    - `stream` (optional): Set to `true` for streaming responses
    - `audience` (optional): Target audience profile for response adaptation (default: 'adults')
    - `rag` (optional): Enable RAG functionality (default: false)
    """,
    version="2.2.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic model for shared state
class AppState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    vector_store: Any = None
    embedding_model: Any = None
    llm_api_url: str
    model_name: str
    few_shot_cache: Dict[str, List[Dict]] = {}

def initialize_rag_system() -> tuple:
    """Initialize RAG system components and return them"""
    try:
        # Initialize vector store
        vector_store = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize embedding model (RunPod endpoint)
        embedding_endpoint = os.getenv("EMBEDDING_API_URL", "<embedding-endpoint>")
        embedding_model = RunPodEmbeddingClient(endpoint_url=embedding_endpoint)
        
        logger.info(f"RAG system initialized with RunPod embedding endpoint: {embedding_endpoint}")
        return vector_store, embedding_model
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        return None, None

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

def search_documents(query: str, vector_store: Any, embedding_model: Any, audience_profile: str = "adults", n_results: int = 3) -> List[Dict]:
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
            if distance < 25.0:  # Higher threshold for ChromaDB distance (lower similarity)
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

async def generate_stream(request: ChatRequest, app_state: AppState):
    # Initialize tracking for structured logging
    session_id = str(uuid.uuid4())
    start_time = time.time()
    interaction_logger = get_interaction_logger()
    
    # Use RunPod model endpoint
    logger.info(f"[{session_id}] Using RunPod model endpoint")
    logger.info(f"Using audience profile: {request.audience}")
    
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
            "children": "You are a friendly museum assistant who explains scientific concepts to children aged 6-12 in simple and fun language. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "students": "You are an educational museum assistant who provides moderate technical explanations to students aged 13-18. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "adults": "You are a professional museum assistant who provides accurate and concise explanations to adult visitors. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "experts": "You are a technical expert museum assistant who provides precise technical details to professionals. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>"
        }
        system_content = basic_system_messages.get(request.audience, basic_system_messages["adults"])
    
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
                    n_results=3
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
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512
    }
    
    logger.info(f"Making request to RunPod with {len(api_messages)} messages")
    logger.info(f"RunPod payload: {json.dumps(api_payload, indent=2, ensure_ascii=False)}")
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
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
                                logger.info(f"[{session_id}] Logged interaction: {response_time_ms:.2f}ms")
                                break
                            
                            data = json.loads(line)
                            
                            # Handle OpenAI-compatible streaming format
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    full_response += content
                                    # Stream each chunk immediately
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
    return {"message": "Museum Chat API with RAG", "version": "2.2.0"}

@app.get("/health")
async def health(request: Request):
    """health check endpoint"""
    state = request.app.state.shared
    
    # Get RAG details if available
    rag_info = {
        "enabled": state.vector_store is not None,
        "vector_store": state.vector_store is not None,
        "embedding_model": state.embedding_model is not None
    }
    
    # Add collection details if RAG is enabled
    if state.vector_store is not None:
        try:
            collection = state.vector_store.get_collection("museum_knowledge")
            rag_info["collection"] = {
                "name": collection.name,
                "count": collection.count()
            }
        except Exception as e:
            logger.warning(f"Could not get collection info: {e}")
            rag_info["collection"] = None
    
    return {
        "status": "healthy",
        "version": "2.2.0",
        "llm": {
            "provider": "runpod",
            "endpoint": state.llm_api_url,
            "model": state.model_name,
            "ready": True
        },
        "rag": rag_info
    }

@app.post("/chat/stream")
async def chat_stream(request_body: ChatRequest, request: Request):
    state = request.app.state.shared
    return StreamingResponse(
        generate_stream(request_body, state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8888)