#!/usr/bin/env python3
"""
Museum Chat API with RAG System using Ollama
"""

from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import json
import os
import logging
from fastapi.security.api_key import APIKeyHeader, APIKey
from dotenv import load_dotenv
import httpx
import asyncio

# Load environment variables from .env file
load_dotenv()

# RAG imports
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Museum Chat API with RAG (Ollama)",
    description="""
    A streaming chat API with RAG (Retrieval-Augmented Generation) capabilities for museum visitors. 
    Uses Ollama with qwen:4b model for local LLM inference.
    
    ## Features
    - **RAG-Enhanced Responses**: Retrieves relevant documents to provide accurate answers
    - **Streaming chat responses**: Real-time response streaming
    - **Audience-aware adaptation**: Tailored responses for different visitor groups
    - **Local LLM**: Uses Ollama with qwen:4b model running locally
    
    ## Audience Profiles
    - `children` (6-12 years): Simple, fun explanations with easy words and analogies
    - `students` (13-18 years): Educational content with moderate technical terms
    - `adults` (19+ years): Professional, concise explanations (default)
    - `experts` (professionals): Technical precision with professional terminology
    
    ## Parameters
    - `messages` (required): List of chat messages (user and assistant roles only)
    - `stream` (optional): Set to `true` for streaming responses (recommended)
    - `audience_profile` (optional): Target audience profile for response adaptation
    - `use_rag` (optional): Enable RAG functionality (default: true)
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

# Initialize RAG components
vector_store = None
embedding_model = None
cross_encoder = None

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen:4b"

def initialize_rag_system():
    """Initialize RAG system components"""
    global vector_store, embedding_model, cross_encoder
    
    try:
        # Initialize vector store
        vector_store = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize embedding model
        embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        
        # Initialize cross-encoder for reranking
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        logger.info("RAG system initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        # Continue without RAG if initialization fails
        vector_store = None
        embedding_model = None
        cross_encoder = None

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
        return []  # Return empty list if file not found

# Load default few-shot messages at startup
DEFAULT_FEW_SHOT_MESSAGES = load_few_shot_messages("adults")

def search_documents(query: str, audience_profile: str = "adults", n_results: int = 3) -> List[Dict]:
    """Search for relevant documents using RAG"""
    if not vector_store or not embedding_model:
        return []
    
    try:
        # Get or create collection
        collection = vector_store.get_or_create_collection(
            name="museum_knowledge",
            metadata={"description": "Museum knowledge base for RAG system"}
        )
        
        # Generate query embedding
        query_embedding = embedding_model.encode([query])
        
        # Search for similar documents
        # For now, search all documents regardless of audience_profile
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
                    "distance": distance,
                    "source": metadata.get("source_uri", ""),
                    "exhibit_id": metadata.get("exhibit_id", ""),
                    "hall_id": metadata.get("hall_id", "")
                })
        
        return formatted_results
        
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        return []

API_KEY = os.getenv("API_KEY")
API_KEY_NAME = "Authorization"

api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def get_api_key(api_key_header: str = Security(api_key_header)):
    if API_KEY is None:
        raise HTTPException(status_code=500, detail="API key not set.")
    if api_key_header == API_KEY:
        return api_key_header
    else:
        raise HTTPException(status_code=403, detail="Could not validate credentials")

class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender (user or assistant)")
    content: str = Field(..., description="Content of the message")

class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="List of chat messages")
    stream: bool = Field(default=True, description="Enable streaming responses")
    audience_profile: str = Field(default="adults", description="Target audience profile")
    use_rag: bool = Field(default=True, description="Enable RAG functionality")
    
    class Config:
        json_schema_extra = {
            "example": {
                "messages": [
                    {"role": "user", "content": "How does the robot work?"}
                ],
                "stream": True,
                "audience_profile": "adults"
            }
        }

async def generate_stream(request: ChatRequest):
    # Use Ollama instead of external API
    logger.info("Using Ollama with qwen:4b model")
    logger.info(f"Using audience profile: {request.audience_profile}")
    
    # Load few-shot examples for the audience profile
    few_shot_messages = load_few_shot_messages(request.audience_profile)
    logger.info(f"Loaded {len(few_shot_messages) if few_shot_messages else 0} few-shot messages for {request.audience_profile} profile")
    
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
            "children": "You are a friendly museum assistant who explains scientific concepts to children aged 6-12 in simple and fun language. Always add correct tags to your responses using format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "students": "You are an educational museum assistant who provides moderate technical explanations to students aged 13-18. Always add correct tags to your responses using format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "adults": "You are a professional museum assistant who provides accurate and concise explanations to adult visitors. Always add correct tags to your responses using format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "experts": "You are a technical expert museum assistant who provides precise technical details to professionals. Always add correct tags to your responses using format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>"
        }
        system_content = basic_system_messages.get(request.audience_profile, basic_system_messages["adults"])
    
    # Add few-shot examples to system prompt
    if few_shot_messages:
        system_content += "\n\nHere are some examples of how to respond:\n"
        for msg in few_shot_messages:
            if msg.get("role") == "user":
                system_content += f"\nUser: {msg.get('content', '')}"
            elif msg.get("role") == "assistant":
                system_content += f"\nAssistant: {msg.get('content', '')}"
        
        logger.info(f"Added {len(few_shot_messages)} few-shot examples to system prompt for {request.audience_profile} profile")
    
    system_message = {
        "role": "system",
        "content": system_content
    }
    
    # Add RAG context if enabled
    rag_context = ""
    if request.use_rag:
        # Get the last user message for RAG search
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if user_messages:
            last_user_message = user_messages[-1].content
            logger.info(f"Searching for RAG context: {last_user_message}")
            
            # Search for relevant documents
            retrieved_docs = search_documents(
                query=last_user_message,
                audience_profile=request.audience_profile,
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
    
    # Convert messages to Ollama format
    ollama_messages = []
    for msg in full_messages:
        ollama_messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })
    
    # Prepare Ollama request
    ollama_payload = {
        "model": OLLAMA_MODEL,
        "messages": ollama_messages,
        "stream": request.stream,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 512
        }
    }
    
    logger.info(f"Making request to Ollama with {len(ollama_messages)} messages")
    logger.info(f"Ollama payload: {json.dumps(ollama_payload, indent=2, ensure_ascii=False)}")
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", 
                f"{OLLAMA_BASE_URL}/api/chat", 
                json=ollama_payload
            ) as response:
                logger.info(f"Ollama response status: {response.status_code}")
                
                if response.status_code != 200:
                    error_detail = f"Ollama API request failed with status {response.status_code}"
                    try:
                        error_body = await response.text()
                        error_detail += f": {error_body}"
                        logger.error(f"Error response body: {error_body}")
                    except Exception as read_error:
                        logger.error(f"Failed to read error response body: {str(read_error)}")
                    
                    error_message = f"data: {json.dumps({'error': error_detail, 'error_type': 'ollama_error'})}\n\n"
                    yield error_message
                    return
                
                logger.info("Streaming Ollama response...")
                full_response = ""
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if "message" in data and "content" in data["message"]:
                                content = data["message"]["content"]
                                if content:
                                    full_response += content
                            
                            # Check if this is the final message
                            if data.get("done", False):
                                # Send the complete response
                                if full_response:
                                    sse_data = json.dumps({"content": full_response})
                                    yield f"data: {sse_data}\n\n"
                                break
                                
                        except json.JSONDecodeError:
                            continue
                
                logger.info("Ollama response completed successfully")
        
    except httpx.TimeoutException as e:
        error_msg = f"Ollama request timeout: {str(e)}"
        logger.error(f"Ollama timeout: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'ollama_timeout'})}\n\n"
        yield error_message
    except httpx.ConnectError as e:
        error_msg = f"Ollama connection error: {str(e)}"
        logger.error(f"Ollama connection error: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'ollama_connection'})}\n\n"
        yield error_message
    except Exception as e:
        error_msg = f"Ollama generation failed: {str(e)}"
        logger.error(f"Ollama error: {error_msg}")
        error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'ollama_error'})}\n\n"
        yield error_message

@app.get("/")
async def root():
    return {"message": "Museum Chat API with RAG (Ollama)", "version": "2.2.0"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "rag_system": "enabled" if vector_store is not None else "disabled",
        "ollama": "enabled",
        "model": OLLAMA_MODEL,
        "version": "2.2.0"
    }

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, api_key: APIKey = Depends(get_api_key)):
    return StreamingResponse(
        generate_stream(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )

@app.get("/rag/status")
async def rag_status(api_key: APIKey = Depends(get_api_key)):
    return {
        "rag_enabled": vector_store is not None,
        "embedding_model_ready": embedding_model is not None,
        "cross_encoder_ready": cross_encoder is not None,
        "vector_store_ready": vector_store is not None,
        "ollama_ready": True,
        "ollama_model": OLLAMA_MODEL
    }

@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    logger.info("Starting Museum Chat API with RAG (Ollama)...")
    initialize_rag_system()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8888)