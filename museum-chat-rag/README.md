# Museum Chat API with RAG System

A chat API with RAG (Retrieval-Augmented Generation) capabilities for museum visitors, using RunPod hosted Qwen model for LLM inference.

## Features

- **RAG-Enhanced Responses**: Retrieves relevant documents to provide accurate answers
- **Streaming chat responses**: Real-time response streaming
- **Audience adaptation**: Tailored responses for different visitor groups
- **Few-shot learning**: Dynamic few-shot examples based on audience profile
- **Tagged responses**: Structured responses with category and tag information

## Audience Profiles

- `children` (6-12 years): Simple, fun explanations with easy words and analogies
- `students` (13-18 years): Educational content with moderate technical terms
- `adults` (19+ years): Professional, concise explanations (default)
- `experts` (professionals): Technical precision with professional terminology

## System Workflow

```
User Query → Document Retrieval → Few-shot Examples → System Prompt → LLM → Tagged Response
```

## API Endpoints

**Base URL**: `http://localhost:8888`

All endpoints are open access currently, no authentication required.

### POST `/chat/stream`
Streaming chat endpoint with RAG capabilities.

**Parameters:**
- `messages` (required): List of chat messages
- `stream` (optional): Enable streaming responses (default: true)
- `audience` (optional): Target audience profile (default: "adults")
- `rag` (optional): Enable RAG functionality (default: true)

**Example Request:**
```json
{
  "messages": [
    {"role": "user", "content": "What robots are there in the museum?"}
  ],
  "stream": true,
  "audience": "children",
  "rag": true
}
```

**Example Response (streaming):**
```
data: {"content": "<tag>{\"category\": \"Roboter\", \"tag\": \"Sensoren\"}</tag> Der Roboter nutzt verschiedene Sensoren, um seine Umgebung zu erkennen..."}
```

### GET `/health`
Health check endpoint that returns the status of all system components.

**Example Response:**
```json
{
  "status": "healthy",
  "version": "2.2.0",
  "llm": {
    "provider": "runpod",
    "endpoint": "https://85x4uzv8e6h2up-8000.proxy.runpod.net",
    "model": "Qwen/Qwen3-4B-AWQ",
    "ready": true
  },
  "rag": {
    "enabled": true,
    "vector_store": true,
    "embedding_model": true
  }
}
```

## Setup and Installation

### Prerequisites
- Python 3.13+
- uv package manager

### Installation

1. **Install dependencies:**
```bash
uv sync
```

2. **Start the API server:**
```bash
LLM_API_URL=https://your-runpod-endpoint.proxy.runpod.net \
MODEL_NAME=Qwen/Qwen3-4B-AWQ \
uv run python app.py
```

The API will be available at `http://localhost:8888`

## Configuration

### Environment Variables
Set the following environment variables or create a `.env` file:
```
LLM_API_URL=https://your-runpod-endpoint.proxy.runpod.net
MODEL_NAME=Qwen/Qwen3-4B-AWQ
```

**Note**: No API key is required. The endpoint is open access.

### Few-shot Examples
The system uses different few-shot examples based on audience profile:
- `few_shot_children.json` - Examples for children (6-12 years)
- `few_shot_students.json` - Examples for students (13-18 years)
- `few_shot_prompt.json` - Examples for adults (19+ years)
- `few_shot_experts.json` - Examples for experts (professionals)

### RAG Configuration
- **Vector Database**: ChromaDB (persistent storage in `./chroma_db`)
- **Embedding Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Similarity Threshold**: 25.0 (ChromaDB distance)

## Response Format

All responses include structured tags in the format:
```
<tag>{"category": "CATEGORY", "tag": "TAG"}</tag>
```

Available categories and tags:
- **Synchrotron**: Modul, Kanal, Magnet
- **Roboter**: Sensoren, Display, Gesicht

## Development

### Project Structure
```
museum-chat-rag/
├── app.py                 # Main FastAPI application
├── load_documents.py      # Document loading script
├── few_shot_*.json       # Few-shot examples for different profiles
├── museum_documents/     # Knowledge base documents
├── chroma_db/           # ChromaDB vector database
├── pyproject.toml       # Python dependencies
└── README.md           # This file
```

### Testing

**Basic test:**
```bash
curl -X POST "http://localhost:8888/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Was ist ein Roboter?"}],
    "stream": true,
    "audience": "adults",
    "rag": false
  }'
```

**With RAG enabled:**
```bash
curl -X POST "http://localhost:8888/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Welche Roboter gibt es im Museum?"}],
    "stream": true,
    "audience": "children",
    "rag": true
  }'
```

## Docker Support

Docker configuration for containerized deployment:

```bash
# Build and run with Docker Compose
docker-compose up --build
```

