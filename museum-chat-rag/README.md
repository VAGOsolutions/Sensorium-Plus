# Museum Chat API with RAG System

A chat API with RAG (Retrieval-Augmented Generation) capabilities for museum visitors, using Ollama with qwen:4b model for local LLM inference.

## Features

- **RAG-Enhanced Responses**: Retrieves relevant documents to provide accurate answers
- **Streaming chat responses**: Real-time response streaming (tbd)
- **Audience adaptation**: Tailored responses for different visitor groups
- **Local LLM**: Uses Ollama with qwen:4b model running locally
- **Few-shot learning**: Dynamic few-shot examples based on audience profile
- **Tagged responses**: Structured responses with category and tag information (buggy)

## Audience Profiles

- `children` (6-12 years): Simple, fun explanations with easy words and analogies
- `students` (13-18 years): Educational content with moderate technical terms
- `adults` (19+ years): Professional, concise explanations (default)
- `experts` (professionals): Technical precision with professional terminology

## System Architecture

```
User Query → Document Retrieval → Few-shot Examples → System Prompt → LLM → Tagged Response
```

## API Endpoints

### POST `/chat/stream`
Streaming chat endpoint with RAG capabilities.

**Parameters:**
- `messages` (required): List of chat messages
- `stream` (optional): Enable streaming responses (default: true)
- `audience_profile` (optional): Target audience profile (default: "adults")
- `use_rag` (optional): Enable RAG functionality (default: true)

**Example Request:**
```json
{
  "messages": [
    {"role": "user", "content": "What robots are there in the museum?"}
  ],
  "stream": true,
  "audience_profile": "children",
  "use_rag": true
}
```

**Example Response:**
```
data: {"content": "<tag>{\"category\": \"Roboter\", \"tag\": \"Sensoren\"}</tag> There are several amazing robots in our museum! Some robots can walk and talk, while others are designed to do specific tasks like cleaning or helping visitors find their way around."}
```

### GET `/health`
Health check endpoint.

### GET `/rag/status`
RAG system status endpoint.

## Setup and Installation

### Prerequisites
- Python 3.11+
- Ollama with qwen:4b model
- uv package manager

### Installation

1. **Install dependencies:**
```bash
uv sync
```

2. **Start Ollama with qwen:4b:**
```bash
ollama run qwen:4b
```

3. **Load documents into ChromaDB:**
```bash
uv run python load_documents.py
```

4. **Start the API server:**
```bash
uv run python app.py
```

The API will be available at `http://localhost:8888`

## Configuration

### Environment Variables
Create a `.env` file with:
```
API_KEY=your_api_key_here
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen:4b
```

### Few-shot Examples
The system uses different few-shot examples based on audience profile:
- `few_shot_children.json` - Examples for children (6-12 years)
- `few_shot_students.json` - Examples for students (13-18 years)
- `few_shot_prompt.json` - Examples for adults (19+ years)
- `few_shot_experts.json` - Examples for experts (professionals)

### RAG Configuration
- **Vector Database**: ChromaDB (persistent storage in `./chroma_db`)
- **Embedding Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Cross-encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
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
```bash
# Test with curl
curl -X POST "http://localhost:8888/chat/stream" \
  -H "Content-Type: application/json" \
  -H "Authorization: your_api_key" \
  -d '{
    "messages": [{"role": "user", "content": "What robots are there in the museum?"}],
    "stream": true,
    "audience_profile": "children",
    "use_rag": true
  }'
```

## Docker Support

The system includes Docker configuration for containerized deployment:

```bash
# Build and run with Docker Compose
docker-compose up --build
```

