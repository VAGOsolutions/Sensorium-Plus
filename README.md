# Museum Chat API with RAG System

A chat API with RAG (Retrieval-Augmented Generation) capabilities for museum visitors, using RunPod hosted Qwen model for LLM inference.

RAG component is not functional yet.

## Features

- **RAG-Enhanced Responses**: Retrieves relevant documents to provide accurate answers (tbd)
- **Streaming chat responses**: Real-time response streaming
- **Audience adaptation**: Tailored responses for different visitor groups

  - `children` (6-12 years): Simple, fun explanations with easy words and analogies
  - `students` (13-18 years): Educational content with moderate technical terms
  - `adults` (19+ years): Professional, concise explanations (default)
  - `experts` (professionals): Technical precision with professional terminology
- **Few-shot learning**: Dynamic few-shot examples based on audience profile
- **Tagged responses**: Structured responses with category and tag information, available categories and tags:

  - **Synchrotron**: Modul, Kanal, Magnet
  - **Roboter**: Sensoren, Display, Gesicht

## System Workflow

```

User Query → Document Retrieval (when RAG is enabled) → Few-shot Examples → System Prompt → LLM → Tagged Response

```

## Setup

### Prerequisites

- Python 3.13+
- Python 3.11+
- uv package manager

### Installation

1. **Install dependencies:**

```bash

uv sync

```

2. **Start the API server:**

```bash

uv run python app.py

```

The API will be available at `http://localhost:8888`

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

### Few-shot Examples

The system uses different few-shot examples based on audience profile:

- `few_shot_children.json` - Examples for children (6-12 years)
- `few_shot_students.json` - Examples for students (13-18 years)
- `few_shot_prompt.json` - Examples for adults (19+ years)
- `few_shot_experts.json` - Examples for experts (professionals)

### Testing Examples

**Basic streaming test:**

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

**Collect complete response (non-streaming output):**

```bash

response=$(curl -s -X POST "http://localhost:8888/chat/stream" \

  -H "Content-Type: application/json" \

  -d '{

    "messages": [{"role": "user", "content": "Was ist ein Roboter?"}],

    "stream": true,

    "audience": "children",

    "rag": false

  }' | grep '^data: ' | sed 's/^data: //' | jq -r '.content // empty' | tr -d '\n')



echo "Complete response:"

echo "=================="

echo "$response"

```
