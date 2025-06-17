# Chat API with Streaming Support

This is a FastAPI-based chat API that provides streaming responses from an OpenAI-compatible LLM API.

## Features

- OpenAPI documentation
- Streaming chat responses
- Docker support
- Environment variable configuration
- CORS enabled

## Setup

1. Clone the repository
2. Create a `.env` file with the following variables:
   ```
   LLM_API_URL=your_llm_api_url
   LLM_API_KEY=your_api_key
   ```

## Running with Docker

Build and run the container:

```bash
docker build -t chat-api .
docker run -p 8000:8000 --env-file .env chat-api
```

## API Usage

The API will be available at `http://localhost:8000`

### Streaming Chat Endpoint

```bash
curl -X POST "http://localhost:8000/chat/stream" \
     -H "Content-Type: application/json" \
     -d '{"message": "Hello, how are you?"}'
```

The response will be streamed in Server-Sent Events (SSE) format.

## API Documentation

Once the server is running, you can access the OpenAPI documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc` 