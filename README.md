# Chat API with Streaming Support

This is a FastAPI-based chat API that provides streaming responses from an OpenAI-compatible LLM API.

## Features

- OpenAPI documentation
- Streaming chat responses
- Docker support
- Environment variable configuration
- CORS enabled
- OpenAI-compatible message format

## Setup

1. Clone the repository
2. Create a `.env` file with the following variables:
   ```
   LLM_API_URL=your_llm_api_url
   LLM_API_KEY=your_api_key
   MODEL_NAME=your_full_llm_name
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

The endpoint accepts a list of messages in OpenAI-compatible format:

```bash
curl -N -X POST "http://localhost:8000/chat/stream" \
     -H "Content-Type: application/json" \
     -H "Accept: text/event-stream" \
     -d '{
       "messages": [
         {"role": "system", "content": "You are a helpful AI assistant."},
         {"role": "user", "content": "What is the capital of France?"}
       ],
       "model": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
       "stream": true
     }'
```

### Request Format

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful AI assistant."
    },
    {
      "role": "user",
      "content": "What is the capital of France?"
    }
  ],
  "model": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
  "stream": true
}
```

- `messages`: Array of message objects with `role` and `content`
- `model`: The model to use (defaults to "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ")
- `stream`: Whether to stream the response (defaults to true)

## API Documentation

Once the server is running, you can access the OpenAPI documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc` 