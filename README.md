# Chat API with Streaming Support

This is a FastAPI-based chat API that provides streaming responses from an OpenAI-compatible LLM API.

## Features

- OpenAPI documentation
- Streaming chat responses
- Docker support
- Environment variable configuration
- CORS enabled
- OpenAI-compatible message format
- API key authentication

## Setup

1. Clone the repository
2. Create a `.env` file with the following variables:
   ```
   LLM_API_URL=your_llm_api_url
   LLM_API_KEY=your_api_key
   MODEL_NAME=your_full_llm_name
   API_KEY=your_secret_key_here
   ```

## Running with Docker

Build and run the container:

```bash
docker build -t chat-api .
docker run -p 8000:8000 --env-file .env chat-api
```

## API Key Authentication

All requests require an API key. Set your API key in the `.env` file as `API_KEY`.

- **Swagger UI:** Click the "Authorize" button and enter your API key in the `Authorization` field.
- **curl:** Add the header `-H "Authorization: your_secret_key_here"` to your requests.

Example:

```bash
curl -N -X POST "http://localhost:8000/chat/stream" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -H "Authorization: your_secret_key_here" \
  -d '{
    "messages": [
      {"role": "user", "content": "Wie erkennt der Roboter was um sich herum ist/ wo er lang muss?"}
    ],
    "stream": true
  }'
```

## API Usage

The API will be available at `http://localhost:8000`

### Streaming Chat Endpoint

The endpoint accepts a list of messages in OpenAI-compatible format (user and assistant roles only):

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Wie erkennt der Roboter was um sich herum ist/ wo er lang muss?"
    }
  ],
  "stream": true
}
```

- `messages`: Array of message objects with `role` and `content` (user and assistant only)
- `stream`: Whether to stream the response (defaults to true)

## API Documentation

Once the server is running, you can access the OpenAPI documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc` 