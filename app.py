from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import httpx
import json
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chat API",
    description="""
    A streaming chat API compatible with OpenAI's format. This API provides streaming responses from an LLM API.
    
    ## Features
    - Streaming chat responses
    - OpenAI-compatible message format
    - Support for system messages
    - Configurable model selection
    
    ## Example Request
    ```json
    {
      "messages": [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is the capital of France?"}
      ],
      "model": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
      "stream": true
    }
    ```
    """,
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Message(BaseModel):
    role: str = Field(
        ...,
        description="The role of the message sender (system, user, or assistant)",
        example="user"
    )
    content: str = Field(
        ...,
        description="The content of the message",
        example="What is the capital of France?"
    )

    class Config:
        schema_extra = {
            "example": {
                "role": "user",
                "content": "What is the capital of France?"
            }
        }

class ChatRequest(BaseModel):
    messages: List[Message] = Field(
        ...,
        description="List of messages in the conversation",
        example=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant."
            },
            {
                "role": "user",
                "content": "What is the capital of France?"
            }
        ]
    )
    model: str = Field(
        default=os.getenv("MODEL_NAME", "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ"),
        description="The model to use for generating the response",
        example="stelterlab/Mistral-Small-24B-Instruct-2501-AWQ"
    )
    stream: bool = Field(
        default=True,
        description="Whether to stream the response",
        example=True
    )

    class Config:
        schema_extra = {
            "example": {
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
                "stream": True
            }
        }

async def generate_stream(request: ChatRequest):
    # Get API configuration from environment variables
    api_url = os.getenv("LLM_API_URL", "http://localhost:8000/v1/chat/completions")
    api_key = os.getenv("LLM_API_KEY", "")
    
    # Log the configuration
    logger.info(f"Using API URL: {api_url}")
    logger.info(f"Using model: {request.model}")
    
    # Prepare the request payload
    payload = {
        "model": request.model,
        "messages": [msg.dict() for msg in request.messages],
        "stream": request.stream
    }
    
    # Log the payload
    logger.info(f"Request payload: {json.dumps(payload, indent=2)}")
    
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream"
    }
    
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    try:
        async with httpx.AsyncClient() as client:
            async with client.stream("POST", api_url, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    error_detail = f"LLM API request failed with status {response.status_code}"
                    try:
                        error_body = await response.text()
                        error_detail += f": {error_body}"
                    except:
                        pass
                    logger.error(error_detail)
                    raise HTTPException(status_code=response.status_code, detail=error_detail)
                
                async for line in response.aiter_lines():
                    if line:
                        yield f"{line}\n"
    except Exception as e:
        error_message = f"data: {json.dumps({'error': str(e)})}\n\n"
        logger.error(f"Error in generate_stream: {str(e)}")
        yield error_message

@app.post("/chat/stream", 
    response_class=StreamingResponse,
    summary="Stream chat completions",
    description="""
    Stream chat completions from the LLM API. The response will be streamed using Server-Sent Events (SSE).
    
    The response format follows the OpenAI streaming format:
    ```
    data: {"choices": [{"delta": {"content": "chunk of text"}}]}
    ```
    """,
    response_description="Streaming response in SSE format"
)
async def chat_stream(request: ChatRequest):
    """
    Stream chat responses from the LLM API.
    
    Args:
        request (ChatRequest): The chat request containing messages and configuration
        
    Returns:
        StreamingResponse: A streaming response in SSE format
    """
    return StreamingResponse(
        generate_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 