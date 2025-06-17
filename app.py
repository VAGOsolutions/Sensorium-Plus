from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import httpx
import json
import os

app = FastAPI(
    title="Chat API",
    description="A streaming chat API compatible with OpenAI",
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
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    model: str = "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ"
    stream: bool = True

async def generate_stream(request: ChatRequest):
    # Get API configuration from environment variables
    api_url = os.getenv("LLM_API_URL", "http://localhost:8000/v1/chat/completions")
    api_key = os.getenv("LLM_API_KEY", "")
    
    # Prepare the request payload
    payload = {
        "model": request.model,
        "messages": [msg.dict() for msg in request.messages],
        "stream": request.stream
    }
    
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
                    raise HTTPException(status_code=response.status_code, detail="LLM API request failed")
                
                async for line in response.aiter_lines():
                    if line:
                        yield f"{line}\n"
    except Exception as e:
        error_message = f"data: {json.dumps({'error': str(e)})}\n\n"
        yield error_message

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream chat responses from the LLM API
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