from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import httpx
import json
import os
import logging
from fastapi.security.api_key import APIKeyHeader, APIKey

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chat API",
    description="""
    A streaming chat API compatible with OpenAI's format with audience-aware response adaptation. This API provides streaming responses from an LLM API, tailored to different audience profiles.
    
    ## Features
    - Streaming chat responses
    - OpenAI-compatible message format (user and assistant messages only)
    - **Audience-aware responses** - adapt language and complexity based on target audience
    - Support for few-shot learning and context (system messages are managed by the backend)
    
    ## Audience Profiles
    - `children` (6-12 years): Simple, fun explanations with easy words and analogies
    - `students` (13-18 years): Educational content with moderate technical terms
    - `adults` (19+ years): Professional, concise explanations (default)
    - `experts` (professionals): Technical precision with professional terminology
    
    ## Important
    - **Do not include system messages in your request.** System prompts and context are automatically managed by the backend.
    - **Tags:** The model will add tags (e.g., [{\"category\": \"Roboter\", \"tag\": \"Sensoren\"}]) to the end of its answer if appropriate, based on the question and context.
    
    ## Parameters
    - `messages` (required): List of chat messages (user and assistant roles only). This is your conversation history. Do not include system messages.
    - `stream` (optional): Set to `true` to receive the response as a stream (recommended for best user experience). If `false`, the response will be sent as a single message after completion.
    - `audience_profile` (optional): Target audience profile for response adaptation. Defaults to 'adults'.
    
    ## Example Request
    ```json
    {
      "messages": [
        {"role": "user", "content": "Wie erkennt der Roboter was um sich herum ist/ wo er lang muss?"}
      ],
      "stream": true,
      "audience_profile": "children"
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

# Load few-shot prompts for different audience profiles
def load_few_shot_messages(profile: str = "adults") -> List[Dict]:
    """Load few-shot messages based on audience profile"""
    profile_files = {
        "children": "few_shot_children.json",
        "students": "few_shot_students.json",
        "adults": "few_shot_prompt.json",    # Default file
        "experts": "few_shot_experts.json"
    }
    
    # Get the appropriate file path
    filename = profile_files.get(profile, "few_shot_prompt.json")
    filepath = os.getenv("FEW_SHOT_PATH", filename)
    
    # If specific profile file doesn't exist, fall back to default
    if not os.path.exists(filepath) and filepath != "few_shot_prompt.json":
        filepath = "few_shot_prompt.json"
    
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"Few-shot file not found: {filepath}")
        return []  # Return empty list if file not found

# Load default few-shot messages at startup (for backwards compatibility)
DEFAULT_FEW_SHOT_MESSAGES = load_few_shot_messages("adults")

API_KEY = os.getenv("API_KEY")
API_KEY_NAME = "Authorization"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def get_api_key(api_key_header: str = Security(api_key_header)):
    if API_KEY is None:
        raise HTTPException(status_code=500, detail="API key not set in server.")
    if api_key_header == API_KEY:
        return api_key_header
    raise HTTPException(status_code=401, detail="Invalid or missing API Key")

class Message(BaseModel):
    role: str = Field(
        ...,
        description="The role of the message sender (user or assistant)",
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
        description="List of messages in the conversation (user and assistant roles only; do not include system messages). This is your conversation history.",
        example=[
            {
                "role": "user",
                "content": "Wie erkennt der Roboter was um sich herum ist/ wo er lang muss?"
            }
        ]
    )
    stream: bool = Field(
        default=True,
        description="Set to true to receive the response as a stream (recommended for best user experience). If false, the response will be sent as a single message after completion.",
        example=True
    )
    audience_profile: str = Field(
        default="adults",
        description="Target audience profile for response adaptation. Options: 'children' (6-12 years), 'students' (13-18 years), 'adults' (19+ years), 'experts' (professionals). Defaults to 'adults'.",
        example="adults"
    )
    class Config:
        schema_extra = {
            "example": {
                "messages": [
                    {
                        "role": "user",
                        "content": "Wie erkennt der Roboter was um sich herum ist/ wo er lang muss?"
                    }
                ],
                "stream": True,
                "audience_profile": "adults"
            }
        }

async def generate_stream(request: ChatRequest):
    # Get API configuration from environment variables
    api_url = os.getenv("LLM_API_URL", "http://localhost:8000/v1/chat/completions")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("MODEL_NAME", "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ")
    
    # Log the configuration
    logger.info(f"Using API URL: {api_url}")
    logger.info(f"Using model: {model}")
    logger.info(f"Using audience profile: {request.audience_profile}")
    
    # Load appropriate few-shot messages based on audience profile
    few_shot_messages = load_few_shot_messages(request.audience_profile)
    
    # Prepend few-shot messages
    full_messages = few_shot_messages + [msg.dict() for msg in request.messages]
    
    # Prepare the request payload
    payload = {
        "model": model,
        "messages": full_messages,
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
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            logger.info(f"Attempt {attempt + 1}/{max_retries} - Attempting to create httpx.AsyncClient...")
            async with httpx.AsyncClient(timeout=30.0) as client:
                logger.info(f"Making POST request to {api_url}")
                async with client.stream("POST", api_url, json=payload, headers=headers) as response:
                    logger.info(f"Received response with status: {response.status_code}")
                    
                    if response.status_code != 200:
                        error_detail = f"LLM API request failed with status {response.status_code}"
                        try:
                            error_body = await response.text()
                            error_detail += f": {error_body}"
                            logger.error(f"Error response body: {error_body}")
                        except Exception as read_error:
                            logger.error(f"Failed to read error response body: {str(read_error)}")
                            pass
                        logger.error(error_detail)
                        
                        # Retry on 5xx server errors, but not on 4xx client errors
                        if response.status_code >= 500 and attempt < max_retries - 1:
                            logger.info(f"Server error {response.status_code} - will retry in attempt {attempt + 2}")
                            continue
                        else:
                            raise HTTPException(status_code=response.status_code, detail=error_detail)
                    
                    logger.info("Starting to stream response lines...")
                    line_count = 0
                    async for line in response.aiter_lines():
                        line_count += 1
                        if line_count % 10 == 0:  # Log every 10th line to avoid spam
                            logger.debug(f"Streamed {line_count} lines so far...")
                        
                        if line:
                            yield f"{line}\n"
                            
                    logger.info(f"Successfully streamed {line_count} lines")
                    return  # Success - exit the retry loop
                    
        except httpx.TimeoutException as e:
            error_msg = f"Request timeout after 30 seconds: {str(e)}"
            logger.error(f"Timeout error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            
            if attempt < max_retries - 1:
                logger.info(f"Retrying due to timeout - attempt {attempt + 2}/{max_retries}")
                continue
            else:
                error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'timeout', 'attempts': max_retries})}\n\n"
                yield error_message
                return
                
        except httpx.ConnectError as e:
            error_msg = f"Connection error to LLM API: {str(e)}"
            logger.error(f"Connection error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            
            if attempt < max_retries - 1:
                logger.info(f"Retrying due to connection error - attempt {attempt + 2}/{max_retries}")
                continue
            else:
                error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'connection', 'attempts': max_retries})}\n\n"
                yield error_message
                return
                
        except httpx.ReadTimeout as e:
            error_msg = f"Read timeout while streaming response: {str(e)}"
            logger.error(f"Read timeout error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            
            if attempt < max_retries - 1:
                logger.info(f"Retrying due to read timeout - attempt {attempt + 2}/{max_retries}")
                continue
            else:
                error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'read_timeout', 'attempts': max_retries})}\n\n"
                yield error_message
                return
                
        except httpx.HTTPStatusError as e:
            error_msg = f"HTTP error {e.response.status_code}: {str(e)}"
            logger.error(f"HTTP status error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            
            # Retry on 5xx server errors, but not on 4xx client errors
            if e.response.status_code >= 500 and attempt < max_retries - 1:
                logger.info(f"Retrying due to server error {e.response.status_code} - attempt {attempt + 2}/{max_retries}")
                continue
            else:
                error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'http_status', 'attempts': attempt + 1})}\n\n"
                yield error_message
                return
                
        except json.JSONDecodeError as e:
            # Don't retry JSON decode errors - these are likely code issues
            error_msg = f"JSON decode error in payload: {str(e)}"
            logger.error(f"JSON error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            logger.error(f"Problematic payload: {payload}")
            error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'json_decode', 'attempts': attempt + 1})}\n\n"
            yield error_message
            return
            
        except Exception as e:
            # Log the full traceback for unexpected errors
            import traceback
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(f"Unexpected error in generate_stream (attempt {attempt + 1}/{max_retries}): {error_msg}")
            logger.error(f"Full traceback: {traceback.format_exc()}")
            logger.error(f"Request details - URL: {api_url}, Model: {model}, Stream: {request.stream}")
            logger.error(f"Headers: {headers}")
            
            if attempt < max_retries - 1:
                logger.info(f"Retrying due to unexpected error - attempt {attempt + 2}/{max_retries}")
                continue
            else:
                error_message = f"data: {json.dumps({'error': error_msg, 'error_type': 'unexpected', 'details': str(e), 'attempts': max_retries})}\n\n"
                yield error_message
                return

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
async def chat_stream(
    request: ChatRequest,
    api_key: APIKey = Depends(get_api_key)
):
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