"""Pydantic request/response models shared across routers."""

from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional


class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender (user or assistant)")
    content: str = Field(..., description="Content of the message")


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "messages": [
                    {"role": "user", "content": "How does the robot work?"}
                ],
                "stream": True,
                "audience": "adults",
            }
        }
    )

    messages: List[Message] = Field(..., description="List of chat messages")
    stream: bool = Field(default=True, description="Enable streaming responses")
    audience: str = Field(default="adults", description="Target audience profile")
    rag: bool = Field(default=False, description="Enable RAG functionality")
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for persistent chat history. If omitted, history is not stored.",
    )


class SynthesizeRequest(BaseModel):
    """Request body for text-to-speech synthesis."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Hallo! Willkommen im Museum.",
                "audience": "children",
                "voice": None,
                "rate": "+0%",
                "volume": "+0%",
            }
        }
    )

    text: str = Field(..., description="Text to synthesize to speech")
    audience: str = Field(default="adults", description="Audience profile for voice selection")
    voice: Optional[str] = Field(default=None, description="TTS voice name override")
    rate: str = Field(default="+0%", description="Speech rate adjustment (e.g. '+10%', '-20%')")
    volume: str = Field(default="+0%", description="Volume adjustment (e.g. '+10%', '-20%')")


class ImageSearchRequest(BaseModel):
    """Request body for museum image search."""
    query: str = Field(..., min_length=1, description="Natural language search query (e.g. 'Roboter Rhino')")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of results to return")
    session_id: Optional[str] = Field(default=None, description="Session ID for caching")
