"""Speech endpoints: /speech/transcribe, /speech/synthesize"""

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, UploadFile, File, Form

from services.models import SynthesizeRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/synthesize")
async def speech_synthesize(request_body: SynthesizeRequest, request: Request):
    """
    Text-to-Speech: Send text and get back audio (MP3).

    Returns JSON with base64-encoded MP3 audio.
    Voice is auto-selected based on audience profile.
    """
    state = request.app.state.shared

    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")

    if not request_body.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    logger.info(f"TTS request: audience={request_body.audience}, text_length={len(request_body.text)}")

    try:
        result = await state.speech_service.synthesize(
            text=request_body.text,
            voice=request_body.voice,
            audience=request_body.audience,
            rate=request_body.rate,
            volume=request_body.volume,
        )
        return result

    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


@router.post("/transcribe")
async def speech_transcribe(
    request: Request,
    audio: UploadFile = File(..., description="Audio file to transcribe (wav, mp3, ogg, webm)"),
    language: Optional[str] = Form(default=None, description="Language code (e.g. 'de', 'en'). None for auto-detect."),
):
    """
    Standalone Speech-to-Text endpoint.

    Accepts an audio file and returns the transcribed text plus metadata.
    Unity can call this independently, then pass the text to `/chat/stream`.

    Returns JSON:
    ```json
    {
      "text": "Was ist das für ein Roboter?",
      "language": "de",
      "language_probability": 0.98,
      "duration": 2.35,
      "segments": [{"start": 0.0, "end": 2.35, "text": "Was ist das für ein Roboter?"}]
    }
    ```
    """
    state = request.app.state.shared

    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    logger.info(f"STT request: filename={audio.filename}, size={len(audio_bytes)} bytes, language={language}")

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: state.speech_service.transcribe(audio_bytes, language=language),
        )
    except Exception as e:
        logger.error(f"STT transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    if not result.get("text", "").strip():
        raise HTTPException(status_code=400, detail="Could not recognize any speech in the audio")

    logger.info(f"STT result: lang={result.get('language')}, duration={result.get('duration')}s, text='{result['text'][:80]}'")
    return result
