"""
Speech Service Module
Provides Speech-to-Text (STT) and Text-to-Speech (TTS) capabilities
for the museum chatbot.

STT: faster-whisper (CTranslate2-based Whisper implementation)
TTS: edge-tts (Microsoft Edge Text-to-Speech, free, no API key required)
"""

import asyncio
import base64
import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import edge_tts
from faster_whisper import WhisperModel

from utils import clean_for_tts

logger = logging.getLogger(__name__)


class SpeechService:
    """
    Unified speech service providing STT and TTS functionality.
    
    STT uses faster-whisper for efficient local transcription.
    TTS uses edge-tts for high-quality Microsoft Edge neural voices.
    """
    
    # Default German TTS voices (must match available edge-tts voices)
    DEFAULT_VOICES = {
        "children": "de-DE-AmalaNeural",     # Warm female voice, good for children
        "students": "de-DE-KatjaNeural",     # Clear female voice
        "adults": "de-DE-ConradNeural",      # Professional male voice
        "experts": "de-DE-KillianNeural",    # Clear male voice
    }
    
    def __init__(
        self,
        whisper_model_size: str = "base",
        whisper_device: str = "auto",
        whisper_compute_type: str = "auto",
        default_tts_voice: Optional[str] = None,
        default_language: str = "de",
    ):
        """
        Initialize the speech service.
        
        Args:
            whisper_model_size: Whisper model size (tiny, base, small, medium, large-v3).
                               'base' is a good balance of speed and accuracy.
            whisper_device: Device for Whisper ('auto', 'cpu', 'cuda').
            whisper_compute_type: Compute type ('auto', 'int8', 'float16', 'float32').
            default_tts_voice: Default TTS voice name. If None, selected by audience.
            default_language: Default language for STT (ISO 639-1 code).
        """
        self.default_language = default_language
        self.default_tts_voice = default_tts_voice
        
        # Initialize Whisper model for STT
        logger.info(f"Loading Whisper model: {whisper_model_size} (device={whisper_device}, compute={whisper_compute_type})")
        self.whisper_model = WhisperModel(
            whisper_model_size,
            device=whisper_device,
            compute_type=whisper_compute_type,
        )
        logger.info("Whisper model loaded successfully")
    
    # ── STT ────────────────────────────────────────────────────────────────
    
    def transcribe(
        self,
        audio_bytes: bytes,
        language: Optional[str] = None,
    ) -> dict:
        """
        Transcribe audio bytes to text using Whisper.
        
        Args:
            audio_bytes: Raw audio file bytes (supports wav, mp3, ogg, webm, etc.)
            language: Language code (e.g. 'de', 'en'). None for auto-detection.
            
        Returns:
            dict with keys:
                - text: Full transcribed text
                - language: Detected language code
                - segments: List of segment dicts with start, end, text
        """
        language = language or self.default_language
        
        # Write audio bytes to a temporary file (faster-whisper needs a file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        
        try:
            segments_gen, info = self.whisper_model.transcribe(
                tmp_path,
                language=language,
                beam_size=5,
                vad_filter=True,  # Filter out silence
            )
            
            segments = []
            full_text_parts = []
            
            for segment in segments_gen:
                segments.append({
                    "start": round(segment.start, 2),
                    "end": round(segment.end, 2),
                    "text": segment.text.strip(),
                })
                full_text_parts.append(segment.text.strip())
            
            full_text = " ".join(full_text_parts)
            
            logger.info(
                f"STT transcription complete: lang={info.language}, "
                f"prob={info.language_probability:.2f}, "
                f"duration={info.duration:.1f}s, "
                f"text_length={len(full_text)}"
            )
            
            return {
                "text": full_text,
                "language": info.language,
                "language_probability": round(info.language_probability, 3),
                "duration": round(info.duration, 2),
                "segments": segments,
            }
            
        finally:
            # Clean up temp file
            os.unlink(tmp_path)
    
    # ── TTS ────────────────────────────────────────────────────────────────
    
    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        audience: str = "adults",
        rate: str = "+0%",
        volume: str = "+0%",
    ) -> dict:
        """
        Synthesize text to speech audio using edge-tts.
        
        Args:
            text: Text to synthesize.
            voice: TTS voice name. If None, auto-selected based on audience.
            audience: Audience profile for auto voice selection.
            rate: Speech rate adjustment (e.g. '+10%', '-20%').
            volume: Volume adjustment (e.g. '+10%', '-20%').
            
        Returns:
            dict with keys:
                - audio_base64: Base64-encoded MP3 audio
                - audio_format: Audio format ('mp3')
                - voice: Voice name used
                - text_length: Length of input text
        """
        # Select voice
        if voice:
            selected_voice = voice
        elif self.default_tts_voice:
            selected_voice = self.default_tts_voice
        else:
            selected_voice = self.DEFAULT_VOICES.get(audience, self.DEFAULT_VOICES["adults"])
        
        logger.info(f"TTS synthesis: voice={selected_voice}, audience={audience}, text_length={len(text)}")
        
        # Clean text for TTS: remove <tag>…</tag>, emojis, collapse whitespace
        clean_text = clean_for_tts(text)
        
        if not clean_text:
            logger.warning("TTS: No text remaining after tag removal")
            return {
                "audio_base64": "",
                "audio_format": "mp3",
                "voice": selected_voice,
                "text_length": 0,
            }
        
        # Generate audio using edge-tts
        communicate = edge_tts.Communicate(
            text=clean_text,
            voice=selected_voice,
            rate=rate,
            volume=volume,
        )
        
        # Collect audio data into memory
        audio_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])
        
        audio_bytes = audio_buffer.getvalue()
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
        
        logger.info(f"TTS synthesis complete: audio_size={len(audio_bytes)} bytes")
        
        return {
            "audio_base64": audio_base64,
            "audio_format": "mp3",
            "voice": selected_voice,
            "text_length": len(clean_text),
        }
    
    def get_voice_for_audience(self, audience: str) -> str:
        """Get the default voice for a given audience profile."""
        if self.default_tts_voice:
            return self.default_tts_voice
        return self.DEFAULT_VOICES.get(audience, self.DEFAULT_VOICES["adults"])

    @staticmethod
    async def list_available_voices(language_filter: str = "de") -> list:
        """
        List available TTS voices, optionally filtered by language.
        
        Args:
            language_filter: Language code prefix to filter by (e.g. 'de', 'en').
                           Empty string for all voices.
            
        Returns:
            List of voice dicts with Name, ShortName, Gender, Locale.
        """
        voices = await edge_tts.list_voices()
        
        if language_filter:
            voices = [
                v for v in voices
                if v.get("Locale", "").startswith(language_filter)
            ]
        
        return [
            {
                "name": v.get("ShortName", ""),
                "friendly_name": v.get("FriendlyName", ""),
                "gender": v.get("Gender", ""),
                "locale": v.get("Locale", ""),
            }
            for v in voices
        ]
