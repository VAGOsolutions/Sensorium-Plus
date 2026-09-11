"""Chat endpoints: /chat/stream, /chat/voice"""

import json
import logging
import asyncio
import time
import uuid
from typing import List, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse

from services.models import Message, ChatRequest
from services.state import AppState, search_documents
from services.session_service import SessionService
from services.logger import get_interaction_logger
from services.utils import strip_emojis
from services.tools import detect_image_intent, execute_image_search, llm_headers as _llm_headers

logger = logging.getLogger(__name__)
router = APIRouter()


async def generate_stream(request: ChatRequest, app_state: AppState):
    session_id = str(uuid.uuid4())
    start_time = time.time()
    interaction_logger = get_interaction_logger()

    logger.info(f"[{session_id}] Using RunPod model endpoint")
    logger.info(f"Using audience profile: {request.audience}")

    # Tool-calling pre-step: image event is emitted BEFORE text chunks so
    # the client can display it while the LLM is still streaming the reply.
    last_user = next(
        (m for m in reversed(request.messages) if m.role == "user"),
        None,
    ) if request.messages else None
    if last_user:
        try:
            search_query = await detect_image_intent(
                last_user.content, app_state, audience=request.audience
            )
            if search_query:
                images, image_context = await execute_image_search(
                    search_query, app_state, top_k=1
                )
                if images and image_context:
                    img = images[0]
                    image_event = {
                        "image": {
                            "filename": img.get("filename"),
                            "image_base64": img.get("image_base64"),
                            "description": img.get("description"),
                            "score": img.get("score"),
                            "keywords": img.get("keywords", []),
                        }
                    }
                    yield f"data: {json.dumps(image_event)}\n\n"
                    request.messages = [Message(role="system", content=image_context)] + list(request.messages)
                    logger.info(
                        f"Stream tool calling: image emitted ({img.get('filename')}) "
                        f"and context injected"
                    )
        except Exception as e:
            logger.warning(f"Stream tool calling failed, continuing without: {e}")

    history_messages = []
    if request.session_id:
        svc: SessionService = app_state.session_service
        if not await svc.session_exists(request.session_id):
            await svc.create_session(request.session_id, request.audience)
            logger.info(f"Created new session: {request.session_id}")
        history_messages = await svc.get_history(request.session_id)
        logger.info(f"Loaded {len(history_messages)} history messages for session {request.session_id}")

    few_shot_messages = app_state.few_shot_cache.get(request.audience, [])
    logger.info(f"Using {len(few_shot_messages)} cached few-shot messages for {request.audience} profile")

    system_content = ""
    if few_shot_messages:
        for msg in few_shot_messages:
            if msg.get("role") == "system":
                system_content = msg.get("content", "")
                break

    if not system_content:
        basic_system_messages = {
            "children": "You are a friendly museum assistant who explains scientific concepts to children aged 6-12 in simple and fun language. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "students": "You are an educational museum assistant who provides moderate technical explanations to students aged 13-18. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "adults": "You are a professional museum assistant who provides accurate and concise explanations to adult visitors. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
            "experts": "You are a technical expert museum assistant who provides precise technical details to professionals. Do NOT use emojis in your responses. ONLY add tags when discussing the Rhino robot or the Synchrotron exhibit. For greetings, general questions, or other topics, do NOT add tags. Tag format: <tag>{\"category\": \"CATEGORY\", \"tag\": \"TAG\"}</tag>",
        }
        system_content = basic_system_messages.get(request.audience, basic_system_messages["adults"])

    if "emoji" not in system_content.lower():
        system_content += "\nIMPORTANT: Do NOT use any emojis in your responses."

    if few_shot_messages:
        system_content += "\n\nHere are some examples of how to respond:\n"
        for msg in few_shot_messages:
            if msg.get("role") == "user":
                system_content += f"\nUser: {msg.get('content', '')}"
            elif msg.get("role") == "assistant":
                system_content += f"\nAssistant: {msg.get('content', '')}"
        logger.info(f"Added {len(few_shot_messages)} few-shot examples to system prompt for {request.audience} profile")

    system_message = {"role": "system", "content": system_content}

    rag_context = ""
    retrieved_docs = []
    if request.rag:
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if user_messages:
            last_user_message = user_messages[-1].content
            logger.info(f"[{session_id}] Searching for RAG context: {last_user_message}")

            try:
                retrieved_docs = search_documents(
                    query=last_user_message,
                    vector_store=app_state.vector_store,
                    embedding_model=app_state.embedding_model,
                    audience_profile=request.audience,
                    n_results=app_state.rag_n_results,
                    score_threshold=app_state.rag_score_threshold,
                )

                if retrieved_docs:
                    context_parts = []
                    for i, doc in enumerate(retrieved_docs, 1):
                        context_parts.append(f"Reference {i}: {doc['content']}")
                    rag_context = "\n\n".join(context_parts)
                    logger.info(f"Added RAG context with {len(retrieved_docs)} documents")
                else:
                    logger.info("No relevant documents found for RAG context")
            except Exception as e:
                logger.error(f"RAG search failed: {e}. Continuing without RAG context.")

    # Qwen3.5 enforces exactly one system message at the beginning. Combine
    # audience prompt + RAG context + any caller-injected system messages.
    system_parts = [system_content]

    if rag_context:
        system_parts.append(
            "Answer the question based on the following reference documents:\n\n"
            f"{rag_context}\n\n"
            "Please provide accurate and well-founded answers based on the reference documents."
        )

    user_assistant_messages = []
    # Prepend session history so multi-turn conversations keep context.
    for hist in history_messages:
        if hist.get("role") in ("user", "assistant") and hist.get("content"):
            user_assistant_messages.append({"role": hist["role"], "content": hist["content"]})
    for msg in request.messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        else:
            user_assistant_messages.append(msg.model_dump())

    combined_system = "\n\n".join(p for p in system_parts if p)

    api_messages = [{"role": "system", "content": combined_system}]
    for i, msg in enumerate(user_assistant_messages):
        content = msg["content"]
        if msg["role"] == "user" and i == len(user_assistant_messages) - 1:
            content = "/nothink " + content
            logger.info("Added /nothink prefix to disable model thinking process")
        api_messages.append({"role": msg["role"], "content": content})

    api_payload = {
        "model": app_state.model_name,
        "messages": api_messages,
        "stream": request.stream,
        "temperature": app_state.llm_temperature,
        "top_p": app_state.llm_top_p,
        "max_tokens": app_state.llm_max_tokens,
        # Disable Qwen3.5 thinking mode — otherwise reasoning tokens exhaust max_tokens.
        # Disable thinking. vLLM honours chat_template_kwargs; the LiteLLM proxy
        # ignores it and needs reasoning_effort, so send both.
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }

    logger.info(f"Making request to RunPod with {len(api_messages)} messages")
    logger.info(f"RunPod payload: {json.dumps(api_payload, indent=2, ensure_ascii=False)}")

    try:
        async with httpx.AsyncClient(timeout=app_state.llm_timeout) as client:
            async with client.stream(
                "POST",
                f"{app_state.llm_api_url}/v1/chat/completions",
                headers=_llm_headers(app_state),
                json=api_payload,
            ) as response:
                logger.info(f"RunPod response status: {response.status_code}")

                if response.status_code != 200:
                    error_detail = f"RunPod API request failed with status {response.status_code}"
                    try:
                        await response.aread()
                        error_body = response.text
                        error_detail += f": {error_body}"
                        logger.error(f"Error response body: {error_body}")
                    except Exception as read_error:
                        logger.error(f"Failed to read error response body: {str(read_error)}")

                    error_message = f"data: {json.dumps({'error': error_detail, 'error_type': 'runpod_error'})}\n\n"
                    yield error_message
                    return

                logger.info("Streaming RunPod response...")
                full_response = ""
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            if line.startswith("data: "):
                                line = line[6:]

                            if line == "[DONE]":
                                logger.info(f"[{session_id}] RunPod response completed successfully (DONE)")
                                response_time_ms = (time.time() - start_time) * 1000
                                user_query = request.messages[-1].content if request.messages else ""

                                interaction_logger.log_interaction(
                                    session_id=session_id,
                                    user_query=user_query,
                                    audience=request.audience,
                                    rag_enabled=request.rag,
                                    retrieved_documents=retrieved_docs,
                                    full_prompt_messages=api_messages,
                                    llm_response=full_response,
                                    response_time_ms=response_time_ms,
                                    metadata={
                                        "model": app_state.model_name,
                                        "rag_context_length": len(rag_context),
                                        "num_retrieved_docs": len(retrieved_docs),
                                    },
                                )
                                if request.session_id and full_response:
                                    await app_state.session_service.append_messages(
                                        request.session_id,
                                        [
                                            {"role": "user", "content": user_query},
                                            {"role": "assistant", "content": full_response},
                                        ],
                                    )
                                    logger.info(f"Saved 2 messages for session {request.session_id}")

                                logger.info(f"[{session_id}] Logged interaction: {response_time_ms:.2f}ms")
                                break

                            data = json.loads(line)

                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    content = strip_emojis(content)
                                    full_response += content
                                    if content:
                                        sse_data = json.dumps({"content": content})
                                        yield f"data: {sse_data}\n\n"

                            if data.get("choices", [{}])[0].get("finish_reason"):
                                logger.info(f"[{session_id}] RunPod response completed successfully")
                                response_time_ms = (time.time() - start_time) * 1000
                                user_query = request.messages[-1].content if request.messages else ""

                                interaction_logger.log_interaction(
                                    session_id=session_id,
                                    user_query=user_query,
                                    audience=request.audience,
                                    rag_enabled=request.rag,
                                    retrieved_documents=retrieved_docs,
                                    full_prompt_messages=api_messages,
                                    llm_response=full_response,
                                    response_time_ms=response_time_ms,
                                    metadata={
                                        "model": app_state.model_name,
                                        "rag_context_length": len(rag_context),
                                        "num_retrieved_docs": len(retrieved_docs),
                                    },
                                )

                                if request.session_id and full_response:
                                    await app_state.session_service.append_messages(
                                        request.session_id,
                                        [
                                            {"role": "user", "content": user_query},
                                            {"role": "assistant", "content": full_response},
                                        ],
                                    )
                                    logger.info(f"Saved 2 messages for session {request.session_id}")

                                logger.info(f"[{session_id}] Logged interaction: {response_time_ms:.2f}ms")
                                break

                        except json.JSONDecodeError:
                            continue

    except httpx.TimeoutException as e:
        error_msg = f"RunPod request timeout: {str(e)}"
        logger.error(f"RunPod timeout: {error_msg}")
        yield f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_timeout'})}\n\n"
    except httpx.ConnectError as e:
        error_msg = f"RunPod connection error: {str(e)}"
        logger.error(f"RunPod connection error: {error_msg}")
        yield f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_connection'})}\n\n"
    except Exception as e:
        error_msg = f"RunPod generation failed: {str(e)}"
        logger.error(f"RunPod error: {error_msg}")
        yield f"data: {json.dumps({'error': error_msg, 'error_type': 'runpod_error'})}\n\n"


async def generate_full_response(chat_request: ChatRequest, app_state: AppState) -> str:
    """
    Generate a complete (non-streaming) LLM response.
    Collects all streamed chunks into a single string.
    Used by the voice pipeline where we need the full text before TTS.
    """
    full_text = ""
    async for chunk in generate_stream(chat_request, app_state):
        if chunk.startswith("data: "):
            try:
                data = json.loads(chunk[6:].strip())
                content = data.get("content", "")
                full_text += content
            except json.JSONDecodeError:
                continue
    return full_text


@router.post("/stream")
async def chat_stream(request_body: ChatRequest, request: Request):
    """
    Streaming chat endpoint (SSE).

    Returns Server-Sent Events with `data: {"content": "..."}` chunks.
    Final event: `data: [DONE]`

    This is the primary chat endpoint for real-time text streaming.
    """
    state = request.app.state.shared
    return StreamingResponse(
        generate_stream(request_body, state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/voice")
async def chat_voice(
    request: Request,
    session_id: Optional[str] = Form(default=None),
    audio: UploadFile = File(..., description="Audio file with user's speech"),
    audience: str = Form(default="adults", description="Target audience profile"),
    rag: bool = Form(default=False, description="Enable RAG"),
    language: Optional[str] = Form(default=None, description="STT language code"),
    tts_voice: Optional[str] = Form(default=None, description="TTS voice override"),
    tts_rate: str = Form(default="+0%", description="TTS speech rate"),
    conversation_history: Optional[str] = Form(
        default=None,
        description="JSON array of previous messages (fallback when no session_id)",
    ),
):
    """
    Full Voice Pipeline: Audio In → Text Out + Audio Out + (optional) Image.

    1. Transcribes the uploaded audio to text (STT)
    2. LLM decides whether to fetch an exhibit image to accompany the
       response (one image max, only when the visitor asks about a known exhibit)
    3. Sends the text to the chatbot (LLM + RAG) with conversation context
    4. Converts the response to speech (TTS)
    5. Returns text, audio, and optional image(s)

    Response includes an `images` field (list, possibly empty). When non-empty,
    Unity should display the image alongside the text response.

    **Session mode** (recommended): pass `session_id` — backend loads history
    from DB, appends the new exchange, and persists it. Unity only needs to
    send the session_id, not the full conversation history.

    **Stateless mode** (legacy): omit `session_id` and optionally pass
    `conversation_history` as a JSON string. Nothing is persisted.

    For finer control, use the split endpoints instead:
    `POST /speech/transcribe` → `POST /chat/stream` → `POST /speech/synthesize`
    """
    state = request.app.state.shared

    if state.speech_service is None:
        raise HTTPException(status_code=503, detail="Speech service not available")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    logger.info(f"Voice pipeline: STT starting (size={len(audio_bytes)} bytes)")

    try:
        stt_result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: state.speech_service.transcribe(audio_bytes, language=language),
        )
    except Exception as e:
        logger.error(f"Voice pipeline STT failed: {e}")
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {str(e)}")

    user_text = stt_result.get("text", "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Could not recognize any speech in the audio")

    logger.info(f"Voice pipeline: STT result = '{user_text}'")

    images_for_response: List[dict] = []
    image_context: Optional[str] = None

    logger.info("Voice pipeline: tool-calling pre-step (LLM image-intent detection)")
    try:
        search_query = await detect_image_intent(user_text, state, audience=audience)
        if search_query:
            images_for_response, image_context = await execute_image_search(
                search_query, state, top_k=1
            )
            if images_for_response:
                img = images_for_response[0]
                logger.info(
                    f"Voice pipeline: image attached — {img.get('filename')} "
                    f"(score={img.get('score')})"
                )
    except Exception as e:
        logger.warning(f"Voice pipeline: tool calling failed, continuing without: {e}")

    all_messages = [Message(role="user", content=user_text)]

    if image_context:
        all_messages.insert(0, Message(role="system", content=image_context))

    if not session_id and conversation_history:
        history_messages: List[Message] = []
        try:
            raw = json.loads(conversation_history)
            if isinstance(raw, list):
                for msg in raw:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role in ("user", "assistant") and content:
                        history_messages.append(Message(role=role, content=content))
                logger.info(f"Voice pipeline: loaded {len(history_messages)} inline history messages")
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"Voice pipeline: invalid conversation_history, ignoring: {e}")
        all_messages = history_messages + all_messages

    chat_request = ChatRequest(
        messages=all_messages,
        stream=True,
        audience=audience,
        rag=rag,
        session_id=session_id,
    )

    logger.info(
        f"Voice pipeline: LLM request "
        f"(audience={audience}, rag={rag}, session={session_id}, "
        f"msgs={len(all_messages)}, has_image_context={image_context is not None})"
    )

    try:
        llm_response = await generate_full_response(chat_request, state)
    except Exception as e:
        logger.error(f"Voice pipeline LLM failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {str(e)}")

    if not llm_response.strip():
        raise HTTPException(status_code=500, detail="LLM returned empty response")

    logger.info(f"Voice pipeline: LLM response length = {len(llm_response)}")

    try:
        tts_result = await state.speech_service.synthesize(
            text=llm_response,
            voice=tts_voice,
            audience=audience,
            rate=tts_rate,
        )
    except Exception as e:
        logger.error(f"Voice pipeline TTS failed: {e}")
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {str(e)}")

    logger.info(
        f"Voice pipeline: Complete (response_len={len(llm_response)}, "
        f"images={len(images_for_response)})"
    )

    return {
        "user_text": user_text,
        "user_language": stt_result.get("language", ""),
        "response_text": llm_response,
        "audio_base64": tts_result.get("audio_base64", ""),
        "audio_format": tts_result.get("audio_format", "mp3"),
        "tts_voice": tts_result.get("voice", ""),
        "images": images_for_response,
    }
