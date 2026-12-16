import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# Cache endpoints whose server rejected native tool_choice="auto" (HTTP 400),
# so subsequent turns go straight to the JSON-prompt fallback without paying
# an extra failed round-trip each time.
_NO_NATIVE_TOOLS_URLS: set[str] = set()

_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

# Fast pre-filter: only spend an extra LLM routing call when the visitor asks
# to see/view an image or asks how an exhibit looks. General questions about an
# exhibit ("Was ist, wenn der Roboter Fehler macht?") skip this call completely,
# saving ~2-3s before the main chat LLM starts.
_IMAGE_INTENT_PREFILTER_RE = re.compile(
    r"\b("
    r"bild|bilder|foto|fotos|photo|photos|picture|pictures|abbildung|ansicht|"
    r"zeig\w*|aussieh\w*|aussehen|schau\w*"
    r")\b|\bsieh(?:t|st)\b.*\baus\b",
    re.IGNORECASE,
)


def should_check_image_intent(user_text: str) -> bool:
    """Return True if user_text could plausibly benefit from an exhibit image."""
    return bool(user_text and _IMAGE_INTENT_PREFILTER_RE.search(user_text))


def llm_headers(app_state) -> dict:
    """Bearer header when the LLM endpoint is a proxy that needs one."""
    key = getattr(app_state, "llm_api_key", None)
    return {"Authorization": f"Bearer {key}"} if key else {}


SEARCH_EXHIBIT_IMAGES_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_exhibit_images",
        "description": (
            "Search the museum exhibit image database. Call this when the "
            "visitor asks to see a picture/photo OR asks about a specific "
            "museum exhibit (e.g. the Rhino robot, the Synchrotron / particle "
            "accelerator) and showing them a photo would help their understanding. "
            "Do NOT call for greetings, general questions, or non-exhibit topics. "
            "Returns one matching image with a German description."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query in English describing the exhibit "
                        "(e.g. 'Rhino robot', 'particle accelerator synchrotron')."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}


async def _detect_image_intent_json_fallback(
    user_text: str,
    app_state: Any,
) -> Optional[str]:
    """Prompt-based fallback for OpenAI-compatible servers without --enable-auto-tool-choice.

    Asks the LLM to return a tiny JSON object: {"query": "<English query>"} or {"query": null}.
    """
    system_prompt = (
        "# ROLE\n"
        "You are an image-routing classifier for the Sensorium museum chatbot. "
        "Your sole objective is to decide whether the visitor's message should display an exhibit photo.\n\n"
        "# AVAILABLE EXHIBIT PHOTOS\n"
        "- Rhino robot\n"
        "- Synchrotron / particle accelerator\n\n"
        "# TASK RULES\n"
        "- If the visitor asks to see an image/photo or asks how one of the available exhibits looks, "
        'return `{"query": "<short English search query>"}` (e.g. "Rhino robot" or "particle accelerator synchrotron").\n'
        "- If the visitor sends a greeting, thank-you, ambiguous cold-start question (\"Was ist das?\"), "
        'or non-exhibit topic, return `{"query": null}`.\n\n'
        "# OUTPUT FORMAT\n"
        "Return ONLY one valid JSON object with no surrounding text."
    )

    use_qwen_nothink = "qwen" in (app_state.model_name or "").lower()
    user_content = f"/nothink {user_text}" if use_qwen_nothink else user_text

    payload = {
        "model": app_state.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 60,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }

    try:
        async with httpx.AsyncClient(timeout=app_state.llm_timeout) as client:
            r = await client.post(
                f"{app_state.llm_api_url.rstrip('/')}/v1/chat/completions",
                headers=llm_headers(app_state),
                json=payload,
            )
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        logger.warning(f"Tool detection JSON fallback failed (network): {e}")
        return None

    if r.status_code != 200:
        logger.warning(f"Tool detection JSON fallback failed (status {r.status_code}): {r.text[:200]}")
        return None

    try:
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, json.JSONDecodeError, TypeError) as e:
        logger.warning(f"Tool detection JSON fallback: unexpected response shape: {e}")
        return None

    match = _JSON_OBJECT_RE.search(content)
    if not match:
        logger.info(f"Tool detection JSON fallback returned non-JSON: {content[:120]}")
        return None

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        logger.warning(f"Tool detection JSON fallback could not parse: {match.group(0)[:120]}")
        return None

    query = parsed.get("query")
    if isinstance(query, str) and query.strip():
        query = query.strip()
        logger.info(f"LLM (JSON fallback) decided to search images: query='{query}'")
        return query

    logger.info(f"LLM (JSON fallback) chose not to search images for: '{user_text[:80]}'")
    return None


async def detect_image_intent(
    user_text: str,
    app_state: Any,
    audience: str = "adults",
) -> Optional[str]:
    """
    Make a non-streaming LLM call with tools=[search_exhibit_images] to decide
    whether to fetch an image for the visitor's query.

    Falls back automatically to a JSON-routing prompt if the LLM server does not
    have native --enable-auto-tool-choice enabled.

    Returns:
        - Search query string if LLM chose to search for an image
        - None otherwise
    """
    base_url = (app_state.llm_api_url or "").rstrip("/")
    if not base_url:
        return None

    if not should_check_image_intent(user_text):
        logger.info(f"Skipping image-intent LLM call (pre-filter) for: '{user_text[:80]}'")
        return None

    if base_url in _NO_NATIVE_TOOLS_URLS:
        return await _detect_image_intent_json_fallback(user_text, app_state)

    system_prompt = (
        "# ROLE\n"
        "You are an image-routing classifier for the Sensorium museum assistant. "
        "Your sole objective is to decide whether the visitor's message requires displaying an exhibit photo.\n\n"
        "# AVAILABLE EXHIBIT PHOTOS\n"
        "- Rhino robot\n"
        "- Synchrotron / particle accelerator\n\n"
        "# TASK RULES\n"
        "- If the visitor asks to see a picture/photo or asks how one of the available exhibits looks, "
        "call `search_exhibit_images` with a concise English `query`. Calling the tool completes the task.\n"
        "- If the visitor does not ask for an image or asks about an unavailable exhibit, greeting, "
        "ambiguous cold-start question, or off-topic subject, do not call any tool and reply with `NO_IMAGE`."
    )

    payload = {
        "model": app_state.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "tools": [SEARCH_EXHIBIT_IMAGES_TOOL],
        "tool_choice": "auto",
        "stream": False,
        "temperature": 0.1,
        "max_tokens": 100,
        # Disable Qwen3.5 thinking mode — reasoning would waste tokens on a routing decision.
        # Disable thinking. vLLM honours chat_template_kwargs; the LiteLLM proxy
        # ignores it and needs reasoning_effort, so send both.
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }

    try:
        async with httpx.AsyncClient(timeout=app_state.llm_timeout) as client:
            r = await client.post(
                f"{base_url}/v1/chat/completions",
                headers=llm_headers(app_state),
                json=payload,
            )
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        logger.warning(f"Tool detection LLM call failed (network): {e}")
        return None

    if r.status_code == 400:
        body = r.text[:300]
        if "tool" in body.lower():
            logger.warning(
                "LLM server does not support native tool_choice='auto' — switching to "
                f"JSON-prompt fallback for {base_url}. (Tip: start vLLM with "
                "--enable-auto-tool-choice --tool-call-parser gemma4 for native tools.)"
            )
            _NO_NATIVE_TOOLS_URLS.add(base_url)
            return await _detect_image_intent_json_fallback(user_text, app_state)
        logger.warning(f"Tool detection rejected by LLM (400): {body}")
        return None

    if r.status_code != 200:
        logger.warning(f"Tool detection failed (status {r.status_code}): {r.text[:200]}")
        return None

    try:
        data = r.json()
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        logger.warning(f"Tool detection: unexpected response shape: {e}")
        return None

    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        logger.info(f"LLM chose not to call any tool for: '{user_text[:80]}'")
        return None

    first_call = tool_calls[0]
    func = first_call.get("function", {})
    if func.get("name") != "search_exhibit_images":
        logger.warning(f"Unexpected tool call: {func.get('name')}")
        return None

    try:
        args = json.loads(func.get("arguments", "{}"))
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse tool call arguments: {e}")
        return None

    query = args.get("query", "").strip()
    if not query:
        logger.warning("Tool call returned empty query")
        return None

    logger.info(f"LLM decided to search images: query='{query}'")
    return query


async def execute_image_search(
    query: str,
    app_state: Any,
    top_k: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Call the image service /search endpoint to fetch matching exhibit images.

    Returns:
        (images_for_client, context_for_llm)
        - images_for_client: list of full image dicts with base64 (returned to Unity)
        - context_for_llm: compact text describing the image (filename, description,
          keywords) to inject into the second LLM call. None if no results.
    """
    if not app_state.image_service_url:
        logger.warning("Image search requested but IMAGE_SERVICE_URL not configured")
        return [], None

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{app_state.image_service_url}/search",
                json={"query": query, "top_k": top_k},
            )
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        logger.warning(f"Image search failed (network): {e}")
        return [], None

    if r.status_code == 404:
        logger.info(f"No images found for query: '{query}'")
        return [], None

    if r.status_code != 200:
        logger.warning(f"Image search failed (status {r.status_code}): {r.text[:200]}")
        return [], None

    try:
        results = r.json()
    except json.JSONDecodeError:
        logger.warning("Image search returned invalid JSON")
        return [], None

    if not results:
        return [], None

    first = results[0]
    description = first.get("description") or ""
    keywords = first.get("keywords") or []

    if description or keywords:
        lines = [
            "VISITOR SCREEN: Die Museums-App zeigt dem Besucher aktuell ein Foto des Exponats direkt auf dem Bildschirm an."
        ]
        if description:
            lines.append(f"- Bildbeschreibung: {description}")
        if keywords:
            lines.append(f"- Stichwörter: {', '.join(keywords)}")
        context_for_llm = "\n".join(lines)
    else:
        context_for_llm = (
            "VISITOR SCREEN: Die Museums-App zeigt dem Besucher aktuell ein Foto des Exponats "
            f"({first.get('filename', 'Exponat')}) direkt auf dem Bildschirm an."
        )

    logger.info(
        f"Image search: query='{query}' → {len(results)} result(s), "
        f"first={first.get('filename')} score={first.get('score')}"
    )
    return results, context_for_llm
