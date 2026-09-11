import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


def llm_headers(app_state) -> dict:
    """Bearer header when the LLM endpoint is a proxy that needs one."""
    key = getattr(app_state, "llm_api_key", None)
    return {"Authorization": f"Bearer {key}"} if key else {}


SEARCH_EXHIBIT_IMAGES_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_exhibit_images",
        "description": (
            "Search the museum exhibit image database. Call this ONLY when the "
            "visitor explicitly asks about a specific museum exhibit (e.g. "
            "the Rhino robot, the Synchrotron / particle accelerator) and "
            "showing them a photo would meaningfully help their understanding. "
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


async def detect_image_intent(
    user_text: str,
    app_state: Any,
    audience: str = "adults",
) -> Optional[str]:
    """
    Make a non-streaming LLM call with tools=[search_exhibit_images] to decide
    whether to fetch an image for the visitor's query.

    Returns:
        - Search query string if LLM chose to call the tool
        - None if LLM did not call any tool, OR if vLLM doesn't support tools
          (graceful fallback for current deployments without --enable-auto-tool-choice)
    """
    system_prompt = (
        "You are a museum assistant. For each visitor message, decide if they "
        "are asking about a specific exhibit that has photographs in our database "
        "(currently: Rhino robot, Synchrotron / particle accelerator). "
        "If yes, call search_exhibit_images with an English query. "
        "If no, respond with a short empty acknowledgment — do NOT generate a full answer."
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
                f"{app_state.llm_api_url}/v1/chat/completions",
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
                "vLLM does not support tool calling. "
                "Start vLLM with --enable-auto-tool-choice --tool-call-parser hermes. "
                f"Response: {body}"
            )
        else:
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
        context_parts = []
        if description:
            context_parts.append(f"description: {description}")
        if keywords:
            context_parts.append(f"keywords: {', '.join(keywords)}")
        context_for_llm = (
            f"You are showing the visitor an image of a museum exhibit. "
            f"Image metadata — {'; '.join(context_parts)}. "
            f"Reference this exhibit naturally in your response (in the visitor's language)."
        )
    else:
        context_for_llm = (
            f"You are showing the visitor an image: {first.get('filename', 'unknown')}. "
            f"Reference it naturally in your response."
        )

    logger.info(
        f"Image search: query='{query}' → {len(results)} result(s), "
        f"first={first.get('filename')} score={first.get('score')}"
    )
    return results, context_for_llm
