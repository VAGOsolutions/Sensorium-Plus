"""Unit tests for LLM image-intent detection (native tool calling + JSON fallback)."""

import json
from types import SimpleNamespace

import httpx
import pytest

from services import tools


def _make_state(url: str = "http://mock-llm:8000"):
    return SimpleNamespace(
        llm_api_url=url,
        llm_api_key=None,
        model_name="test-model",
        llm_timeout=10.0,
    )


@pytest.mark.asyncio
async def test_detect_image_intent_falls_back_to_json_when_vllm_lacks_tool_choice(monkeypatch):
    tools._NO_NATIVE_TOOLS_URLS.clear()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if "tools" in body:
            return httpx.Response(
                400,
                json={"error": {"message": '"auto" tool choice requires --enable-auto-tool-choice'}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"query": "Rhino robot"}'}}]},
        )

    transport = httpx.MockTransport(handler)
    orig_async = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda *a, **k: orig_async(transport=transport, timeout=k.get("timeout")),
    )

    state = _make_state()
    q1 = await tools.detect_image_intent("Zeige mir ein Bild von Rhino!", state)
    assert q1 == "Rhino robot"
    assert len(calls) == 2  # 1st native (400) + 2nd JSON fallback (200)

    # Second call should skip native tools and go straight to JSON fallback (1 request).
    q2 = await tools.detect_image_intent("Zeig mir das Synchrotron", state)
    assert q2 == "Rhino robot"
    assert len(calls) == 3
    assert "tools" not in calls[2]


@pytest.mark.asyncio
async def test_detect_image_intent_json_fallback_returns_none_for_null(monkeypatch):
    tools._NO_NATIVE_TOOLS_URLS.clear()
    url = "http://mock-null:8000"
    tools._NO_NATIVE_TOOLS_URLS.add(url)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"query": null}'}}]},
        )

    transport = httpx.MockTransport(handler)
    orig_async = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda *a, **k: orig_async(transport=transport, timeout=k.get("timeout")),
    )

    q = await tools.detect_image_intent("Hallo!", _make_state(url))
    assert q is None


def test_should_check_image_intent_prefilter():
    assert tools.should_check_image_intent("Zeige mir ein Bild von Rhino!")
    assert tools.should_check_image_intent("Wie sieht der Roboter aus?")
    assert tools.should_check_image_intent("Hast du ein Foto vom Synchrotron?")
    # Non-visual questions about exhibits must NOT pay the extra 2-3s LLM routing call.
    assert not tools.should_check_image_intent("Was ist, wenn der Roboter Fehler macht?")
    assert not tools.should_check_image_intent("Was macht das Synchrotron?")
    assert not tools.should_check_image_intent("Hallo!")
    assert not tools.should_check_image_intent("Danke!")
    assert not tools.should_check_image_intent("Merke dir meinen Namen: Lucas")
    assert not tools.should_check_image_intent("Was ist das?")
    assert not tools.should_check_image_intent("Was kostet ein Flug zum Mars?")
