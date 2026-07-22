"""Unit test for session-based conversation history injection in the stream path.

Covers the bug where generate_stream() loaded SQLite session history but never
included it in the messages sent to the LLM, so multi-turn chats lost context.
"""

import json
import pytest

from routers import chat as chat_module
from services.models import ChatRequest, Message
from services.state import AppState


class FakeSessionService:
    """Session service returning a fixed history, without touching SQLite."""

    def __init__(self, history):
        self._history = history

    async def session_exists(self, session_id):
        return True

    async def create_session(self, session_id, audience="adults"):
        return session_id

    async def get_history(self, session_id):
        return list(self._history)

    async def append_messages(self, session_id, messages):
        return None


class _FakeStreamResponse:
    """Minimal async context manager mimicking httpx streaming response."""

    def __init__(self, captured):
        self.status_code = 200
        self._captured = captured

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_lines(self):
        # Emit a single OpenAI-style chunk then the terminator.
        yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
        yield "data: [DONE]"


class _FakeAsyncClient:
    """Captures the JSON payload sent to the LLM instead of making a request."""

    def __init__(self, captured, **kwargs):
        self._captured = captured

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def stream(self, method, url, json=None, **kwargs):
        self._captured["payload"] = json
        return _FakeStreamResponse(self._captured)


def _make_app_state(session_service):
    return AppState(
        llm_api_url="http://fake-llm",
        model_name="fake-model",
        few_shot_cache={},
        session_service=session_service,
    )


@pytest.mark.asyncio
async def test_stream_includes_session_history_in_llm_payload(monkeypatch):
    history = [
        {"role": "user", "content": "Mein Name ist Chenyue."},
        {"role": "assistant", "content": "Hallo Chenyue!"},
    ]
    app_state = _make_app_state(FakeSessionService(history))

    captured = {}
    monkeypatch.setattr(
        chat_module.httpx,
        "AsyncClient",
        lambda **kwargs: _FakeAsyncClient(captured, **kwargs),
    )
    # No tool calling / image intent during the test.
    async def _no_image_intent(*args, **kwargs):
        return None

    monkeypatch.setattr(chat_module, "detect_image_intent", _no_image_intent)

    request = ChatRequest(
        messages=[Message(role="user", content="Wie ist mein Name?")],
        stream=True,
        audience="children",
        rag=False,
        session_id="test-session",
    )

    async for _ in chat_module.generate_stream(request, app_state):
        pass

    payload = captured.get("payload")
    assert payload is not None, "LLM was never called"
    sent_contents = " ".join(m["content"] for m in payload["messages"])
    assert "Mein Name ist Chenyue" in sent_contents, (
        "Session history was not included in the messages sent to the LLM"
    )
