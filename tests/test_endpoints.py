#!/usr/bin/env python3
"""
Automated endpoint tests for the Sensorium backend.

Usage:
    # Quick smoke test (no LLM needed, tests STT/TTS + endpoint registration)
    python test_endpoints.py

    # Full test including LLM (needs RunPod online)
    python test_endpoints.py --full

    # Only test a specific group
    python test_endpoints.py --only speech
    python test_endpoints.py --only session
    python test_endpoints.py --only chat

Requires the server to be running:  uv run python app.py
"""

import argparse
import base64
import json
import os
import sqlite3
import sys
import time
import uuid

import httpx

BASE_URL = os.getenv("TEST_BASE_URL", "http://localhost:8888")
TIMEOUT = 30.0
LLM_TIMEOUT = 130.0  # LLM can be slow (cold start)

passed = 0
failed = 0
skipped = 0


# ── Helpers ──────────────────────────────────────────────────────────────────

def header(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def report(name: str, ok: bool, detail: str = ""):
    global passed, failed
    status = "\033[92m PASS \033[0m" if ok else "\033[91m FAIL \033[0m"
    print(f"  [{status}] {name}")
    if detail:
        print(f"         {detail}")
    if ok:
        passed += 1
    else:
        failed += 1


def skip(name: str, reason: str = ""):
    global skipped
    print(f"  [\033[93m SKIP \033[0m] {name}  {reason}")
    skipped += 1


def get(path: str, **kw) -> httpx.Response:
    return httpx.get(f"{BASE_URL}{path}", timeout=TIMEOUT, **kw)


def post_json(path: str, body: dict, timeout: float = TIMEOUT) -> httpx.Response:
    return httpx.post(f"{BASE_URL}{path}", json=body, timeout=timeout)


def post_form(path: str, data: dict = None, files: dict = None,
              timeout: float = TIMEOUT) -> httpx.Response:
    return httpx.post(f"{BASE_URL}{path}", data=data, files=files, timeout=timeout)


# ── Test groups ──────────────────────────────────────────────────────────────

def test_health():
    """Test health endpoint and verify all sub-systems + endpoint list."""
    header("Health Check")

    r = get("/health")
    report("GET /health returns 200", r.status_code == 200)

    data = r.json()
    report("Status is healthy", data.get("status") == "healthy")

    endpoints = data.get("endpoints", [])
    expected = [
        "POST /speech/transcribe",
        "POST /speech/synthesize",
        "POST /chat/stream",
        "POST /chat/voice",
    ]
    for ep in expected:
        report(f"Endpoint listed: {ep}", any(ep in e for e in endpoints))

    speech = data.get("speech", {})
    report("STT enabled", speech.get("stt_enabled") is True)
    report("TTS enabled", speech.get("tts_enabled") is True)

    return data


def test_speech(health_data: dict) -> str | None:
    """Test TTS and the new standalone STT endpoint. Returns path to test audio."""
    header("Speech Endpoints")

    stt_ok = health_data.get("speech", {}).get("stt_enabled")
    tts_ok = health_data.get("speech", {}).get("tts_enabled")

    if not tts_ok:
        skip("TTS tests", "(speech service not available)")
        return None

    # ── TTS ──
    r = post_json("/speech/synthesize", {
        "text": "Hallo! Das ist ein automatischer Test.",
        "audience": "adults",
    })
    report("POST /speech/synthesize returns 200", r.status_code == 200)

    tts_data = r.json()
    audio_b64 = tts_data.get("audio_base64", "")
    report("TTS returns audio_base64", len(audio_b64) > 100)
    report("TTS returns voice name", bool(tts_data.get("voice")))

    audio_path = "/tmp/sensorium_test_audio.mp3"
    if audio_b64:
        with open(audio_path, "wb") as f:
            f.write(base64.b64decode(audio_b64))

    # ── TTS edge cases ──
    r_empty = post_json("/speech/synthesize", {"text": "   "})
    report("TTS rejects empty text (400)", r_empty.status_code == 400)

    if not stt_ok:
        skip("STT tests", "(speech service not available)")
        return audio_path

    # ── STT ──
    if not os.path.exists(audio_path):
        skip("STT test", "(no test audio available)")
        return None

    with open(audio_path, "rb") as f:
        r = post_form(
            "/speech/transcribe",
            data={"language": "de"},
            files={"audio": ("test.mp3", f, "audio/mpeg")},
        )
    report("POST /speech/transcribe returns 200", r.status_code == 200)

    stt_data = r.json()
    text = stt_data.get("text", "")
    report("STT returns transcribed text", len(text) > 0, f"text='{text[:80]}'")
    report("STT returns language", bool(stt_data.get("language")))
    report("STT returns duration", stt_data.get("duration", 0) > 0)
    report("STT returns segments list", isinstance(stt_data.get("segments"), list))

    # ── STT edge case: empty file ──
    r_empty = post_form(
        "/speech/transcribe",
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )
    report("STT rejects empty audio (400)", r_empty.status_code == 400)

    return audio_path


def test_session():
    """Test session creation and DB persistence."""
    header("Session Management")

    sid = f"test-{uuid.uuid4().hex[:8]}"

    r = post_form("/session/create", data={"session_id": sid, "audience": "adults"})
    report("POST /session/create returns 200", r.status_code == 200)
    report("Response contains session_id", r.json().get("session_id") == sid)

    db_path = os.path.join(os.path.dirname(__file__), "..", "sensorium.db")
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            "SELECT audience FROM sessions WHERE session_id = ?", (sid,)
        ).fetchone()
        conn.close()
        report("Session exists in DB", row is not None)
        report("Audience stored correctly", row and row[0] == "adults")
    else:
        skip("DB verification", "(sensorium.db not found)")

    return sid


def test_chat_stream(session_id: str):
    """Test /chat/stream with session — requires LLM online."""
    header("Chat Stream (LLM)")

    # Round 1
    r = post_json("/chat/stream", {
        "messages": [{"role": "user", "content": "Was ist das Synchrotron? Antworte in einem Satz."}],
        "stream": True,
        "rag": False,
        "audience": "adults",
        "session_id": session_id,
    }, timeout=LLM_TIMEOUT)
    report("POST /chat/stream returns 200", r.status_code == 200)

    chunks = [
        line[6:] for line in r.text.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]
    full_text = ""
    for chunk in chunks:
        try:
            full_text += json.loads(chunk).get("content", "")
        except json.JSONDecodeError:
            pass

    report("LLM returns non-empty response", len(full_text) > 0, f"len={len(full_text)}")
    print(f"         Response: {full_text[:120]}...")

    # Round 2 — follow-up to test context
    r2 = post_json("/chat/stream", {
        "messages": [{"role": "user", "content": "Erzähl mir mehr darüber."}],
        "stream": True,
        "rag": False,
        "audience": "adults",
        "session_id": session_id,
    }, timeout=LLM_TIMEOUT)
    report("Follow-up request returns 200", r2.status_code == 200)

    # Verify DB has messages
    db_path = os.path.join(os.path.dirname(__file__), "..", "sensorium.db")
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        count = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        conn.close()
        report("Messages persisted in DB", count >= 4, f"count={count} (expected >= 4: 2 user + 2 assistant)")
    else:
        skip("DB message check", "(sensorium.db not found)")


def test_voice_pipeline(audio_path: str | None, session_id: str):
    """Test /chat/voice with session — requires LLM + Speech online."""
    header("Voice Pipeline (/chat/voice with session)")

    if not audio_path or not os.path.exists(audio_path):
        skip("Voice pipeline", "(no test audio available)")
        return

    with open(audio_path, "rb") as f:
        r = post_form(
            "/chat/voice",
            data={
                "audience": "adults",
                "rag": "false",
                "language": "de",
                "session_id": session_id,
            },
            files={"audio": ("test.mp3", f, "audio/mpeg")},
            timeout=LLM_TIMEOUT,
        )

    report("POST /chat/voice returns 200", r.status_code == 200, f"status={r.status_code}")

    if r.status_code == 200:
        data = r.json()
        report("Returns user_text (STT)", bool(data.get("user_text")),
               f"text='{data.get('user_text', '')[:60]}'")
        report("Returns response_text (LLM)", bool(data.get("response_text")),
               f"len={len(data.get('response_text', ''))}")
        report("Returns audio_base64 (TTS)", len(data.get("audio_base64", "")) > 100)
        report("Returns tts_voice", bool(data.get("tts_voice")))

        # Verify session got updated with voice pipeline messages
        db_path = os.path.join(os.path.dirname(__file__), "..", "sensorium.db")
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            conn.close()
            report("Voice messages persisted in session", count >= 6,
                   f"count={count} (expected >= 6 after chat + voice)")


def test_split_flow(audio_path: str | None):
    """Test the full split flow: STT → chat/stream → TTS (Route B)."""
    header("Split Flow: STT → Chat → TTS")

    if not audio_path or not os.path.exists(audio_path):
        skip("Split flow", "(no test audio available)")
        return

    sid = f"split-{uuid.uuid4().hex[:8]}"
    post_form("/session/create", data={"session_id": sid, "audience": "adults"})

    # Step 1: STT
    print("\n  Step 1: /speech/transcribe")
    with open(audio_path, "rb") as f:
        r1 = post_form(
            "/speech/transcribe",
            data={"language": "de"},
            files={"audio": ("test.mp3", f, "audio/mpeg")},
        )
    report("STT returns 200", r1.status_code == 200)
    user_text = r1.json().get("text", "")
    report("Got transcribed text", bool(user_text), f"text='{user_text[:60]}'")

    if not user_text:
        skip("Steps 2-3", "(STT returned no text)")
        return

    # Step 2: Chat with session
    print("\n  Step 2: /chat/stream (with session)")
    r2 = post_json("/chat/stream", {
        "messages": [{"role": "user", "content": user_text}],
        "stream": True,
        "rag": False,
        "audience": "adults",
        "session_id": sid,
    }, timeout=LLM_TIMEOUT)
    report("Chat returns 200", r2.status_code == 200)

    response_text = ""
    for line in r2.text.splitlines():
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            try:
                response_text += json.loads(line[6:]).get("content", "")
            except json.JSONDecodeError:
                pass
    report("Got LLM response", bool(response_text), f"len={len(response_text)}")

    if not response_text:
        skip("Step 3", "(LLM returned no response)")
        return

    # Step 3: TTS
    print("\n  Step 3: /speech/synthesize")
    r3 = post_json("/speech/synthesize", {
        "text": response_text,
        "audience": "adults",
    })
    report("TTS returns 200", r3.status_code == 200)
    report("Got audio back", len(r3.json().get("audio_base64", "")) > 100)

    print(f"\n  Split flow complete for session '{sid}'")


# ── Request size limit ───────────────────────────────────────────────────────

def test_image_search(health_data: dict):
    """Test /images/search proxy endpoint."""
    header("Image Search")

    img_info = health_data.get("image_service", {})
    configured = img_info.get("configured", False)
    reachable = img_info.get("reachable", False)

    report("Image service configured", configured,
           f"url={img_info.get('url')}")

    if not configured:
        skip("Image search tests", "(IMAGE_SERVICE_URL not set)")
        return

    if not reachable:
        r = post_json("/images/search", {"query": "Roboter", "top_k": 3})
        # Port may be occupied by another service (404→[]), or truly unreachable (503/504)
        acceptable = r.status_code in (200, 503, 504)
        report("Handles unreachable image service gracefully",
               acceptable,
               f"status={r.status_code}")
        skip("Image search result tests", "(image service /stats not responding)")
        return

    report("Image service reachable", True,
           f"indexed={img_info.get('indexed_images')}")

    # Search for something
    r = post_json("/images/search", {"query": "Roboter", "top_k": 3})
    report("POST /images/search returns 200", r.status_code == 200)

    results = r.json()
    if isinstance(results, list) and len(results) > 0:
        report("Returns image results", True, f"count={len(results)}")
        first = results[0]
        report("Result has filename", bool(first.get("filename")))
        report("Result has image_base64", len(first.get("image_base64", "")) > 100)
        report("Result has score", first.get("score") is not None)
    elif isinstance(results, list):
        report("Returns empty list (no indexed images?)", True, "count=0")
    else:
        report("Returns valid response", False, f"type={type(results)}")

    # Validation: empty query
    r_bad = post_json("/images/search", {"query": "", "top_k": 3})
    report("Rejects empty query (422)", r_bad.status_code == 422)


def test_upload_limit():
    """Test that oversized requests are rejected."""
    header("Upload Size Limit")

    big_payload = b"x" * (7 * 1024 * 1024)  # 7 MB
    try:
        r = httpx.post(
            f"{BASE_URL}/speech/transcribe",
            files={"audio": ("big.wav", big_payload, "audio/wav")},
            timeout=TIMEOUT,
        )
        report("Oversized request rejected (413)", r.status_code == 413)
    except (httpx.HTTPError, Exception) as e:
        err_str = str(e).lower()
        is_rejected = "content-length" in err_str or "too much data" in err_str or "connection" in err_str
        report("Oversized request rejected (connection reset or 413)", is_rejected, str(e)[:100])


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sensorium backend endpoint tests")
    parser.add_argument("--full", action="store_true",
                        help="Run full tests including LLM (needs RunPod online)")
    parser.add_argument("--only", choices=["speech", "session", "chat", "voice", "split", "limit", "images"],
                        help="Only run a specific test group")
    args = parser.parse_args()

    print(f"\n  Sensorium Backend Tests")
    print(f"  Target: {BASE_URL}")
    print(f"  Mode:   {'FULL (LLM included)' if args.full else 'SMOKE (no LLM)'}")

    # Check server is reachable
    try:
        httpx.get(f"{BASE_URL}/", timeout=5.0)
    except httpx.ConnectError:
        print(f"\n\033[91m  ERROR: Cannot connect to {BASE_URL}")
        print(f"  Start the server first:  uv run python app.py\033[0m\n")
        sys.exit(1)

    run_all = args.only is None
    audio_path = None

    # 1. Health
    if run_all or args.only == "speech":
        health_data = test_health()
    else:
        health_data = get("/health").json()

    # 2. Speech (TTS + STT)
    if run_all or args.only == "speech":
        audio_path = test_speech(health_data)

    # 3. Upload size limit
    if run_all or args.only == "limit":
        test_upload_limit()

    # 4. Image search
    if run_all or args.only == "images":
        test_image_search(health_data)

    # 5. Session
    session_id = None
    if run_all or args.only == "session":
        session_id = test_session()

    # ── Below requires --full (LLM online) ──

    if not args.full and args.only not in ("chat", "voice", "split"):
        header("Summary")
        print(f"\n  \033[92m{passed} passed\033[0m, \033[91m{failed} failed\033[0m, \033[93m{skipped} skipped\033[0m")
        if not args.full:
            print(f"\n  LLM tests skipped. Run with --full to include them.")
        print()
        sys.exit(1 if failed else 0)

    if session_id is None:
        session_id = test_session()
    if audio_path is None:
        audio_path = test_speech(health_data)

    # 5. Chat stream with session
    if run_all or args.only == "chat":
        test_chat_stream(session_id)

    # 6. Voice pipeline with session
    if run_all or args.only == "voice":
        test_voice_pipeline(audio_path, session_id)

    # 7. Full split flow
    if run_all or args.only == "split":
        test_split_flow(audio_path)

    # ── Summary ──
    header("Summary")
    total = passed + failed + skipped
    print(f"\n  \033[92m{passed} passed\033[0m, \033[91m{failed} failed\033[0m, \033[93m{skipped} skipped\033[0m  ({total} total)")
    print()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
