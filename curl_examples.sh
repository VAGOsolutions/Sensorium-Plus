#!/bin/bash
# API Test Queries
# Make sure API is running: uv run python app.py

API_URL="http://localhost:8888/chat/stream"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/test_output"
mkdir -p "$OUTPUT_DIR"

run_stream_request() {
  local payload="$1"
  local tmpfile response
  tmpfile=$(mktemp)

  curl -sS -N -X POST "$API_URL" \
    -H 'Content-Type: application/json' \
    -d "$payload" | tee "$tmpfile"
  echo -e "\n\n"

  if command -v jq >/dev/null 2>&1; then
    response=$(grep '^data:' "$tmpfile" | sed 's/^data: //' | jq -r '.content // empty' | tr -d '\n')
  else
    response=""
  fi

  read -p "Press Enter to view the full response (type 'n' to skip): " view_full
  if [[ -z "$view_full" || ! $view_full =~ ^[Nn]$ ]]; then
    echo "----- Full response -----"
    if [[ -n "$response" ]]; then
      echo "=================="
      echo "$response"
      echo "=================="
    else
      echo "(Could not extract structured response; showing raw stream)"
      cat "$tmpfile"
    fi
    echo -e "\n-------------------------\n"
  else
    echo -e "Skipped showing full response.\n"
  fi

  rm -f "$tmpfile"

  read -p "Press Enter to continue to the next query..."
  echo ""
}

echo "=================================="
echo "API Test Queries"
echo "=================================="
echo ""

# ============================================================================
# 0. HEALTH CHECK
# ============================================================================
echo "0. HEALTH CHECK"
echo "Command: curl http://localhost:8888/health"
echo ""
echo "Press Enter to run..."
read
curl -sS http://localhost:8888/health | python3 -c "
import sys, json
data = json.load(sys.stdin)
print(f'Status: {data[\"status\"]}')
print(f'Version: {data[\"version\"]}')
print(f'LLM: {data[\"llm\"][\"model\"]} ({data[\"llm\"][\"provider\"]})')
print(f'RAG: enabled={data[\"rag\"][\"enabled\"]}')
print(f'Speech: STT={data[\"speech\"][\"stt_enabled\"]}, TTS={data[\"speech\"][\"tts_enabled\"]}')
print(f'Endpoints: {len(data.get(\"endpoints\", []))} available')
"
echo -e "\n"
read -p "Press Enter to continue..."
echo ""

# ============================================================================
# 1. TEXT-TO-SPEECH (TTS)
# ============================================================================
echo "1. TEXT-TO-SPEECH (TTS) - Generate speech from text"
echo "Query: 'Hallo! Willkommen im Museum.'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/speech/synthesize \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "Hallo! Willkommen im Museum. Ich bin die Eule und helfe dir gerne!",
    "audience": "children"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
echo "Running TTS request..."
curl -sS -X POST http://localhost:8888/speech/synthesize \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "Hallo! Willkommen im Museum. Ich bin die Eule und helfe dir gerne!",
    "audience": "children"
  }' | python3 -c "
import sys, json
data = json.load(sys.stdin)
print(f'Voice: {data.get(\"voice\", \"N/A\")}')
print(f'Audio format: {data.get(\"audio_format\", \"N/A\")}')
print(f'Text length: {data.get(\"text_length\", \"N/A\")}')
audio = data.get('audio_base64', '')
print(f'Audio base64 length: {len(audio)} chars')
if audio:
    import base64, os
    path = os.path.join('$OUTPUT_DIR', 'tts_test.mp3')
    with open(path, 'wb') as f:
        f.write(base64.b64decode(audio))
    print(f'Audio saved to {path}')
"
echo -e "\n"
if [ -f "$OUTPUT_DIR/tts_test.mp3" ]; then
  read -p "Press Enter to play the audio (type 'n' to skip): " play_audio
  if [[ -z "$play_audio" || ! $play_audio =~ ^[Nn]$ ]]; then
    mpv "$OUTPUT_DIR/tts_test.mp3"
  fi
fi
echo ""
read -p "Press Enter to continue to the next query..."
echo ""

# ============================================================================
# 2. FULL VOICE PIPELINE - Audio In -> Text + Audio Out
# ============================================================================
echo "2. FULL VOICE PIPELINE - Speak to the owl!"
echo "Note: Uses TTS output from test 1 as simulated voice input."
echo "Command:"
cat << EOF
curl -X POST http://localhost:8888/chat/voice \\
  -F "audio=@$OUTPUT_DIR/tts_test.mp3" \\
  -F "audience=children" \\
  -F "rag=false" \\
  -F "language=de"
EOF
echo ""
echo "Press Enter to run..."
read
if [ -f "$OUTPUT_DIR/tts_test.mp3" ]; then
  curl -sS -X POST http://localhost:8888/chat/voice \
    -F "audio=@$OUTPUT_DIR/tts_test.mp3" \
    -F "audience=children" \
    -F "rag=false" \
    -F "language=de" | python3 -c "
import sys, json, os
data = json.load(sys.stdin)
print(f'User said: {data.get(\"user_text\", \"N/A\")}')
print(f'Detected language: {data.get(\"user_language\", \"N/A\")}')
print(f'Owl response: {data.get(\"response_text\", \"N/A\")}')
print(f'TTS voice: {data.get(\"tts_voice\", \"N/A\")}')
audio = data.get('audio_base64', '')
print(f'Response audio base64 length: {len(audio)} chars')
if audio:
    import base64
    path = os.path.join('$OUTPUT_DIR', 'voice_pipeline_response.mp3')
    with open(path, 'wb') as f:
        f.write(base64.b64decode(audio))
    print(f'Response audio saved to {path}')
"
  if [ -f "$OUTPUT_DIR/voice_pipeline_response.mp3" ]; then
    echo ""
    read -p "Press Enter to play the response audio (type 'n' to skip): " play_audio
    if [[ -z "$play_audio" || ! $play_audio =~ ^[Nn]$ ]]; then
      mpv "$OUTPUT_DIR/voice_pipeline_response.mp3"
    fi
  fi
else
  echo "No audio file found at $OUTPUT_DIR/tts_test.mp3. Run test 1 first."
fi
echo -e "\n"
read -p "Press Enter to continue to the next query..."
echo ""

# ============================================================================
# ========== TEXT CHAT ENDPOINTS ==========
# ============================================================================

echo ""
echo "=================================="
echo "Text Chat Test Queries"
echo "=================================="
echo ""

# ============================================================================
# 3. GREETING (No tags expected)
# ============================================================================
echo "3. GREETING - No tags expected"
echo "Query: 'Hallo'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Hallo"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
run_stream_request '{
  "messages": [{"role": "user", "content": "Hallo"}],
  "stream": true,
  "rag": false,
  "audience": "adults"
}'

# ============================================================================
# 4. ROBOT QUESTION (Tags expected: Roboter)
# ============================================================================
echo "4. ROBOT QUESTION - Tags expected"
echo "Query: 'Wie funktioniert der Roboter?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
run_stream_request '{
  "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
  "stream": true,
  "rag": false,
  "audience": "adults"
}'

# ============================================================================
# 5. SYNCHROTRON QUESTION (Tags expected)
# ============================================================================
echo "5. SYNCHROTRON QUESTION - Tags expected"
echo "Query: 'Wie funktioniert das Synchrotron?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert das Synchrotron?"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
run_stream_request '{
  "messages": [{"role": "user", "content": "Wie funktioniert das Synchrotron?"}],
  "stream": true,
  "rag": false,
  "audience": "adults"
}'

# ============================================================================
# 6. CHILDREN AUDIENCE TEST
# ============================================================================
echo "6. CHILDREN AUDIENCE - Simple language"
echo "Query: 'Wie funktioniert der Roboter?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "children"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
run_stream_request '{
  "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
  "stream": true,
  "rag": false,
  "audience": "children"
}'

# ============================================================================
# 7. EXPERTS AUDIENCE TEST
# ============================================================================
echo "7. EXPERTS AUDIENCE - Technical language"
echo "Query: 'Wie funktioniert der Roboter?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "experts"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
run_stream_request '{
  "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
  "stream": true,
  "rag": false,
  "audience": "experts"
}'

echo "=================================="
echo "All test queries completed!"
echo "=================================="
