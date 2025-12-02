#!/bin/bash
# API Test Queries
# Make sure API is running: uv run python app.py

API_URL="http://localhost:8888/chat/stream"

echo "=================================="
echo "API Test Queries"
echo "=================================="
echo ""

# ============================================================================
# 1. GREETING (No tags expected)
# ============================================================================
echo "1. GREETING - No tags expected"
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
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Hallo"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 2. ROBOT QUESTION (Tags expected: Roboter)
# ============================================================================
echo "2. ROBOT QUESTION - Tags expected"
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
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 3. ROBOT QUESTION WITH RAG (Tags expected + RAG context)
# ============================================================================
echo "3. ROBOT SENSORS WITH RAG - Tags + RAG context expected"
echo "Query: 'Wie erkennt der Roboter seine Umgebung?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie erkennt der Roboter seine Umgebung?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie erkennt der Roboter seine Umgebung?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 4. SYNCHROTRON QUESTION (Tags expected: Synchrotron)
# ============================================================================
echo "4. SYNCHROTRON QUESTION - Tags expected"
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
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert das Synchrotron?"}],
    "stream": true,
    "rag": false,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 5. COLLISION AVOIDANCE WITH RAG
# ============================================================================
echo "5. COLLISION AVOIDANCE WITH RAG"
echo "Query: 'Wie vermeidet RHINO Kollisionen?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie vermeidet RHINO Kollisionen?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie vermeidet RHINO Kollisionen?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 6. SMALL TALK WITH RAG (No tags expected)
# ============================================================================
echo "6. SMALL TALK WITH RAG - (No tags expected)"
echo "Query: 'Wo ist die Toilette?'"
echo "Command:"
cat << 'EOF'
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wo ist die Toilette?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
EOF
echo ""
echo "Press Enter to run..."
read
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wo ist die Toilette?"}],
    "stream": true,
    "rag": true,
    "audience": "adults"
  }'
echo -e "\n\n"

# ============================================================================
# 7. CHILDREN AUDIENCE TEST
# ============================================================================
echo "7. CHILDREN AUDIENCE - Simple language"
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
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "children"
  }'
echo -e "\n\n"

# ============================================================================
# 8. EXPERTS AUDIENCE TEST
# ============================================================================
echo "8. EXPERTS AUDIENCE - Technical language"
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
curl -X POST http://localhost:8888/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Wie funktioniert der Roboter?"}],
    "stream": true,
    "rag": false,
    "audience": "experts"
  }'
echo -e "\n\n"

echo "=================================="
echo "✅ All test queries completed!"
echo "=================================="

