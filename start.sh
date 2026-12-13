#!/bin/bash

set -e

# 저장소에 포함된 인덱스가 학칙 원문과 맞으면 API 호출 없이 바로 끝난다.
python ingest.py

echo "🚀 Starting Backend Server..."
python server.py &
BACKEND_PID=$!
trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT

# /health가 응답할 때까지 최대 5분 기다린다. 백엔드가 죽으면 바로 종료한다.
for _ in $(seq 300); do
    if python -c "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; then
        READY=1
        break
    fi
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "❌ Backend exited."
        exit 1
    fi
    sleep 1
done

if [ -z "$READY" ]; then
    echo "❌ Backend did not become ready."
    exit 1
fi

echo "✅ Backend is ready. Starting Frontend App..."
streamlit run app.py --server.port=7860 --server.address=0.0.0.0
