#!/bin/bash
for i in $(seq 1 30); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then
    echo READY
    S=$(date +%s)
    curl -s --max-time 300 http://localhost:8001/v1/chat/completions -H "Content-Type: application/json" -d '{
      "model": "qwen3.8-27b",
      "messages": [{"role": "user", "content": "1+1=?，只回答数字"}],
      "max_tokens": 30
    }' | head -c 300
    E=$(date +%s)
    echo
    echo "ELAPSED: $((E-S))s"
    exit 0
  fi
  sleep 8
done
echo NOT_READY
