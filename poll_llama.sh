#!/bin/bash
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then
    echo READY
    exit 0
  fi
  sleep 10
done
echo NOT_READY
journalctl -u llama -n 8 --no-pager | tail -5
