#!/bin/bash
for i in $(seq 1 30); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then
    echo READY
    break
  fi
  sleep 8
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
journalctl -u llama -n 200 --no-pager | grep -E 'offloaded [0-9]+/[0-9]+ layers|CUDA0 model buffer|KV self size' | tail -3
