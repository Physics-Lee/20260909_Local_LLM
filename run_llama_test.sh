#!/bin/bash
nohup /home/ubuntu/start_llama.sh -m /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf --port 8001 -ngl 999 -c 32768 -ctk q8_0 -ctv q8_0 --jinja --alias qwen3.8-27b > /home/ubuntu/llama_test.log 2>&1 &
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then
    echo READY
    exit 0
  fi
  sleep 8
done
echo NOT_READY
grep -E 'load:|error' /home/ubuntu/llama_test.log | tail -5
