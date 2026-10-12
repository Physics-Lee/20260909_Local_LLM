#!/bin/bash
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q chatglm; then
    echo READY
    curl -s --max-time 5 http://localhost:8000/v1/models | head -c 150
    exit 0
  fi
  sleep 8
done
echo NOT_SERVING
