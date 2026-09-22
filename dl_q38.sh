#!/bin/bash
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/python -c '
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("cyankiwi/Qwen3.8-27B-AWQ-INT4", local_dir="/home/ubuntu/models/qwen3.8-27b-awq")
print("Q38_27B_OK")
' 2>&1 | tail -1)
  echo "$OUT"
  if [ "$OUT" = "Q38_27B_OK" ]; then
    echo "DOWNLOAD_COMPLETE"
    exit 0
  fi
  sleep 10
done
echo "RETRIES_EXHAUSTED"
