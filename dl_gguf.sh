#!/bin/bash
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/python -c '
from modelscope.hub.file_download import model_file_download
p = model_file_download("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ3_XXS.gguf", local_dir="/home/ubuntu/models/qwen3.8-27b-gguf")
print("GGUF_OK", p)
' 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in GGUF_OK*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
