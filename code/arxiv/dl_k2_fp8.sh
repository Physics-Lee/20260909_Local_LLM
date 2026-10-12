#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/hf download IFM/K2-Horizon-7B-FP8 --local-dir /home/ubuntu/models/k2-horizon-7b-fp8 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in *"/home/ubuntu/models/k2-horizon-7b-fp8"*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
