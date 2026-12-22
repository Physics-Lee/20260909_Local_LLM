#!/bin/bash
# 20261209: MiniCPM5-15B-A2.5B GGUF (official openbmb repo, Q4_K_M single file ~10GB).
# For llama.cpp: Q4_K_M fits 16GB VRAM of RTX 4090 Laptop entirely. BF16/Q8 variants skipped.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir /home/ubuntu/models/minicpm5-15b-a2.5b-gguf 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in *"/home/ubuntu/models/minicpm5-15b-a2.5b-gguf"*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
