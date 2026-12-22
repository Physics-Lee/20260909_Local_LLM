#!/bin/bash
# 20261209: Qwen4-35B-A3B GGUF (unsloth repo, UD-Q4_K_M, 2 shards ~20GB total).
# For llama.cpp hybrid: experts in RAM (~26GB .wslconfig cap needed), 3B active on CPU.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
        UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
        UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
        --local-dir /home/ubuntu/models/qwen4-35b-a3b-gguf 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in *"/home/ubuntu/models/qwen4-35b-a3b-gguf"*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
