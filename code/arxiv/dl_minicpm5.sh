#!/bin/bash
# 20261209: MiniCPM5-15B-A2.5B (openbmb, BF16 safetensors, ~30GB, MoE 15B/2.5B-active).
# IMO/CMO gold-medal edge model released 2026-12-04. Same retry pattern as dl_k2_fp8.sh.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /home/ubuntu/models/minicpm5-15b-a2.5b 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in *"/home/ubuntu/models/minicpm5-15b-a2.5b"*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
