#!/bin/bash
# 20261209: Qwen4-35B-A3B-FP8 (Qwen official, MoE 35B/3B-active, fp8 ~35GB, 1M ctx).
# Released 2026-12-03. FP8 chosen over BF16 (70GB) for GPU fit; same pattern as dl_k2_fp8.sh.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
for i in $(seq 1 30); do
  echo "=== attempt $i $(date) ==="
  OUT=$(~/miniconda3/envs/vllm/bin/hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /home/ubuntu/models/qwen4-35b-a3b-fp8 2>&1 | tail -1)
  echo "$OUT"
  case "$OUT" in *"/home/ubuntu/models/qwen4-35b-a3b-fp8"*) echo "DOWNLOAD_COMPLETE"; exit 0;; esac
  sleep 10
done
echo "RETRIES_EXHAUSTED"
