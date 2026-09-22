#!/bin/bash
set -e
cd /home/ubuntu/bench
B=https://hf-mirror.com/datasets
curl -sL --max-time 300 "$B/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet" -o gsm8k.parquet
curl -sL --max-time 300 "$B/HuggingFaceH4/MATH-500/resolve/main/test.jsonl" -o math500.jsonl
curl -sL --max-time 300 "$B/HuggingFaceH4/aime_2024/resolve/main/data/train-00000-of-00001.parquet" -o aime24.parquet
curl -sL --max-time 300 "$B/yentinglin/aime_2025/resolve/main/part1.jsonl" -o aime25_p1.jsonl || true
curl -sL --max-time 300 "$B/yentinglin/aime_2025/resolve/main/part2.jsonl" -o aime25_p2.jsonl || true
ls -la
