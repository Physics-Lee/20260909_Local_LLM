#!/bin/bash
# 27B GGUF English full suite via llama.cpp (non-thinking, conc 4)
systemctl stop vllm
systemctl start llama
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then echo LLAMA_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
M="qwen3.8-27b"
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/gsm8k300_en.jsonl --out bench/results/r_3827_gsm_en.json    --conc 4 --max-tokens 1024 --timeout 900
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/math250_en.jsonl  --out bench/results/r_3827_math_en.json   --conc 4 --max-tokens 2000 --timeout 1200
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/cmath300_en.jsonl --out bench/results/r_3827_cmath_en.json  --conc 4 --max-tokens 600  --timeout 900
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/aime24_en.jsonl   --out bench/results/r_3827_aime24_en.json --conc 4 --max-tokens 3000 --timeout 1800
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/aime25_en.jsonl   --out bench/results/r_3827_aime25_en.json --conc 4 --max-tokens 3000 --timeout 1800
echo ALL_27B_EN_DONE
