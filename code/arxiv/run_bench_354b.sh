#!/bin/bash
# Run all 4 benchmarks against port 8000, model = qwen3.5-4b
for i in $(seq 1 30); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q 3.5-4b; then echo VLLM_READY; break; fi
  sleep 10
done
cd /home/ubuntu
P=~/miniconda3/envs/vllm/bin/python
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_354b_gsm.json --conc 16 --max-tokens 1536
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/math250.jsonl  --out bench/results/r_354b_math.json --conc 16 --max-tokens 3072
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/aime24.jsonl   --out bench/results/r_354b_aime24.json --conc 8 --max-tokens 4096
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/aime25.jsonl   --out bench/results/r_354b_aime25.json --conc 8 --max-tokens 4096
echo ALL_354B_DONE
