#!/bin/bash
systemctl stop vllm
systemctl start llama
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then echo LLAMA_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
M="qwen3.8-27b"
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_3827_gsm.json    --conc 4 --max-tokens 1536 --timeout 900
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/math250.jsonl  --out bench/results/r_3827_math.json   --conc 4 --max-tokens 3072 --timeout 900
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/aime24.jsonl   --out bench/results/r_3827_aime24.json --conc 4 --max-tokens 4096 --timeout 900
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/aime25.jsonl   --out bench/results/r_3827_aime25.json --conc 4 --max-tokens 4096 --timeout 900
echo ALL_3827_DONE
