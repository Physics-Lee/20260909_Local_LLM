#!/bin/bash
# 27B thinking suite: AIME24 + AIME25, sequential (conc 1)
systemctl stop vllm
systemctl start llama
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then echo LLAMA_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench.py --port 8001 --model qwen3.8-27b --tasks bench/tasks/aime24.jsonl --out bench/results/r_3827_aime24_think.json --conc 1 --max-tokens 14000 --timeout 3600 --thinking --official-sampling
echo AIME24_THINK_DONE
$P bench.py --port 8001 --model qwen3.8-27b --tasks bench/tasks/aime25.jsonl --out bench/results/r_3827_aime25_think.json --conc 1 --max-tokens 14000 --timeout 3600 --thinking --official-sampling
echo AIME25_THINK_DONE
