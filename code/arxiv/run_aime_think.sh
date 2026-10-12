#!/bin/bash
tr -d '\r' < /mnt/c/20260909_Repositories/20260909_Local_LLM/code/eval/bench.py > /home/ubuntu/bench.py
for i in $(seq 1 30); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q 3.5-4b; then echo READY; break; fi
  sleep 10
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/aime24.jsonl --out bench/results/r_354b_aime24_think.json --conc 4 --max-tokens 16384 --timeout 1500 --thinking
echo THINK_DONE
