#!/bin/bash
tr -d '\r' < /mnt/c/20260909_Repositories/20260909_Local_LLM/code/eval/bench.py > /home/ubuntu/bench.py
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P /home/ubuntu/make_failed.py
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q 3.5-4b; then echo VLLM_READY; break; fi
  sleep 8
done
cd /home/ubuntu
$P bench.py --port 8000 --model "/home/ubuntu/models/qwen3.5-4b" --tasks bench/tasks/aime24_failed19.jsonl --out bench/results/r_354b_aime24_fail19_sampled.json --conc 4 --max-tokens 32768 --timeout 3600 --thinking --official-sampling
echo SAMPLING_DONE
