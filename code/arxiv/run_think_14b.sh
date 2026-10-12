#!/bin/bash
# 14B thinking AIME24 + CMATH later appended separately
systemctl stop llama
MP=/home/ubuntu/models/qwen3-14b-awq
systemctl stop vllm
sed -i "s|ExecStart=.*vllm serve.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve $MP --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8|" /etc/systemd/system/vllm.service
systemctl daemon-reload
systemctl start vllm
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q 14b; then echo VLLM_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench.py --port 8000 --model "$MP" --tasks bench/tasks/aime24.jsonl --out bench/results/r_14b_aime24_think.json --conc 4 --max-tokens 15000 --timeout 3600 --thinking --official-sampling
echo THINK14B_DONE
