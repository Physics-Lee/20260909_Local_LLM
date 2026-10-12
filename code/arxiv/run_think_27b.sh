#!/bin/bash
systemctl stop vllm
sed -i 's|--jinja --reasoning-budget 0 --alias qwen3.8-27b|--jinja --alias qwen3.8-27b|; s|-c 8192|-c 16384|' /etc/systemd/system/llama.service
systemctl daemon-reload
systemctl start llama
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then echo LLAMA_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
M="qwen3.8-27b"
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/aime24.jsonl --out bench/results/r_3827_aime24_think.json --conc 4 --max-tokens 14000 --timeout 3600 --thinking --official-sampling
$P bench.py --port 8001 --model "$M" --tasks bench/tasks/cmath300.jsonl --out bench/results/r_3827_cmath.json --conc 4 --max-tokens 1024 --timeout 900
echo ALL_27B_DONE
